"""Build four owner-private blinded review packets from the sealed E448 RGB."""

import argparse
import json
import os
import re
import secrets
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from random import SystemRandom

import numpy as np
from PIL import Image

from scripts.ml import prepare_e426_blinded_he_reader_packets as native


SCOPE_SHA = "75341a496e1a53f5deea00dc3496cefa08ece6241b86e98b76aaae956214cb80"
RESTORATION_SHA = "c944c31205c5e6985d2306a776313a7dfbaefa82d48e3535ea4b0a4293d7bfc0"
PITCH = 0.242797397769517
CONTEXT = 1846
FOOTPRINT = 896
DETAIL = 448
MEMBERS = ("target", "comparator")
GRADES = ("gradable", "limited", "ungradable")
PREVALENCE = {
    "absent": "0% of the stated denominator",
    "above_0_to_10": "above 0% through 10%",
    "above_10_to_30": "above 10% through 30%",
    "above_30_to_60": "above 30% through 60%",
    "above_60": "above 60% through 100%",
    "uncertain": "cannot assess or choose a defensible bin",
}
FEATURES = (
    "cohesive_epithelial_appearing_groups",
    "fibrous_appearing_stroma",
    "cellular_appearing_stroma",
    "lumina_or_clefts",
    "small_dark_cells",
    "focus_or_artifact",
)
PROMPT = """# Blinded H&E appearance review

Inspect only the files in this packet. All members come from one slide. Review every member in the order listed in `view_geometry.json`. Each member has three unmarked RGB views with a common center. The context shows the surrounding local tissue. The footprint is the full area to score. The inset shows the center at native sampling. The context covers local tissue only. Whole-slide RGB is unavailable.

Return a completed copy of `review_form.json` separately and preserve its aliases and fields. Read the form's gradability and prevalence codes. Use `limited` for a partially interpretable footprint and `ungradable` when you cannot assess its appearance. Name the visible cause of each limitation. Use `none observed` for the uncertainty note if there is no relevant limitation.

Estimate every morphology feature over gradable tissue in the **footprint**. Estimate focus or artifact over the full footprint. Appearances can overlap. Use `absent` only when assessable and visually absent. Use `uncertain` when quality or appearance prevents a reliable estimate. Enter `uncertain` for every prevalence item on an ungradable footprint.

For every footprint, cite at least two concrete local visual observations, or one observation and one explicit visibility limit. Give an exact view alias and approximate location for the supporting evidence for each feature. Describe where the feature was sought when it is absent. In the evidence, describe shapes and arrangements. For cohesive groups, distinguish compact nests, gland-like profiles and thin or isolated profiles if visible. For matrix, describe its color and texture and whether nuclei are sparse or crowded. For lumina or clefts, distinguish smooth round spaces and irregular clefts when possible. For small dark profiles, describe distribution and clustering. For artifact, name the visible issue and affected location. Use the context or inset for clarification and state when it changes confidence. Avoid inferred cell lineage, diagnosis, invasiveness and clinical or assay interpretation.

Conclude with a short synthesis about the supplied views, citing at least two member aliases. Give a clear statement of the primary uncertainty. Write the answer without trying to infer why any view was selected.
"""
VIEWS = (
    ("context", CONTEXT // 2, 2 * PITCH),
    ("footprint", FOOTPRINT, PITCH),
    ("inset", DETAIL, PITCH),
)
require = native.require


def load_json(path, expected):
    return json.loads(native.pinned(path, expected, private=True).read_bytes())


def force_bounds(box, size):
    require(len(box) == 4 and all(type(x) is int for x in box), "Invalid source bounds")
    require(box[2] - box[0] == box[3] - box[1] == size, "Fixed member bounds changed")
    return box


def verify_inputs(scope_file, restoration_root, scope_sha, restoration_sha):
    native.owner(restoration_root, directory=True)
    scope = load_json(scope_file, scope_sha)
    restored = load_json(restoration_root / "restoration.private.json", restoration_sha)
    budget = scope["budget"]
    planned, delivered = scope["pairs_owner_only"], restored["pairs_owner_only"]
    counts = restored["counts"]
    require(
        scope["experiment"] == restored["experiment"] == "E448"
        and restored["plan_sha256"] == scope_sha
        and counts["attempted_requests"]
        == counts["verified_responses"]
        == budget["native_requests"]
        == 31
        and counts["compared_exact_chunk_seam_pixels"]
        == budget["pairwise_exact_chunk_seam_pixels"]
        and counts["compared_exact_member_anchor_pixels"]
        == budget["direct_member_anchor_overlap_pixels"]
        and counts["reserved_compressed_bytes"]
        == budget["compressed_png_body_cap_bytes"]
        and 0 < counts["compressed_bytes"] <= budget["compressed_png_body_cap_bytes"]
        and counts["restored_complete_members"] == budget["output_native_frames"] == 10
        and len(planned) == len(delivered) == 5,
        "Expected the complete E448 scope and restoration ledgers",
    )
    slides = defaultdict(list)
    for pair, row in zip(planned, delivered, strict=True):
        source = pair["source"]["source_locator_owner_only"]
        require(
            pair["pair_id"] == row["pair_id"]
            and pair["primary"] is row["primary"]
            and pair["source"] == row["source_evidence"]
            and len(row["members"]) == 2,
            "Restored pair lineage differs from scope",
        )
        for role, member in zip(MEMBERS, row["members"], strict=True):
            expected = pair["members"][role]
            require(
                all(member[key] == value for key, value in expected.items())
                and re.fullmatch(r"[a-f0-9]{64}", member["rgb_sha256"])
                and member["rgb_filename"] == expected["id"] + ".rgb.npy"
                and member["archived_l2_correlation"] >= 0.90
                and member["unique_phase_gap"] >= 1e-6
                and member["native_phase_xy"]
                == row["anchor_calibration"]["native_phase_xy"]
                and member["exact_historical_l0_overlap_pixels"]
                == expected["historical_l0_anchor_overlap_px"],
                "Restored member failed its exact placement or checksum gate",
            )
            outer = force_bounds(member["native_xyxy"], CONTEXT)
            inner = force_bounds(member["central_native_xyxy"], FOOTPRINT)
            # This also ensures every view has the same true native center.
            require(
                all(inner[i] - outer[i] == (CONTEXT - FOOTPRINT) // 2 for i in (0, 1)),
                "Restored member is not centered on the exact frozen footprint",
            )
            slides[source].append(
                {
                    "source_locator_owner_only": source,
                    "pair_id": pair["pair_id"],
                    "pair_role": role,
                    "primary": pair["primary"],
                    "case_pair": pair["case_pair"],
                    "outcome_role": pair["outcome_role"],
                    "field_role": pair["field_role"],
                    "rgb_filename": member["rgb_filename"],
                    "rgb_sha256": member["rgb_sha256"],
                    "native_xyxy": outer,
                    "footprint_native_xyxy": inner,
                }
            )
    records = [row for rows in slides.values() for row in rows]
    require(
        len(slides) == budget["source_slides"] == 4
        and sorted(map(len, slides.values())) == [2, 2, 2, 4]
        and all(
            sum(row["primary"] for row in members) == 2 for members in slides.values()
        )
        and sum(not row["primary"] for row in records) == 2
        and len({row["rgb_filename"] for row in records}) == 10,
        "Expected four balanced primary pairs and one auxiliary pair",
    )
    for row in records:
        native.owner(restoration_root / row["rgb_filename"])
    return slides


def alias(prefix, seen):
    code = prefix + secrets.token_hex(5).upper()
    require(code not in seen, "Unexpected random alias collision")
    seen.add(code)
    return code


def blind_assign(slides):
    seen = set()
    assignments = {}
    shuffle = SystemRandom().shuffle
    cases = list(slides.values())
    shuffle(cases)
    for rows in cases:
        visits = rows.copy()
        shuffle(visits)
        key = alias("R", seen)
        assignments[key] = [
            row
            | {
                "member_alias": alias("M", seen),
                "views": {kind: alias("V", seen) for kind, _, _ in VIEWS},
            }
            for row in visits
        ]
    return assignments


def neutral_docs(alias_code, visits):
    geometry = {
        "packet_alias": alias_code,
        "context_extent": "local tissue with common member center",
        "whole_slide_rgb_available": False,
        "members_in_review_order": [
            {
                "member_alias": visit["member_alias"],
                "views": [
                    {
                        "view": kind,
                        "view_alias": visit["views"][kind],
                        "png": visit["views"][kind] + ".png",
                        "width_height_px": [side, side],
                        "pitch_um_per_px": pitch,
                    }
                    for kind, side, pitch in VIEWS
                ],
            }
            for visit in visits
        ],
    }
    form = {
        "packet_alias": alias_code,
        "allowed_gradability": GRADES,
        "prevalence_codes": PREVALENCE,
        "members": [
            {
                "member_alias": visit["member_alias"],
                "gradability": None,
                "uncertainty_note": None,
                "evidence": {
                    key: {
                        "prevalence": None,
                        "view_alias": None,
                        "approximate_location": None,
                        "observation": None,
                    }
                    for key in FEATURES
                },
            }
            for visit in visits
        ],
        "slide_synthesis": None,
        "primary_uncertainty": None,
    }
    return geometry, form


def views_for(pixels):
    # Exact area-only twofold downsampling, nearest integer with half ties rounded up.
    averaged = (
        pixels[::2, ::2].astype(np.uint16)
        + pixels[1::2, ::2]
        + pixels[::2, 1::2]
        + pixels[1::2, 1::2]
        + 2
    ) // 4
    views = {"context": averaged.astype(np.uint8)}
    for kind, width in (("footprint", FOOTPRINT), ("inset", DETAIL)):
        low = (CONTEXT - width) // 2
        views[kind] = pixels[low : low + width, low : low + width]
    return views


def render_visit(visit, folder, source):
    npy = native.pinned(
        source / visit["rgb_filename"], visit["rgb_sha256"], private=True
    )
    pixels = np.load(npy, allow_pickle=False, mmap_mode="r")
    require(
        pixels.shape == (CONTEXT, CONTEXT, 3)
        and pixels.dtype == np.uint8
        and pixels.flags.c_contiguous,
        "Restored RGB dtype or exact storage geometry changed",
    )
    views = views_for(pixels)
    receipt = {}
    for kind, side, _ in VIEWS:
        name = visit["views"][kind] + ".png"
        path = folder / name
        receipt[name] = native.save_png(path, views[kind], (side, side))
        with Image.open(path, formats=("PNG",)) as checked:
            require(
                np.array_equal(np.asarray(checked), views[kind]),
                "Decoded view differs from exact display",
            )
    return receipt


def build_packets(slides, source, output, scope_sha, restoration_sha):
    native.owner(output.parent, directory=True)
    require(
        not output.exists() and not output.is_symlink(),
        "Use a fresh packet destination",
    )
    assignments = blind_assign(slides)
    temporary = Path(tempfile.mkdtemp(prefix=".e453-", dir=output.parent))
    try:
        for name in ("readers", "blind", "custody"):
            (temporary / name).mkdir(mode=0o700)
        receipts = {}
        for alias_code, visits in assignments.items():
            folder = temporary / "readers" / alias_code
            folder.mkdir(mode=0o700)
            geometry, form = neutral_docs(alias_code, visits)
            native.write(folder / "view_geometry.json", geometry)
            native.write(folder / "review_form.json", form)
            (folder / "reader_prompt.md").write_text(PROMPT, encoding="utf-8")
            metadata = {p.name: native.sha(p) for p in folder.iterdir()}
            images = {
                name: item
                for visit in visits
                for name, item in render_visit(visit, folder, source).items()
            }
            require(
                set(metadata) | set(images) == {path.name for path in folder.iterdir()},
                "Unexpected file in a neutral reader packet",
            )
            for path in folder.iterdir():
                native.owner(path)
            receipts[alias_code] = {
                "metadata_sha256": metadata,
                "pngs": images,
                "members_in_review_order": [r["member_alias"] for r in visits],
            }
        blind = temporary / "blind/packet-seal.private.json"
        custody = temporary / "custody/pair-role-routing.private.json"
        native.write(
            blind,
            {
                "packets": receipts,
                "feature_names": FEATURES,
                "allowed_gradability": GRADES,
                "prevalence_codes": PREVALENCE,
            },
        )
        native.write(
            custody,
            {
                "routes_by_packet_alias": assignments,
                "scope_sha256": scope_sha,
                "restoration_receipt_sha256": restoration_sha,
            },
        )
        result = {
            "experiment": "E453",
            "status": "verified_four_blind_reader_packets",
            "packets": len(receipts),
            "members": sum(len(v) for v in assignments.values()),
            "rgb_views": sum(len(v["pngs"]) for v in receipts.values()),
            "png_bytes": sum(
                r["bytes"] for v in receipts.values() for r in v["pngs"].values()
            ),
            "whole_slide_views": 0,
            "role_routing_sha256": native.sha(custody),
            "blind_packet_seal_sha256": native.sha(blind),
            "restoration_receipt_sha256": restoration_sha,
            "scope_sha256": scope_sha,
            "worker_sha256": native.sha(Path(__file__)),
        }
        require(
            result["packets"] == 4
            and result["members"] == 10
            and result["rgb_views"] == 30,
            "Released reader scope changed",
        )
        native.write(temporary / "blind/preparation-receipt.private.json", result)
        os.rename(temporary, output)
        return result
    except (OSError, ValueError, TypeError, KeyError, KeyboardInterrupt):
        shutil.rmtree(temporary)
        raise


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--restoration-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    slides = verify_inputs(
        args.scope, args.restoration_root, SCOPE_SHA, RESTORATION_SHA
    )
    result = build_packets(
        slides, args.restoration_root, args.output, SCOPE_SHA, RESTORATION_SHA
    )
    print(native.encoded(result).decode(), end="")


if __name__ == "__main__":
    main()
