"""Verify two exact byte-preserved reader closures using neutral E456 files only."""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from scripts.ml import close_e430_blinded_cm5_tile_review as seal
from scripts.ml.close_e453_blinded_negative_review import RANK, has_text
from scripts.ml.prepare_e456_crossed_he_review import (
    FEATURES,
    GRADES,
    PREVALENCE,
    VIEWS,
)
from scripts.ml.readout_e453_paired_prevalence import alias, digest


BLIND_SHA = "1c342c0d8842c189504c82101aab763733c1eb1c1212b9867b5934253f9ad8d2"
PROTOCOL_SHA = "31257a02e217119f788bdd3b7695c93476f0bc642e0f3b4c21b76292ce30a178"
PROTOCOL = (
    Path(__file__).resolve().parents[2]
    / "outputs/mask-error-driven-loop-20261205/e456-crossed-blinded-he-review-protocol.md"
)
require = seal.require


def distinct_object(entries):
    value = dict(entries)
    require(len(value) == len(entries), "A returned JSON object repeats a field")
    return value


def parse(blob):
    return json.loads(blob, object_pairs_hook=distinct_object)


def neutral_inputs(blind_path):
    seal.pinned(PROTOCOL, PROTOCOL_SHA, private=False)
    neutral = parse(seal.pinned(blind_path, BLIND_SHA))
    require(
        set(neutral)
        == {"packets", "feature_names", "allowed_gradability", "prevalence_codes"}
        and len(neutral["packets"]) == 2
        and all(alias(key, "R") for key in neutral["packets"])
        and neutral["feature_names"] == list(FEATURES)
        and neutral["allowed_gradability"] == list(GRADES)
        and neutral["prevalence_codes"] == PREVALENCE,
        "Crossed neutral seal or exact focused reader schema differs",
    )
    return neutral["packets"]


def verify_evidence(row, empty, view_names):
    require(
        row.keys() == empty.keys()
        and row["view_alias"] in view_names
        and has_text(row["approximate_location"])
        and has_text(row["observation"]),
        "Each grade and focused feature requires its own member view and local evidence",
    )


def verify_packet(folder, packet, receipt, raw, *, expected_members=10):
    seal.owner(folder, directory=True)
    files = receipt["metadata_sha256"]
    pngs = receipt["pngs"]
    require(
        set(files) == {"review_form.json", "reader_prompt.md", "view_geometry.json"}
        and len(pngs) == expected_members * len(VIEWS)
        and {path.name for path in folder.iterdir()} == set(files) | set(pngs),
        "Neutral viewer inventory changed",
    )
    docs = {name: seal.pinned(folder / name, digest) for name, digest in files.items()}
    for name, record in pngs.items():
        require(
            len(seal.pinned(folder / name, record["sha256"])) == record["bytes"],
            "Neutral PNG size or hash changed",
        )
    form, template, geom = (
        parse(raw),
        parse(docs["review_form.json"]),
        parse(docs["view_geometry.json"]),
    )
    names = receipt["members_in_review_order"]
    require(
        form.keys() == template.keys()
        and form["packet_alias"]
        == template["packet_alias"]
        == geom["packet_alias"]
        == packet
        and form["allowed_gradability"]
        == template["allowed_gradability"]
        == list(GRADES)
        and form["prevalence_codes"] == template["prevalence_codes"] == PREVALENCE
        and set(geom)
        == {"members_in_review_order", "packet_alias", "whole_slide_rgb_available"}
        and geom["whole_slide_rgb_available"] is False
        and len(names) == len(set(names)) == expected_members
        and all(
            [row["member_alias"] for row in rows] == names
            for rows in (
                form["members"],
                template["members"],
                geom["members_in_review_order"],
            )
        ),
        "Returned member order or exact neutral template differs",
    )
    used = set()
    result = []
    for row, empty, item in zip(
        form["members"],
        template["members"],
        geom["members_in_review_order"],
        strict=True,
    ):
        view_names = set()
        for view, (kind, side, pitch) in zip(item["views"], VIEWS, strict=True):
            view_id, name = view["view_alias"], view["png"]
            require(
                alias(view_id, "V")
                and name == view_id + ".png"
                and name in pngs
                and name not in used
                and view["view"] == kind
                and view["width_height_px"] == [side, side]
                and view["pitch_um_per_px"] == pitch,
                "Exact one-to-one geometry or view scale differs",
            )
            used.add(name)
            view_names.add(view_id)
        grade = row["gradability"]
        require(
            row.keys() == empty.keys()
            and alias(row["member_alias"], "M")
            and grade in GRADES
            and has_text(row["uncertainty_note"])
            and set(row["evidence"]) == set(empty["evidence"]) == set(FEATURES),
            "Returned grades, uncertainty or focused fields are incomplete",
        )
        verify_evidence(
            row["gradation_evidence"], empty["gradation_evidence"], view_names
        )
        ordinals = {}
        for feature in FEATURES:
            evidence = row["evidence"][feature]
            verify_evidence(evidence, empty["evidence"][feature], view_names)
            call = evidence["prevalence"]
            require(
                call in PREVALENCE and (grade != "ungradable" or call == "uncertain"),
                "Invalid prevalence or graded feature on an ungradable footprint",
            )
            ordinals[feature] = RANK.get(call)
        result.append({"packet_alias": packet, **row, "ordinals": ordinals})
    require(used == set(pngs), "Incomplete neutral view verification")
    return result


def verified_returns(readers, packets, directory, hashes):
    seal.owner(readers, directory=True)
    seal.owner(directory, directory=True)
    require(
        set(hashes) == set(packets)
        and all(digest(value) for value in hashes.values())
        and {path.name for path in directory.iterdir()}
        == {packet + ".json" for packet in packets},
        "Expected two exact individually pinned reader returns",
    )
    copies, matrix = {}, []
    for packet, checksum in sorted(hashes.items()):
        name = packet + ".json"
        raw = seal.pinned(directory / name, checksum)
        matrix.extend(verify_packet(readers / packet, packet, packets[packet], raw))
        copies[name] = raw
    require(
        len(matrix) == len({row["member_alias"] for row in matrix}) == 20,
        "The two neutral readers must cover 20 distinct review aliases",
    )
    return copies, matrix


def close_once(output, readers, packets, returned, hashes, confirmation_sha):
    copies, matrix = verified_returns(readers, packets, returned, hashes)
    output.mkdir(mode=0o700)
    forms = output / "forms"
    forms.mkdir(mode=0o700)
    written = {
        f"forms/{name}": seal.write(forms / name, blob) for name, blob in copies.items()
    }
    matrix_sha = seal.write(output / "matrix.private.json", seal.encode(matrix))
    written["matrix.private.json"] = matrix_sha
    closure = {
        "blind_packet_seal_sha256": BLIND_SHA,
        "protocol_sha256": PROTOCOL_SHA,
        "form_hash_confirmation_sha256": confirmation_sha,
        "reader_form_sha256": hashes,
        "matrix_sha256": matrix_sha,
    }
    written["closure.private.json"] = seal.write(
        output / "closure.private.json", seal.encode(closure)
    )
    return written, matrix


def run(blind_path, readers, returned, confirmation, confirmation_sha, output):
    packets = neutral_inputs(blind_path)
    require(
        digest(confirmation_sha), "Expected exact independently confirmed form hashes"
    )
    hashes = parse(seal.pinned(confirmation, confirmation_sha))
    seal.owner(output.parent, directory=True)
    require(
        not output.exists() and not output.is_symlink(),
        "Use a fresh private destination",
    )
    stage = Path(tempfile.mkdtemp(prefix=".e456-close-", dir=output.parent))
    try:
        a = stage / "first"
        b = stage / "repeat"
        first, matrix = close_once(
            a, readers, packets, returned, hashes, confirmation_sha
        )
        second, _ = close_once(b, readers, packets, returned, hashes, confirmation_sha)
        require(
            first == second
            and all(
                (a / name).read_bytes() == (b / name).read_bytes() for name in first
            ),
            "Independent neutral closures must match byte for byte",
        )
        receipt = {
            "experiment": "E456",
            "protocol_sha256": PROTOCOL_SHA,
            "blind_packet_seal_sha256": BLIND_SHA,
            "verified_return_confirmation_sha256": confirmation_sha,
            "two_closures_byte_identical": True,
            "sealed_outputs_sha256": first,
            "crosswalk_or_original_roles_opened": False,
        }
        receipt_sha = seal.write(stage / "dual-seal.private.json", seal.encode(receipt))
        os.rename(stage, output)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return {
        "experiment": "E456",
        "sealed_forms": len(hashes),
        "members": len(matrix),
        "feature_calls": len(matrix) * len(FEATURES),
        "two_closures_byte_identical": True,
        "dual_seal_receipt_sha256": receipt_sha,
        "closed_morphology_matrix_sha256": first["matrix.private.json"],
        "grades": dict(Counter(row["gradability"] for row in matrix)),
        "uncertain_by_feature": {
            feature: sum(row["ordinals"][feature] is None for row in matrix)
            for feature in FEATURES
        },
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("blind-seal", "readers", "returns", "return-hashes", "destination"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--return-hashes-sha256", required=True)
    args = parser.parse_args()
    result = run(
        args.blind_seal,
        args.readers,
        args.returns,
        args.return_hashes,
        args.return_hashes_sha256,
        args.destination,
    )
    print(seal.encode(result).decode(), end="")


if __name__ == "__main__":
    main()
