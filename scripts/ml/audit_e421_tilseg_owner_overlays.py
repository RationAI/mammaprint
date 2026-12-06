"""Export owner-only, neutral E421 displays after a completed quantitative lock."""

import argparse
import os
import secrets
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import audit_e421_tilseg_project_fields as study


DISPLAY_STRIDE = 5
EDGE = study.CELL // DISPLAY_STRIDE
PALETTE = np.array([[44, 35, 109], [33, 133, 138], [235, 206, 75]], dtype=np.float64)


def footprint_display(rows, legacy, shape, origin):
    """Average original complete footprints at local display-pixel centers."""
    height, width = shape
    counts = np.zeros((height + 1, width + 1), dtype=np.int16)
    sums = np.zeros((height + 1, width + 1, 2), dtype=np.float64)
    lower = np.ceil((rows - origin - DISPLAY_STRIDE / 2) / DISPLAY_STRIDE).astype(int)
    upper = np.ceil(
        (rows + study.SIDE - origin - DISPLAY_STRIDE / 2) / DISPLAY_STRIDE
    ).astype(int)
    study.require(
        np.all(lower >= 0) and np.all(upper <= [width, height]),
        "Display coverage leaves canonical native field",
    )
    for (x0, y0), (x1, y1), values in zip(lower, upper, legacy, strict=True):
        counts[y0, x0] += 1
        counts[y1, x1] += 1
        counts[y1, x0] -= 1
        counts[y0, x1] -= 1
        sums[y0, x0] += values
        sums[y1, x1] += values
        sums[y1, x0] -= values
        sums[y0, x1] -= values
    count = counts.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    values = sums.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    occupied = count > 0
    values[occupied] /= count[occupied, None]
    return occupied, values


def blend(rgb, values, show):
    scaled = np.clip(np.nan_to_num(values, nan=0.0), 0, 1) * 2
    lower = np.floor(scaled).astype(int)
    upper = np.minimum(lower + 1, 2)
    frac = scaled - lower
    color = (1 - frac[..., None]) * PALETTE[lower] + frac[..., None] * PALETTE[upper]
    result = np.asarray(rgb).copy()
    result[show] = np.rint(0.52 * result[show] + 0.48 * color[show]).astype(np.uint8)
    return Image.fromarray(result)


def export(args, lock):
    scope = study.validate_scope(args.private_stage, args.scope_sha256, lock)
    handoff = study.validate_handoff(
        args.e420_handoff,
        args.e420_handoff_sha256,
        scope,
        remaining_receipt_sha=args.e420_remaining_receipt_sha256,
    )
    report = study.read(args.quantitative_result, args.quantitative_sha256)
    raw = study.read(
        args.raw_folder / "raw-receipt.private.json",
        args.raw_receipt_sha256,
        private=True,
    )
    study.require(
        report["experiment"] == "E421"
        and report["actual_scope_sha256"] == raw["scope_sha256"] == args.scope_sha256
        and report["lock_sha256"] == raw["lock_sha256"] == study.LOCK_SHA
        and report["all_original_signed_references_closed"]
        and report["no_blank_probability_imputation_or_redraw"]
        and report["actual_native_two_pass_byte_identity_verified"]
        and not report["synthetic_fixture_only"]
        and report["e420_handoff_sha256"]
        == raw["e420_handoff_sha256"]
        == args.e420_handoff_sha256
        and report["e420_remaining_receipt_sha256"]
        == raw["e420_remaining_receipt_sha256"]
        == args.e420_remaining_receipt_sha256,
        "Exact completed quantitative report and corresponding raw score receipt required",
    )
    args.destination.mkdir(mode=0o700)
    blind_root, layer_root = (
        args.destination / "he-first",
        args.destination / "separate-overlays",
    )
    blind_root.mkdir(mode=0o700)
    layer_root.mkdir(mode=0o700)
    bindings = []
    pairs = list(zip(scope["fields"], raw["fields"], strict=True))
    secrets.SystemRandom().shuffle(pairs)
    for field, scored in pairs:
        case, role = (field[n] for n in ("case", "field"))
        study.require(
            (case, role) == (scored["case"], scored["field"]),
            "Raw score ordering changed",
        )
        native = handoff[case, role]
        pixels = np.load(
            study.pin(
                Path(native["canonical_rgb_npy_path"]),
                native["canonical_rgb_sha256"],
                private=True,
            ),
            allow_pickle=False,
            mmap_mode="r",
        )
        study.require(
            pixels.dtype == np.uint8
            and list(pixels.shape) == native["canonical_rgb_shape_yx3"]
            and pixels.flags.c_contiguous,
            "E420 actual canonical RGB differs",
        )
        h, w, _ = pixels.shape
        base = Image.fromarray(pixels).resize(
            (w // DISPLAY_STRIDE, h // DISPLAY_STRIDE), resample=Image.Resampling.BOX
        )
        alias = secrets.token_hex(8)
        blind_dir, layer_dir = blind_root / alias, layer_root / alias
        blind_dir.mkdir(mode=0o700)
        layer_dir.mkdir(mode=0o700)
        blind_path = blind_dir / "he.png"
        base.save(blind_path)
        common = {
            "alias": alias,
            "display_dimensions_xy": list(base.size),
            "nominal_um_per_display_pixel": 1.213986988847585,
            "display_downsample_px_per_pixel": DISPLAY_STRIDE,
        }
        study.write(
            blind_dir / "manifest.json",
            {**common, "file": blind_path.name, "sha256": study.sha(blind_path)},
        )
        layers = []
        with (
            np.load(
                study.pin(
                    args.private_stage / field["e421_field_file"],
                    field["e421_field_sha256"],
                    private=True,
                ),
                allow_pickle=False,
            ) as old,
            np.load(
                study.pin(
                    args.raw_folder / scored["file"], scored["sha256"], private=True
                ),
                allow_pickle=False,
            ) as current,
        ):
            legacy_show, legacy = footprint_display(
                old["xy_l0"],
                old["original_mask_scores_epithelial_cancer"],
                (h // DISPLAY_STRIDE, w // DISPLAY_STRIDE),
                np.asarray(field["l0_xyxy"][:2]),
            )
            present = (
                (current["status"].T == study.tilseg.SCORED)
                .repeat(EDGE, axis=0)
                .repeat(EDGE, axis=1)
            )
            for name, grid, show in (
                ("original-epithelial", legacy[:, :, 0], legacy_show),
                ("original-cancer", legacy[:, :, 1], legacy_show),
                *[
                    (
                        f"tilseg-{name.replace('_', '-')}",
                        current["probability"][:, :, i]
                        .T.repeat(EDGE, axis=0)
                        .repeat(EDGE, axis=1),
                        present,
                    )
                    for i, name in enumerate(study.CHANNELS)
                ],
            ):
                image = layer_dir / f"{name}.png"
                blend(base, grid, show).save(image)
                layers.append(
                    {"layer": name, "file": image.name, "sha256": study.sha(image)}
                )
        study.write(
            layer_dir / "manifest.json",
            {
                **common,
                "descriptive_display_only": True,
                "layers": layers,
                "legend": "Map color from indigo at 0 through teal at 0.5 to yellow at 1. No color overlay where source has no score support.",
            },
        )
        bindings.append(
            {
                "case": case,
                "field": role,
                "alias": alias,
                "crop_sha256": native["canonical_rgb_sha256"],
                "blind_manifest_sha256": study.sha(blind_dir / "manifest.json"),
                "overlay_manifest_sha256": study.sha(layer_dir / "manifest.json"),
            }
        )
    study.write(
        args.destination / "operator-binding.private.json",
        {
            "experiment": "E421",
            "quantitative_report_sha256": args.quantitative_sha256,
            "scope_sha256": args.scope_sha256,
            "owner_only_bindings": bindings,
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for n in (
        "lock",
        "private-stage",
        "e420-handoff",
        "quantitative-result",
        "raw-folder",
        "destination",
    ):
        parser.add_argument(f"--{n}", type=Path, required=True)
    for n in (
        "scope-sha256",
        "e420-handoff-sha256",
        "e420-remaining-receipt-sha256",
        "quantitative-sha256",
        "raw-receipt-sha256",
    ):
        parser.add_argument(f"--{n}", required=True)
    args = parser.parse_args()
    export(args, study.read(args.lock, study.LOCK_SHA))


if __name__ == "__main__":
    main()
