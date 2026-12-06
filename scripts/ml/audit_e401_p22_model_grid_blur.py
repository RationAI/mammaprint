"""Replay the released P22 spots with the frozen within-model digital blur."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from scripts.ml import audit_e369_lyon_m2_focus_perturbation as beetle_blur
from scripts.ml import audit_e375_p13_focus_and_epithelial_channels as beetle
from scripts.ml import audit_e381_hoibo_m2_p13_focus as hoibo
from scripts.ml import audit_e393_p22_scorer_preflight as protocol
from scripts.ml import audit_e396_p22_spot_masks as p22


scoring = p22.scoring
LOCK = scoring.REPORT / "e401-p22-model-grid-blur-lock.json"
LOCK_SHA = "6476b5b79dbf6c3e6a7d50b17d559a6a398c5ce12b12b837af0b4fb77f0d8fe7"


def exact_numeric_object(observed, expected):
    """Include the sign bit of a serialized floating-point zero in parity."""
    return json.dumps(observed, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True, allow_nan=False
    )


def verify_inputs(args):
    lock = scoring.read(LOCK, LOCK_SHA)
    pins = lock["pins"]
    scope = lock["scope"]
    for key, module in (
        ("e396_worker", p22),
        ("e369_worker", beetle_blur),
        ("e375_worker", beetle),
        ("e380_worker", hoibo.baseline),
        ("e381_worker", hoibo),
        ("hoibo_session_worker", hoibo.baseline.hoibo),
    ):
        scoring.check(
            p22.hash_file(Path(module.__file__)) == pins[key], f"{key} changed"
        )

    frozen = scoring.read(scoring.REPORT / protocol.LOCK_NAME, pins["e393_protocol"])
    for key, path in protocol.FILES.items():
        scoring.check(p22.hash_file(path) == frozen["pins"][key], f"E393 {key} changed")
    prior = scoring.read(
        scoring.REPORT / "e396-p22-spot-masks.json", pins["e396_result"]
    )
    scoring.check(
        pins["e393_protocol"] == protocol.LOCK_SHA == prior["e393_protocol_sha256"]
        and pins["e396_worker"] == prior["worker_sha256"]
        and pins["e394_assembly"] == p22.ASSEMBLY_SHA == prior["e394_assembly_sha256"]
        and pins["e395_independent_review"] == prior["e395_independent_review_sha256"]
        and prior["e388_geometry_sha256"] == frozen["pins"]["e388_plan"]
        and prior["status"] == "scored_fixed_nominal_spots"
        and prior["failed_contexts"] == 0
        and scope["threads"] == p22.THREADS == beetle.THREADS
        and [d for _, d in beetle_blur.DOSES]
        == [d for _, d in hoibo.DOSES]
        == scope["sigma_nominal_um"]
        and tuple(scope["footprints"]) == beetle_blur.RULES
        and scope["model_grid_um_per_pixel"]
        == {"beetle": scoring.GRID_PITCH, "hoibo": hoibo.GRID_MPP},
        "Original experiment lineage or fixed perturbation changed",
    )
    args.assembly_sha256 = pins["e394_assembly"]
    args.quality_review_sha256 = pins["e395_independent_review"]
    args.crop_manifest_sha256 = pins["e394_crop_manifest"]
    args.mapping_sha256 = pins["e394_blind_map"]
    n_failed, manifest_path, admitted = p22.admitted_contexts(args, frozen)
    scoring.check(
        n_failed == 0, "Original E396 independent review did not release all contexts"
    )
    return lock, frozen, prior, manifest_path, admitted


def require_lower_energy(previous, current):
    scoring.check(
        set(previous) == set(current) == set(scoring.CONTEXT_IDS)
        and all(0 <= current[role] < previous[role] for role in current),
        "Expected lower within-context digital bandwidth under stronger blur",
    )


def audit(args):
    lock, frozen, prior, manifest, crops = verify_inputs(args)
    scope = lock["scope"]
    geometry = scoring.read(protocol.FILES["e388_plan"], frozen["pins"]["e388_plan"])
    centers, spots, hypotheses, display = scoring.validate_geometry(
        geometry,
        frozen,
        experiment="E388",
        geometry_lock_sha256=frozen["pins"]["e388_lock"],
    )
    previous_beetle = prior["beetle_scales"][scope["nominal_scale_id"]]
    previous_hoibo = prior["hoibo"]
    mpp = next(
        x["mpp_nominal"] for x in hypotheses if x["id"] == scope["nominal_scale_id"]
    )
    model_pin = scoring.loaded_model_pin("beetle")
    hoibo_asset = frozen["hoibo"]["checkpoint_sha256"]
    scoring.check(
        display
        and mpp == previous_beetle["mpp_nominal"] == previous_hoibo["nominal_mpp"]
        and model_pin["checkpoint_sha256"] == frozen["beetle"]["checkpoint_sha256"]
        and hoibo_asset
        == hoibo.baseline.hoibo.MODEL_SHA256
        == p22.hash_file(args.hoibo_model)
        and ort.__version__ == "1.23.2",
        "Unexpected frozen model, runtime or geometry",
    )
    beetle_blur.check_gaussian()
    hoibo.verify_gaussian()
    radii = {
        "nominal_55um": frozen["primary_diameter_um"] / 2,
        "author_native_px_disk": mpp * frozen["secondary_diameter_native_px"] / 2,
    }
    grids = {}
    hoibo_images = {}
    for role, context in geometry["contexts"].items():
        maximum = np.asarray(context["maximum_bounds_xyxy"])
        rgb = scoring.local_rgb(manifest.parent, crops["contexts"][role], maximum)
        grids[role] = scoring.resampled_context(rgb, maximum, centers[role], mpp)
        hoibo_images[role] = hoibo.baseline.area_image(rgb, maximum, centers[role], mpp)
    reference = {"per_scale": {"base": previous_beetle["channels"]["total_epithelium"]}}
    hoibo_data = (hoibo_images, spots, radii, mpp, reference)
    beetle_model = beetle.authentic_predictor(args.beetle_assets)
    hoibo_model = hoibo.baseline.hoibo._session(ort, args.hoibo_model, scope["threads"])

    doses = {}
    prior_beetle_energy, prior_hoibo_energy = {}, {}
    for ident, dose in beetle_blur.DOSES:
        rates, beetle_energy, pixel_sha, error = beetle.score_dose(
            beetle_model, grids, spots, mpp, radii, dose
        )
        hoibo_row, hoibo_energy = hoibo.evaluate(hoibo_data, hoibo_model, dose)
        if dose == 0:
            scoring.check(
                exact_numeric_object(rates, previous_beetle["channels"])
                and pixel_sha == previous_beetle["total_epithelium_sha256"]
                and error == previous_beetle["maximum_channel_sum_error"]
                and exact_numeric_object(hoibo_row, previous_hoibo),
                "E396 original model metrics or BEETLE total pixels changed",
            )
        else:
            require_lower_energy(prior_beetle_energy, beetle_energy)
            require_lower_energy(prior_hoibo_energy, hoibo_energy)
        doses[ident] = {
            "beetle": {
                "sigma_nominal_um": dose,
                "channels": {
                    channel: beetle_blur.paired_results(
                        dose, rates[channel], previous_beetle["channels"][channel]
                    )["disk_rules"]
                    for channel in beetle.CHANNELS
                },
                "central_sobel_energy_inverse_nominal_um2": beetle_energy,
                "total_epithelium_posterior_pixels_sha256": pixel_sha,
                "max_spot_class_mean_conservation_error": error,
            },
            "hoibo": hoibo.per_dose(hoibo_row, hoibo_energy, dose, previous_hoibo),
        }
        prior_beetle_energy, prior_hoibo_energy = beetle_energy, hoibo_energy

    forwards = len(scoring.CONTEXT_IDS) * len(doses)
    return {
        "experiment": "E401",
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": p22.hash_file(Path(__file__)),
        "original_e396_result_sha256": lock["pins"]["e396_result"],
        "e388_geometry_sha256": prior["e388_geometry_sha256"],
        "e394_assembly_sha256": args.assembly_sha256,
        "e395_independent_review_sha256": args.quality_review_sha256,
        "nominal_base_mpp": mpp,
        "exact_original_beetle_total_pixel_digest_and_saved_metrics_before_perturbation": True,
        "exact_original_hoibo_saved_metrics_before_perturbation": True,
        "independent_gaussian_checks": True,
        "strictly_decreasing_context_sobel_energy": True,
        "beetle_pixel_total_class_parity_every_forward": True,
        "beetle_model_pin": model_pin,
        "hoibo_model_sha256": hoibo_asset,
        "model_grid_um_per_pixel": scope["model_grid_um_per_pixel"],
        "threads": scope["threads"],
        "hoibo_runtime": ort.__version__,
        "hoibo_provider": "CPUExecutionProvider",
        "forwards": {"beetle": forwards, "hoibo": forwards},
        "doses": doses,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assembly", "quality-review", "beetle-assets", "hoibo-model", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    scoring.write(args.output, audit(args))


if __name__ == "__main__":
    main()
