"""Replay exact E380 Høibø spots under a frozen model-grid Gaussian perturbation."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import ndimage

from scripts.ml import audit_e380_hoibo_m2_p13_spot_comparison as baseline


LOCK_SHA = "68914ede3244f3b59ec5047a662e529c585679465fec386fe9836a0d48ad7b04"
DOSES = (("intact", 0.0), ("sigma_0_5_um", 0.5), ("sigma_1_0_um", 1.0))
GRID_MPP = 1.0
CASES = ("M2", "P13")
CLASSES = (*baseline.hoibo.CLASSES, "total_epithelium")
exact = baseline.beetle


def spatial_gaussian(rgb, dose):
    if dose == 0:
        return rgb
    sigma = dose / GRID_MPP
    smooth = ndimage.gaussian_filter(
        rgb, (sigma, sigma, 0), output=np.float64, mode="reflect", truncate=4.0
    )
    return np.clip(np.rint(smooth), 0, 255).astype(np.uint8)


def verify_gaussian():
    rng = np.random.default_rng(38120261206)
    rgb = rng.integers(0, 256, size=(9, 11, 3), dtype=np.uint8)
    rgb[..., 2] = 87
    exact.check(
        spatial_gaussian(rgb, 0) is rgb, "Dose zero must preserve the identical array"
    )
    for _, dose in DOSES[1:]:
        sigma = dose / GRID_MPP
        radius = int(4 * sigma)
        kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        kernel /= math.fsum(kernel)
        padded = np.pad(
            rgb, ((radius, radius), (radius, radius), (0, 0)), mode="symmetric"
        )
        spans = np.lib.stride_tricks.sliding_window_view(
            padded, (kernel.size, kernel.size), axis=(0, 1)
        )
        inspect = np.rint(np.einsum("yxcrs,r,s->yxc", spans, kernel, kernel)).astype(
            np.uint8
        )
        actual = spatial_gaussian(rgb, dose)
        exact.check(
            np.array_equal(inspect, actual) and np.all(actual[..., 2] == 87),
            "Independent Gaussian or channel check failed",
        )


def sobel_energy(rgb):
    start = baseline.CORE_START
    stop = start + 256
    luma = (
        np.einsum(
            "...i,i->...",
            rgb[start:stop, start:stop],
            [0.299, 0.587, 0.114],
            dtype=np.float64,
        )
        / 255
    )
    gradients = [
        ndimage.sobel(luma, axis=axis)[1:-1, 1:-1] / (8 * GRID_MPP) for axis in (0, 1)
    ]
    return float(np.mean(gradients[0] ** 2 + gradients[1] ** 2))


def prepare(capture):
    geometry, path, manifest, centers, spots, hypotheses, protocol, reference = capture
    mpp = next(x["mpp_nominal"] for x in hypotheses if x["id"] == "base")
    radii = {
        "nominal_55um": protocol["primary_diameter_um"] / 2,
        "author_native_px_disk": mpp * protocol["secondary_diameter_native_px"] / 2,
    }
    images = {}
    for role, center in centers.items():
        maximum = np.asarray(geometry["contexts"][role]["maximum_bounds_xyxy"])
        rgb = exact.local_rgb(path.parent, manifest["contexts"][role], maximum)
        images[role] = baseline.area_image(rgb, maximum, center, mpp)
    return images, spots, radii, mpp, reference


def evaluate(capture, model, dose):
    images, spots, radii, mpp, reference = capture
    observed = {rule: {} for rule in radii}
    energy = {}
    session, input_name, output_name = model
    for role, image in images.items():
        perturbed = spatial_gaussian(image, dose)
        exact.check(
            dose == 0 or not np.array_equal(image, perturbed),
            "Expected altered RGB at positive dose",
        )
        energy[role] = sobel_energy(perturbed)
        (raw,) = session.run(
            [output_name],
            {
                input_name: perturbed[np.newaxis].astype(np.float32)
                * np.float32(1 / 255.0)
            },
        )
        posterior = raw[0]
        exact.check(
            posterior.shape
            == (baseline.SIZE, baseline.SIZE, len(baseline.hoibo.CLASSES))
            and np.isfinite(posterior).all()
            and posterior.min() >= 0
            and posterior.max() <= 1
            and np.allclose(posterior.sum(axis=-1), 1, atol=1e-5, rtol=0),
            "Invalid exact institutional probabilities",
        )
        for spot, name in exact.SPOT_CONTEXT.items():
            if name == role:
                location = exact.GRID_HALF_UM + spots[spot] * mpp
                for rule, radius in radii.items():
                    observed[rule][spot] = baseline.spot_means(
                        posterior, location, radius
                    )
    return {
        "nominal_mpp": mpp,
        "hoibo_forwards": len(images),
        "disk_rules": {
            rule: {
                "hoibo_spot_means": values,
                "hoibo_tumor_minus_fibrous": {
                    pair: {ch: values[t][ch] - values[f][ch] for ch in CLASSES}
                    for pair, (t, f) in exact.PAIRS.items()
                },
                "beetle_pinned_base_total": reference["per_scale"]["base"][rule],
            }
            for rule, values in observed.items()
        },
    }, energy


def per_dose(row, energy, dose, original):
    output = {
        "sigma_nominal_um": dose,
        "measured": row,
        "central_sobel_energy_inverse_nominal_um2": energy,
        "paired": {},
    }
    for rule, current in row["disk_rules"].items():
        prior = original["disk_rules"][rule]
        output["paired"][rule] = {
            "spot_mean_delta": {
                spot: {
                    ch: value[ch] - prior["hoibo_spot_means"][spot][ch]
                    for ch in CLASSES
                }
                for spot, value in current["hoibo_spot_means"].items()
            },
            "contrasts": {
                pair: {
                    ch: {
                        "delta": score - prior["hoibo_tumor_minus_fibrous"][pair][ch],
                        "direction": "positive"
                        if score > 0
                        else "negative"
                        if score < 0
                        else "tie",
                        "strict_sign_flip": score
                        * prior["hoibo_tumor_minus_fibrous"][pair][ch]
                        < 0,
                    }
                    for ch, score in classes.items()
                }
                for pair, classes in current["hoibo_tumor_minus_fibrous"].items()
            },
        }
    return output


def summarize(doses):
    cells = [disk for label, _ in DOSES[1:] for disk in doses[label]["paired"].values()]
    fibrous = [x["spot_mean_delta"]["fibrous_control"] for x in cells]
    rises = [x for x in fibrous if x["total_epithelium"] > 0]
    counts = {}
    for channel in CLASSES:
        contrasts = [
            row[channel] for disk in cells for row in disk["contrasts"].values()
        ]
        counts[channel] = {
            "paired_contrast_comparisons": len(contrasts),
            "strict_sign_flips": sum(c["strict_sign_flip"] for c in contrasts),
            "larger_signed_contrast": sum(c["delta"] > 0 for c in contrasts),
            "smaller_signed_contrast": sum(c["delta"] < 0 for c in contrasts),
            "separated_fibrous_spot_comparisons": len(fibrous),
            "separated_fibrous_score_increases": sum(
                row[channel] > 0 for row in fibrous
            ),
        }
    return {
        "by_channel": counts,
        "among_separated_fibrous_total_increases": {
            "comparisons": len(rises),
            "invasive_component_larger": sum(
                row["invasive"] > row["benign"] + row["in_situ"] for row in rises
            ),
            "benign_plus_in_situ_component_larger": sum(
                row["invasive"] < row["benign"] + row["in_situ"] for row in rises
            ),
        },
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "model",
        "output",
        *(
            f"{case.lower()}-{piece}"
            for case in CASES
            for piece in ("quality-seal", "geometry", "manifest")
        ),
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = exact.read(args.lock, LOCK_SHA)
    pins = lock["pins"]
    for key, worker in (
        ("e380_worker", baseline),
        ("coordinate_and_disk_worker", exact),
        ("hoibo_session_worker", baseline.hoibo),
    ):
        exact.check(
            exact.file_digest(Path(worker.__file__)) == pins[key],
            "Frozen worker changed",
        )
    old_lock = exact.read(
        baseline.REPORT / "e380-hoibo-m2-p13-spot-comparison-lock.json",
        pins["e380_protocol"],
    )
    old_result = exact.read(
        baseline.REPORT / "e380-hoibo-m2-p13-spot-comparison.json", pins["e380_result"]
    )
    exact.check(
        pins["e380_protocol"] == old_result["lock_sha256"] == baseline.LOCK_SHA
        and pins["e380_worker"] == old_result["worker_sha256"]
        and ort.__version__ == old_result["onnx_runtime"] == "1.23.2"
        and pins["hoibo_model"]
        == old_result["hoibo_model_sha256"]
        == baseline.hoibo.MODEL_SHA256
        and old_result["threads"] == 4
        and old_result["provider"] == "CPUExecutionProvider"
        and [dose for _, dose in DOSES] == lock["sigma_nominal_um"],
        "Changed E380 execution baseline or perturbation schedule",
    )
    released = {name: baseline.load_capture(args, name, old_lock) for name in CASES}
    verify_gaussian()
    prepared = {name: prepare(data) for name, data in released.items()}
    model = baseline.hoibo._session(ort, args.model, 4)
    orig = {name: evaluate(data, model, 0) for name, data in prepared.items()}
    exact.check(
        all(orig[name][0] == old_result["captures"][name] for name in CASES),
        "E380 exact all-class baseline failed before any perturbed forward",
    )
    results = {}
    for name, data in prepared.items():
        expected, energy = orig[name]
        row = {"intact": per_dose(expected, energy, 0, expected)}
        for label, dose in DOSES[1:]:
            changed, current = evaluate(data, model, dose)
            exact.check(
                all(0 <= current[key] < energy[key] for key in current),
                "Expected monotone digital bandwidth reduction",
            )
            row[label] = per_dose(changed, current, dose, expected)
            energy = current
        results[name] = {"doses": row, "descriptive_paired_counts": summarize(row)}
    exact.write(
        args.output,
        {
            "experiment": "E381",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": exact.file_digest(Path(__file__)),
            "model_grid_nominal_um_per_pixel": GRID_MPP,
            "original_e380_result_sha256": pins["e380_result"],
            "original_e380_full_baseline_exact_before_perturbation": True,
            "hoibo_model_sha256": pins["hoibo_model"],
            "provider": "CPUExecutionProvider",
            "threads": 4,
            "onnx_runtime": ort.__version__,
            "forwards": len(CASES) * len(DOSES) * len(exact.CONTEXT_IDS),
            "captures": results,
        },
    )


if __name__ == "__main__":
    main()
