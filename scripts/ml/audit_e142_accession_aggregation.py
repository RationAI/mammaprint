"""Replay sealed E17 scores and audit equal-index accession averaging."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import load_cohorts
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_score_shape import verify_baseline
from scripts.ml.run_l2_cm5_tile_dispersion import ridge


CONFIG_SHA = "a9db5bfbe9bea6f67d0136e24ac9d4d241315bf01e8d7a9cef3095b56984e731"
E17_SHA = "8150f07ef152038efab6184e31baf931419907c2f5ad899001dc8c862b335fce"
E42_SHA = "a8fe9d64a24da783c1508ebbda6a9bb37cc3e9b94f000f9f85a3fa07cead2337"
PROTOCOL_SHA = "faf4b0296df5adf1e7ca0addee67099288d85f363933d683da18e95ee3201734"
REPLICATES = 2_000


def load_json(path, sha):
    if file_digest(path) != sha:
        raise ValueError(f"Changed locked input {path.name}")
    return json.loads(path.read_bytes())


def icc(scores):
    """One-way absolute agreement for two exchangeable images per accession."""
    mean = np.mean(scores, axis=-1)
    between = 2 * np.var(mean, axis=-1, ddof=1)
    within = np.mean(np.var(scores, axis=-1, ddof=1), axis=-1)
    single = np.divide(
        between - within,
        between + within,
        out=np.full_like(between, np.nan),
        where=(between + within) > 0,
    )
    averaged = np.divide(
        between - within, between, out=np.full_like(between, np.nan), where=between > 0
    )
    return single, averaged, between, within


def interval(values):
    finite = values[np.isfinite(values)]
    return {
        "p025_p975": list(np.quantile(finite, [0.025, 0.975])) if len(finite) else None,
        "valid_resamples": len(finite),
    }


def summarize(scores, y):
    n = len(y)
    if not n:
        return {"pairs": 0}
    residual = scores - y[:, None]
    pooled = scores.mean(axis=1)
    squared_errors = residual**2
    mae = abs(residual)
    pool_absolute = abs(pooled - y)
    high_label = y < 0
    single_high = scores < 0
    mean_high = pooled < 0
    single_right = single_high == high_label[:, None]
    mean_right = mean_high == high_label
    deltas = pool_absolute - mae.mean(axis=1)
    sign_changes = mean_right.astype(float) - single_right.mean(axis=1)
    if (deltas > 1e-14).any():
        raise AssertionError("Equal-index average breaks absolute-error convexity")
    result = {
        "pairs": n,
        "reference_high_risk": int(high_label.sum()),
        "opposite_image_calls": int(
            np.count_nonzero(single_high[:, 0] != single_high[:, 1])
        ),
        "median_absolute_score_gap": float(np.median(abs(scores[:, 0] - scores[:, 1]))),
        "median_within_accession_score_sd": float(
            np.median(np.std(scores, axis=1, ddof=1))
        ),
        "single_uniform_expected_correct": float(single_right.mean(axis=1).sum()),
        "mean_correct": int(mean_right.sum()),
        "single_column_correct": single_right.sum(axis=0).tolist(),
        "single_uniform_expected_high_risk": float(single_high.mean(axis=1).sum()),
        "mean_predicted_high_risk": int(mean_high.sum()),
        "single_uniform_mae": float(mae.mean()),
        "single_column_mae": mae.mean(axis=0).tolist(),
        "mean_mae": float(pool_absolute.mean()),
        "single_uniform_rmse_from_expected_mse": float(np.sqrt(squared_errors.mean())),
        "mean_rmse": float(np.sqrt(np.mean((pooled - y) ** 2))),
        "delta_mae": float(deltas.mean()),
        "delta_accuracy": float(sign_changes.mean()),
        "leave_one_pair_out_delta_mae_range": [
            float(min((deltas.sum() - deltas) / (n - 1))),
            float(max((deltas.sum() - deltas) / (n - 1))),
        ]
        if n > 1
        else None,
        "icc": None,
        "case_bootstrap": None,
    }
    if n >= 3:
        single_icc, mean_icc, between, within = icc(scores)
        result["icc"] = {
            "single": float(single_icc) if np.isfinite(single_icc) else None,
            "average_of_two": float(mean_icc) if np.isfinite(mean_icc) else None,
            "between_mean_square": float(between),
            "within_mean_square": float(within),
        }
    if n >= 8:
        draw = np.random.default_rng(142).integers(n, size=(REPLICATES, n))
        result["case_bootstrap"] = {
            "delta_mae": interval(deltas[draw].mean(axis=1)),
            "delta_accuracy": interval(sign_changes[draw].mean(axis=1)),
            "icc_single": interval(icc(scores[draw])[0]),
        }
    return result


def run(args):
    cfg = load_json(args.e17 / "inputs.json", CONFIG_SHA)
    seal = load_json(args.e17 / "result/manifest.json", E17_SHA)
    metadata = load_json(args.e42, E42_SHA)
    if (
        seal["config_sha256"] != CONFIG_SHA
        or metadata["paired_normalized_accession_families"] != 18
        or metadata["pairs_same_source_object_path"] != 0
        or any(
            metadata[k]
            for k in (
                "pairs_with_explicit_section_id_link",
                "pairs_with_explicit_verified_same_block",
                "pairs_with_explicit_verified_rescan",
            )
        )
        or file_digest(args.protocol) != PROTOCOL_SHA
    ):
        raise ValueError("E17, E42 provenance or E142 protocol changed")
    pair_csv = args.e17 / "result/pairs.private.csv"
    if file_digest(pair_csv) != seal["artifacts"][pair_csv.name]:
        raise ValueError("E17 quartets changed")
    with pair_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    roster = load_reference_roster(cfg)
    cohorts = load_cohorts(cfg, roster)
    train, val = cohorts["train"], cohorts["val"]
    if tuple(cfg["counts"]) != (1428, 304) or (len(train.slides), len(val.slides)) != (
        1428,
        304,
    ):
        raise ValueError("Development scope changed")
    slides = train.slides + val.slides
    records = np.concatenate((train.records, val.records))
    family = np.array([canonical_family(s) for s in records])
    y = np.concatenate((train.target, val.target))
    split = np.repeat(("train", "val"), cfg["counts"])
    index = {name: i for i, name in enumerate(slides)}
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    features, _ = load_l2(
        cfg["l2_cm5_cache"], slides, records, y, split, cfg["embedding_width"]
    )

    seen = set()
    coverage = Counter()
    proxy = {key: [] for key in ("train", "val")}
    max_error = 0.0
    assignments = (
        "repeat_slide_1",
        "repeat_slide_2",
        "control_slide_1",
        "control_slide_2",
    )
    with threadpool_limits(limits=2, user_api="blas"):
        _, baseline_error = verify_baseline(
            cfg, {(): ridge(features, y, tr)}, features, va, val
        )
        for row in rows:
            a, b, c, d = (index[row[key]] for key in assignments)
            short = (a, b, c, d)
            if (
                len(set(short)) != 4
                or family[a] != family[b]
                or len({family[a], family[c], family[d]}) != 3
                or family[a] in seen
            ):
                raise ValueError("Invalid E17 quartet")
            seen.add(family[a])
            held_families = family[list(short)]
            fit = tr[~np.isin(family[tr], held_families)]
            if np.isin(family[fit], held_families).any() or len(fit) != int(
                row["training_slides"]
            ):
                raise ValueError("E17 training selection failed parity")
            w, intercept = ridge(features, y, fit)
            p = features[list(short)] @ w + intercept
            numeric = {
                "repeat_target_abs_delta": abs(y[a] - y[b]),
                "control_target_abs_delta": abs(y[c] - y[d]),
                "repeat_score_abs_delta": abs(p[0] - p[1]),
                "control_score_abs_delta": abs(p[2] - p[3]),
            }
            labels = {
                "cross_split": split[a] != split[b],
                "repeat_matching_exact_record": records[a] == records[b],
                "repeat_score_sign_disagrees": (p[0] < 0) != (p[1] < 0),
                "control_score_sign_disagrees": (p[2] < 0) != (p[3] < 0),
                "repeat_target_sign_disagrees": (y[a] < 0) != (y[b] < 0),
            }
            max_error = max(
                max_error, *(abs(float(row[k]) - v) for k, v in numeric.items())
            )
            if max_error > 1e-11 or any(
                (row[k] == "True") != bool(v) for k, v in labels.items()
            ):
                raise ValueError("Replayed E17 score gap or sign changed")
            group = "cross_split" if split[a] != split[b] else str(split[a])
            shared = y[a] == y[b]
            same_record = records[a] == records[b]
            coverage[(group, "all")] += 1
            coverage[(group, "identical_index")] += int(shared)
            coverage[(group, "identical_record_and_index")] += int(
                shared and same_record
            )
            if group != "cross_split" and shared:
                proxy[group].append((p[:2], y[a], same_record))

    if len(seen) != metadata["paired_normalized_accession_families"]:
        raise ValueError("Missing E17 families")
    groups = {}
    for group, members in proxy.items():
        groups[group] = {}
        for name, exact in (
            ("equal_recorded_index", False),
            ("same_record_and_index", True),
        ):
            selected = [(s, v) for s, v, r in members if r or not exact]
            if selected:
                s, v = zip(*selected, strict=True)
                groups[group][name] = summarize(np.array(s), np.array(v))
            else:
                groups[group][name] = {"pairs": 0}
    result = {
        "scope": "same_split_equal_recorded_index_accession_proxy",
        "input_sha256": {
            "worker": file_digest(Path(__file__)),
            "e17_config": CONFIG_SHA,
            "e17_manifest": E17_SHA,
            "e17_pairs": seal["artifacts"][pair_csv.name],
            "e42_provenance": E42_SHA,
            "e142_protocol": PROTOCOL_SHA,
        },
        "verified_same_assay_and_section_pairs": 0,
        "quartets_replayed": len(seen),
        "historic_baseline_max_abs": baseline_error,
        "e17_quartet_gap_max_abs": float(max_error),
        "bootstrap_replicates": REPLICATES,
        "pair_coverage": {
            g: {
                k: coverage[(g, k)]
                for k in ("all", "identical_index", "identical_record_and_index")
            }
            for g in ("train", "val", "cross_split")
        },
        "results": groups,
    }
    with args.output.open("x") as handle:
        json.dump(result, handle, allow_nan=False, sort_keys=True, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("e17", "e42", "protocol", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    run(parser.parse_args())
