"""E636 with uniform and permuted weight controls for every representation (E636-1).

E636 has these controls for C=24 only, so it cannot test epithelial weighting for
the C=16 arm of the final model. This worker runs E636 and adds the missing
controls and component contrasts. The E636 arms, fits and replays stay the same.
``run_corrected_epithelium`` starts it on the corrected epithelium scores.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e636_h1_panther_multiscale_epi_fcos as e636
from scripts.ml.e595_ridge_core import (
    POOL_WORKERS,
    WIDTH,
    cohort_draws,
    dual_predictions,
    miss_transitions,
    paired_contrast,
)
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    ALPHA_ONE,
    COLUMNS,
    extract_clean_bag,
    weighted_panther_proto_block,
)


EXPERIMENT = "E636-1"
ARCHIVED_BLOCKS = ("c16_epi", "c24_unif", "c24_epi", "c24_perm", "c32_epi")
REPRESENTATIONS = ("c16", "c24", "c32", "ms_c16_24", "ms_c16_24_32")
score_archived_arms = e636._score_split_arms
summarize_archived_arms = e636.summarize_cohort


def encode_fold(slide_indices, ids, splits, archives, models, scratch):
    """Encode each bag once with epithelial, uniform and permuted tile weights."""
    n = len(slide_indices)
    blocks = {
        f"c{c}_{kind}": np.empty((n, c * (1 + WIDTH)), dtype=np.float32)
        for c in e636.SCALES
        for kind in ("epi", "unif", "perm")
    }
    pca = models[e636.SCALES[0]].pca

    def encode_one(row):
        index = int(slide_indices[row])
        slide = str(ids[index])
        vectors, w_epi, w_perm, _, _ = extract_clean_bag(
            archives[str(splits[index])].table(slide, scratch, list(COLUMNS)), slide
        )
        projected = pca.transform(vectors.astype(np.float32, copy=False))
        effective = []
        for c in e636.SCALES:
            resp = models[c].gmm.predict_proba(projected)
            for kind, weights in (("unif", None), ("perm", w_perm), ("epi", w_epi)):
                blocks[f"c{c}_{kind}"][row], eff_c = weighted_panther_proto_block(
                    vectors, resp, weights
                )
            effective.append(eff_c)  # E636 reports the epithelial value.
        return effective

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        effective = list(pool.map(encode_one, range(n)))
    totals = [sum(column) for column in zip(*effective, strict=True)]
    return blocks, {
        c: total / float(n) for c, total in zip(e636.SCALES, totals, strict=True)
    }


def score_split_arms(
    slide_indices, fit, held, blocks, gm_uniform, gm_epi, gm_perm, target, *groups
):
    """Score the E636 arms, then the same representations with control weights."""
    preds, betas = score_archived_arms(
        slide_indices,
        fit,
        held,
        {key: blocks[key] for key in ARCHIVED_BLOCKS},
        gm_uniform,
        gm_epi,
        gm_perm,
        target,
        *groups,
    )
    position = {int(index): row for row, index in enumerate(slide_indices)}
    fit_rows = np.array([position[int(index)] for index in fit])
    held_rows = np.array([position[int(index)] for index in held])
    controls = {}
    for kind, label, gm in (
        ("unif", "unif", gm_uniform),
        ("perm", "permuted", gm_perm),
    ):
        grams = []
        for c in e636.SCALES:
            block = blocks[f"c{c}_{kind}"].astype(np.float64)
            grams.append(block @ block.T)
        grams.append(e636.average_energy_balanced_grams(grams[:2], fit_rows))
        grams.append(e636.average_energy_balanced_grams(grams[:3], fit_rows))
        gram_mean = gm[np.ix_(slide_indices, slide_indices)]
        for name, gram in zip(REPRESENTATIONS, grams, strict=True):
            controls[f"panther_{name}_{label}"] = dual_predictions(
                gram_mean + gram, target[slide_indices], fit_rows, held_rows, ALPHA_ONE
            )[0][:, 0]
    return controls | preds, betas


def component_contrasts():
    """Yield candidate, baseline and role for each component of each arm."""
    for name in REPRESENTATIONS:
        epi = f"panther_{name}_epi"
        linear, interaction = f"{epi}_plus_fcos_lin", f"{epi}_plus_fcos_inter"
        yield epi, f"panther_{name}_unif", "epithelial_vs_uniform"
        yield epi, f"panther_{name}_permuted", "epithelial_vs_permuted"
        yield linear, epi, "mitotic_density_vs_none"
        yield interaction, linear, "interaction_vs_linear"
        yield interaction, "uniform", "arm_vs_e563"


def summarize_cohort(cohort, target, families, scores, *expected):
    """Add the component contrasts that E636 does not report."""
    summary = summarize_archived_arms(cohort, target, families, scores, *expected)
    draws = cohort_draws(target, families)
    for candidate, baseline, role in component_contrasts():
        key = f"{candidate}_minus_{baseline}"
        if key not in summary["contrasts"]:
            pair = target, scores[candidate], scores[baseline]
            summary["contrasts"][key] = (
                paired_contrast(*pair, draws) | miss_transitions(*pair) | {"role": role}
            )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    e636._encode_fold_multiscale = encode_fold
    e636._score_split_arms = score_split_arms
    e636.summarize_cohort = summarize_cohort
    with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
        result = e636.run(json.loads(args.config.read_bytes()), args.scratch)
    result["experiment"] = EXPERIMENT
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
