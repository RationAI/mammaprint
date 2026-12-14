"""Score the fixed E649 C16 review model on the historical test set."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.e595_ridge_core import ARCHIVE_URI, POOL_WORKERS, WIDTH, arm_metrics
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e628_h1_panther_epithelial_fcos import PCA_DIM, PrototypeModel
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    apply_ols_fcos_interaction,
)
from scripts.ml.run_e642_e636_test_inference import (
    TEST,
    TEST_SLIDES,
    encode,
    load_test_density,
    mark,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E650"
C = 16
ARM = "panther_c16_epi_plus_fcos_inter"


def load_frozen_model(path):
    shapes = {
        "pca_mean": (WIDTH,),
        "pca_explained_variance": (PCA_DIM,),
        "gmm_weights": (C,),
        "gmm_means": (C, PCA_DIM),
        "gmm_covariances": (C, PCA_DIM),
        "gmm_precisions_cholesky": (C, PCA_DIM),
        "mean_weights": (WIDTH,),
        "prototype_weights": (C * (1 + WIDTH),),
        "ridge_offset": (),
        "fcos_beta": (4,),
    }
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in shapes}
        components = data["pca_components"]
    for key, shape in shapes.items():
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid frozen C16 array {key}")
    if (
        components.ndim != 2
        or components.shape[1] != WIDTH
        or components.shape[0] < PCA_DIM
        or not np.isfinite(components).all()
    ):
        raise ValueError("Invalid frozen C16 PCA components")
    pca = PCA(n_components=PCA_DIM)
    pca.mean_, pca.components_ = arrays["pca_mean"], components[:PCA_DIM]
    pca.explained_variance_ = arrays["pca_explained_variance"]
    pca.n_features_in_, pca.n_components_ = WIDTH, PCA_DIM
    gmm = GaussianMixture(n_components=C, covariance_type="diag")
    gmm.weights_, gmm.means_ = arrays["gmm_weights"], arrays["gmm_means"]
    gmm.covariances_ = arrays["gmm_covariances"]
    gmm.precisions_cholesky_ = arrays["gmm_precisions_cholesky"]
    gmm.n_features_in_ = PCA_DIM
    return PrototypeModel(pca, gmm, C), arrays


def assess(target, scores, families):
    if not np.isfinite(target).all() or len(np.unique(target >= 0)) != 2:
        raise ValueError("Invalid test labels or single-class test cohort")
    correlation = float(spearmanr(target, scores).statistic)
    return {
        "slides": len(scores),
        "families": len(set(families)),
        "metrics": arm_metrics(target, scores) | {"spearman": correlation},
    }


def run(config, output, scratch):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new protected output directory")
    mark(scratch, "review-model")
    review_path = Path(config["review_receipt"])
    model_path = Path(config["frozen_model"])
    review = json.loads(review_path.read_bytes())
    model_sha = file_digest(model_path)
    if (
        review["experiment"] != "E649"
        or review["arm"] != ARM
        or review["test_inputs"]
        or review["fit_slides"] != 1427
        or review["review_slides"] != 304
        or review["replay"]["absolute_tolerances"] != config["replay_tolerances"]
        or review["artifacts"][model_path.name] != model_sha
    ):
        raise ValueError("Expected the checksum-verified E649 review fit")
    model, head = load_frozen_model(model_path)

    mark(scratch, "test-inputs")
    mapping_path = check_file(config["data_mapping"])
    mapping = load_membership(mapping_path)
    ids = sorted(slide for slide, row in mapping.items() if row.split == "test")
    if len(ids) != TEST_SLIDES:
        raise ValueError("Unexpected frozen test roster")
    dev_families = {
        canonical_family(row.record_num)
        for row in mapping.values()
        if row.split != "test"
    }
    families = np.array([canonical_family(mapping[slide].record_num) for slide in ids])
    overlap = set(families) & dev_families
    disjoint = ~np.isin(families, sorted(overlap))
    test = config["test"]
    uri = test["archive_uri"]
    match = ARCHIVE_URI.fullmatch(uri)
    if match is None or not match[1].endswith("_test"):
        raise ValueError("Expected a published H1 test archive URI")
    archive = Archive.open(uri)
    if archive.files.keys() != set(ids) or any(
        type(row["bytes"]) is not int or row["bytes"] <= 0
        for row in archive.files.values()
    ):
        raise ValueError("H1 test archive does not match the frozen test roster")
    densities = load_test_density(ids, test["fcos"])

    mark(scratch, "test-inference")

    def score_bag(slide):
        mean, block, kept, total = encode(archive, slide, scratch, model)
        h1 = mean @ head["mean_weights"] + block @ head["prototype_weights"]
        return h1 + head["ridge_offset"], kept, total

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        h1, kept, total = zip(*pool.map(score_bag, ids), strict=True)
    clean, parent = sum(kept), sum(total)
    if (clean, parent) != (test["kept_tiles"], test["parent_tiles"]):
        raise ValueError("E562 test parent or Residual90 tile count changed")
    scores = apply_ols_fcos_interaction(
        head["fcos_beta"], np.asarray(h1), np.log1p(densities)
    )
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite E650 test predictions")

    with TemporaryDirectory(prefix=".e650-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / TEST, ids=np.asarray(ids), scores=scores, family_disjoint=disjoint
        )
        predictions_sha = file_digest(stage / TEST)
        mark(scratch, "test-evaluation")
        labels = load_membership(mapping_path, labels="test")
        target = np.array([labels[slide].target for slide in ids], dtype=np.float64)
        cohorts = {"test": assess(target, scores, families)}
        primary = "test"
        if overlap:
            primary = "test_family_disjoint"
            cohorts[primary] = assess(
                target[disjoint], scores[disjoint], families[disjoint]
            )
        result = {
            "experiment": EXPERIMENT,
            "arm": ARM,
            "config_sha256": digest(config),
            "source_review_packet_id": review["packet_id"],
            "frozen_model_sha256": model_sha,
            "test_archive_inventory_sha256": digest(archive.files),
            "test_inputs": test,
            "test_family_overlap_families": len(overlap),
            "primary_test_cohort": primary,
            "cohorts": cohorts,
            "artifacts": {TEST: predictions_sha},
        }
        write_json(stage / "aggregate.json", result)
        mark(scratch, "publish")
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        result = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
