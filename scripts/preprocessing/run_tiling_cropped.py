"""Split tiling across multiple parallel k8s jobs.

Four modes, run in order:

    1. split  -- run ON THE CLUSTER directly.
                 Reads data_mapping.csv and writes N chunk CSVs to shared storage.

    2. submit -- run LOCALLY.
                 Submits N tiling k8s jobs, one per chunk.

    3. join   -- run ON THE CLUSTER directly.
                 Reads per-chunk MLflow artifacts, concatenates, and logs the
                 merged dataset.

    4. partition -- run ON THE CLUSTER directly.
                 Reads the merged dataset from MLflow, splits slides into
                 train/val/test subsets, and logs three split datasets.

Usage:
    # On cluster:
    python scripts/preprocessing/run_tiling_cropped.py split

    # Locally:
    python scripts/preprocessing/run_tiling_cropped.py submit

    # On cluster (after all tiling jobs finish):
    python scripts/preprocessing/run_tiling_cropped.py join

    # On cluster (after join finishes):
    python scripts/preprocessing/run_tiling_cropped.py partition

    # On cluster (partition an arbitrary MLflow dataset artifact URI):
    python scripts/preprocessing/run_tiling_cropped.py partition \
        --dataset-uri mlflow-artifacts:/<experiment_id>/<run_id>/artifacts/<dataset_name>
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from mlflow.tracking import MlflowClient

# ---------------------------------------------------------------------------
# Configuration -- edit these
# ---------------------------------------------------------------------------
EXPERIMENT = "preprocessing/tiling/tissue_only/mou_1_224"
DATA_NAME = "mou_1_224_tissue"
GIT_BRANCH = "fix/tiling-shm"
NUM_JOBS = 12

DATA_MAPPING = "/mnt/projects/mammaprint/data_mapping.csv"
SPLITS_DIR = "/mnt/projects/mammaprint/data_mapping_splits"

CPU = 24
MEMORY = "64Gi"
SHM = "32Gi"
IMAGE = "cerit.io/rationai/base:2.0.6"
MLFLOW_EXPERIMENT = "MammaPrint"
TRACKING_URI = "http://mlflow-s3.rationai-mlflow"

TRAIN_FRACTION = 0.7
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_STATE = 42
STRATIFY_COLUMN = "type"
SPLIT_KEY_COLUMN = "path"
# ---------------------------------------------------------------------------


# ── split (run on cluster) ───────────────────────────────────────────────────

def cmd_split() -> None:
    """Read data_mapping.csv and write N chunk CSVs to shared storage."""
    import pandas as pd

    df = pd.read_csv(DATA_MAPPING)
    total = len(df)
    chunk_size = math.ceil(total / NUM_JOBS)

    out_dir = Path(SPLITS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(NUM_JOBS):
        start = i * chunk_size
        end = min(start + chunk_size, total)
        chunk = df.iloc[start:end]

        chunk_path = out_dir / f"chunk_{i}.csv"
        chunk.to_csv(chunk_path, index=False)
        print(f"  chunk_{i}: slides {start}-{end - 1} ({len(chunk)} slides) -> {chunk_path}")

    print(f"\nWrote {NUM_JOBS} chunks to {out_dir}")
    print("Now run locally:\n  python scripts/preprocessing/run_tiling_cropped.py submit")


# ── submit (run locally) ─────────────────────────────────────────────────────

def cmd_submit() -> None:
    """Submit N tiling k8s jobs, one per chunk."""
    from kube_jobs import storage, submit_job

    print(f"Submitting {NUM_JOBS} tiling jobs")
    for i in range(NUM_JOBS):
        chunk_path = f"{SPLITS_DIR}/chunk_{i}.csv"
        chunk_data_name = f"{DATA_NAME}_chunk{i}"
        job_name = f"mammaprint-tiling-{DATA_NAME.replace('_', '-')}-chunk{i}"

        submit_job(
            job_name=job_name,
            username="kissmi",
            image=IMAGE,
            cpu=CPU,
            memory=MEMORY,
            shm=SHM,
            gpu=None,
            public=False,
            script=[
                "git clone https://github.com/rationAI/mammaprint workdir",
                "cd workdir",
                f"git checkout {GIT_BRANCH}",
                f"export MLFLOW_TRACKING_URI={TRACKING_URI}",
                "uv sync --frozen",
                (
                    f"uv run -m preprocessing.tiling +experiment={EXPERIMENT} "
                    f"dataset.paths.data_mapping={chunk_path} "
                    f"data_name={chunk_data_name} "
                    "dataset.mlflow_uris.tissue_masks=mlflow-artifacts:/3/50c597ac29784808bd89d55d9912f699/artifacts/tissue_masks"
                ),
            ],
            storage=[storage.secure.DATA, storage.secure.PROJECTS],
        )
        print(f"  Submitted {job_name}")

    print(f"\nAll {NUM_JOBS} jobs submitted. After all finish, run on cluster:\n"
          f"  python scripts/preprocessing/run_tiling_cropped.py join")


# ── join (run on cluster) ────────────────────────────────────────────────────

def _find_artifact_uri(
    client: MlflowClient, experiment_id: str, data_name: str
) -> str:
    """Find the artifact URI for a chunk run by its data_name param."""
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"params.data_name = '{data_name}'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError(f"No MLflow run found for data_name='{data_name}'. Has the job finished?")
    run = runs[0]
    print(f"  {data_name}: run_id={run.info.run_id} status={run.info.status}")
    return f"{run.info.artifact_uri}/{data_name}"


def _find_dataset_artifact_uri(
    client: MlflowClient, experiment_id: str, data_name: str
) -> str:
    """Find a dataset artifact URI, falling back to scanning recent runs."""
    from mlflow.artifacts import download_artifacts

    try:
        return _find_artifact_uri(client, experiment_id, data_name)
    except ValueError:
        pass

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        order_by=["start_time DESC"],
        max_results=100,
    )
    for run in runs:
        candidate_uri = f"{run.info.artifact_uri}/{data_name}"
        try:
            download_artifacts(candidate_uri)
        except Exception:
            continue

        print(
            f"  {data_name}: run_id={run.info.run_id} status={run.info.status} "
            "(found by artifact scan)"
        )
        return candidate_uri

    raise ValueError(f"No MLflow dataset artifact found for '{data_name}'")


def _load_dataset_frames(
    client: MlflowClient, experiment_id: str, data_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download a dataset artifact from MLflow and load slides/tiles parquet files."""
    uri = _find_dataset_artifact_uri(client, experiment_id, data_name)
    return _load_dataset_frames_from_uri(uri)


def _load_dataset_frames_from_uri(uri: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download a dataset artifact from a direct MLflow URI and load parquet files."""
    import pandas as pd
    from mlflow.artifacts import download_artifacts

    local_dir = Path(download_artifacts(uri))
    slides = pd.read_parquet(local_dir / "slides.parquet")
    tiles = pd.read_parquet(local_dir / "tiles.parquet")
    return slides, tiles


def _dataset_name_from_uri(dataset_uri: str) -> str:
    """Infer the dataset name from the last path component of an MLflow URI."""
    dataset_name = Path(dataset_uri.rstrip("/")).name
    if dataset_name in {"", ".", "artifacts"}:
        raise ValueError(
            "Could not infer dataset name from --dataset-uri. Pass a URI ending in the dataset directory "
            "or use --output-data-name."
        )
    return dataset_name


def _stratify_labels(slides: pd.DataFrame) -> pd.Series | None:
    """Return safe stratification labels or None if stratification is not possible."""
    if STRATIFY_COLUMN not in slides.columns:
        return None

    labels = slides[STRATIFY_COLUMN]
    if labels.isna().any():
        return None

    value_counts = labels.value_counts()
    if value_counts.empty or (value_counts < 2).any():
        return None

    return labels


def _train_test_split_safe(
    slides: pd.DataFrame,
    *,
    test_size: float | None = None,
    train_size: float | None = None,
    stratify: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run train_test_split, falling back to unstratified split if needed."""
    from sklearn.model_selection import train_test_split

    try:
        return train_test_split(
            slides,
            test_size=test_size,
            train_size=train_size,
            random_state=RANDOM_STATE,
            stratify=stratify,
        )
    except ValueError:
        if stratify is None:
            raise

        print("  Stratified split not possible for this subset, falling back to random split")
        return train_test_split(
            slides,
            test_size=test_size,
            train_size=train_size,
            random_state=RANDOM_STATE,
            stratify=None,
        )


def _split_slides_train_val_test(
    slides: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split slides into train/val/test subsets, preserving slide-level isolation."""
    total_fraction = TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION
    if not math.isclose(total_fraction, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION must equal 1.0")

    if len(slides) < 3:
        raise ValueError("Need at least 3 slides to create train/val/test splits")

    stratify = _stratify_labels(slides)
    train_slides, temp_slides = _train_test_split_safe(
        slides,
        test_size=VAL_FRACTION + TEST_FRACTION,
        stratify=stratify,
    )

    temp_stratify = _stratify_labels(temp_slides)
    val_ratio_within_temp = VAL_FRACTION / (VAL_FRACTION + TEST_FRACTION)
    val_slides, test_slides = _train_test_split_safe(
        temp_slides,
        train_size=val_ratio_within_temp,
        stratify=temp_stratify,
    )

    return train_slides, val_slides, test_slides


def _subset_tiles_for_slides(tiles: pd.DataFrame, slides: pd.DataFrame) -> pd.DataFrame:
    """Keep only tiles belonging to the provided slides."""
    slide_ids = slides["id"]
    return tiles[tiles["slide_id"].isin(slide_ids)].copy()


def _get_split_key_series(slides: pd.DataFrame, split_key_column: str) -> pd.Series:
    """Return the stable slide identifier used to keep partitions aligned across levels."""
    if split_key_column not in slides.columns:
        raise ValueError(
            f"Split key column '{split_key_column}' not found in slides dataset. "
            f"Available columns: {', '.join(slides.columns.astype(str))}"
        )

    raw_split_keys = slides[split_key_column]
    if raw_split_keys.isna().any():
        raise ValueError(f"Split key column '{split_key_column}' contains missing values")
    split_keys = raw_split_keys.astype(str)
    if split_keys.duplicated().any():
        duplicated = split_keys[split_keys.duplicated()].iloc[0]
        raise ValueError(
            f"Split key column '{split_key_column}' must be unique per slide. "
            f"Found duplicate value '{duplicated}'."
        )
    return split_keys


def _build_split_manifest(
    slides: pd.DataFrame,
    split_key_column: str,
) -> pd.DataFrame:
    """Create deterministic train/val/test assignments keyed by a stable slide identifier."""
    import pandas as pd

    working_slides = slides.copy()
    working_slides["_split_key"] = _get_split_key_series(working_slides, split_key_column)
    working_slides = working_slides.sort_values("_split_key").reset_index(drop=True)

    train_slides, val_slides, test_slides = _split_slides_train_val_test(working_slides)
    split_frames = [
        train_slides[["_split_key"]].assign(split="train"),
        val_slides[["_split_key"]].assign(split="val"),
        test_slides[["_split_key"]].assign(split="test"),
    ]
    manifest = pd.concat(split_frames, ignore_index=True)
    return manifest.rename(columns={"_split_key": split_key_column})


def _default_split_manifest_path(data_mapping_path: str) -> Path:
    """Return the default local split manifest path next to the data mapping file."""
    mapping_path = Path(data_mapping_path)
    return mapping_path.with_name(f"{mapping_path.stem}_split_manifest.csv")


def _load_split_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """Load split assignments from a local CSV or parquet file."""
    import pandas as pd

    local_path = Path(manifest_path)
    if not local_path.exists():
        raise FileNotFoundError(f"Split manifest file not found: {local_path}")
    if local_path.suffix.lower() == ".csv":
        return pd.read_csv(local_path)
    if local_path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(local_path)

    raise ValueError(
        f"Unsupported split manifest format '{local_path.suffix}'. Use .csv or .parquet."
    )


def _load_data_mapping(data_mapping_path: str) -> pd.DataFrame:
    """Load the authoritative data mapping file used to define the split universe."""
    import pandas as pd

    return pd.read_csv(data_mapping_path)


def _build_incremental_split_manifest(
    new_rows: pd.DataFrame,
    split_key_column: str,
    existing_counts: dict[str, int],
) -> pd.DataFrame:
    """Assign only new keys to splits while keeping existing assignments unchanged."""
    import pandas as pd

    if len(new_rows) == 0:
        return pd.DataFrame(columns=[split_key_column, "split"])

    target_fractions = {
        "train": TRAIN_FRACTION,
        "val": VAL_FRACTION,
        "test": TEST_FRACTION,
    }
    ordered_rows = new_rows.copy()
    ordered_rows["_split_key"] = _get_split_key_series(ordered_rows, split_key_column)
    ordered_rows = ordered_rows.sort_values("_split_key").reset_index(drop=True)

    total_final = sum(existing_counts.values()) + len(ordered_rows)
    target_counts = {
        split_name: target_fractions[split_name] * total_final for split_name in target_fractions
    }
    running_counts = existing_counts.copy()
    assignments: list[dict[str, str]] = []

    for split_key in ordered_rows["_split_key"]:
        deficits = {
            split_name: target_counts[split_name] - running_counts[split_name]
            for split_name in target_fractions
        }
        chosen_split = max(
            target_fractions,
            key=lambda split_name: (
                deficits[split_name],
                target_fractions[split_name],
                -running_counts[split_name],
                split_name,
            ),
        )
        assignments.append({split_key_column: split_key, "split": chosen_split})
        running_counts[chosen_split] += 1

    return pd.DataFrame(assignments)


def _extend_split_manifest(
    manifest: pd.DataFrame,
    data_mapping: pd.DataFrame,
    split_key_column: str,
) -> tuple[pd.DataFrame, int]:
    """Append new keys from data_mapping to an existing split manifest."""
    import pandas as pd

    required_columns = {split_key_column, "split"}
    missing_columns = required_columns - set(manifest.columns)
    if missing_columns:
        raise ValueError(
            f"Split manifest is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    normalized_manifest = manifest[[split_key_column, "split"]].copy()
    normalized_manifest[split_key_column] = normalized_manifest[split_key_column].astype(str)
    if normalized_manifest[split_key_column].duplicated().any():
        duplicated = normalized_manifest.loc[
            normalized_manifest[split_key_column].duplicated(),
            split_key_column,
        ].iloc[0]
        raise ValueError(f"Split manifest contains duplicate key '{duplicated}'")

    mapping_frame = data_mapping.copy()
    mapping_frame["_split_key"] = _get_split_key_series(mapping_frame, split_key_column)
    known_keys = set(normalized_manifest[split_key_column])
    new_rows = mapping_frame.loc[~mapping_frame["_split_key"].isin(known_keys)].copy()
    if len(new_rows) == 0:
        return normalized_manifest, 0

    existing_counts = {
        split_name: int((normalized_manifest["split"] == split_name).sum())
        for split_name in ("train", "val", "test")
    }
    appended_manifest = _build_incremental_split_manifest(
        new_rows,
        split_key_column=split_key_column,
        existing_counts=existing_counts,
    )
    updated_manifest = pd.concat(
        [normalized_manifest, appended_manifest],
        ignore_index=True,
    )
    updated_manifest = updated_manifest.sort_values(split_key_column).reset_index(drop=True)
    return updated_manifest, len(appended_manifest)


def _apply_split_manifest(
    slides: pd.DataFrame,
    manifest: pd.DataFrame,
    split_key_column: str,
) -> dict[str, pd.DataFrame]:
    """Assign each slide to train/val/test using a precomputed split manifest."""
    required_columns = {split_key_column, "split"}
    missing_columns = required_columns - set(manifest.columns)
    if missing_columns:
        raise ValueError(
            f"Split manifest is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    working_slides = slides.copy()
    working_slides["_split_key"] = _get_split_key_series(working_slides, split_key_column)
    manifest = manifest[[split_key_column, "split"]].copy()
    manifest[split_key_column] = manifest[split_key_column].astype(str)

    merged = working_slides.merge(
        manifest,
        how="left",
        left_on="_split_key",
        right_on=split_key_column,
    )
    if merged["split"].isna().any():
        missing_key = merged.loc[merged["split"].isna(), "_split_key"].iloc[0]
        raise ValueError(
            f"Split manifest does not contain slide '{missing_key}' from the current dataset"
        )

    return {
        split_name: merged.loc[merged["split"] == split_name].drop(
            columns=["_split_key", split_key_column, "split"],
            errors="ignore",
        )
        for split_name in ("train", "val", "test")
    }


def _save_split_manifest(
    manifest: pd.DataFrame,
    manifest_path: str | Path,
    split_key_column: str,
) -> Path:
    """Persist split assignments to a local CSV or parquet file."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() == ".csv":
        manifest.to_csv(path, index=False)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        manifest.to_parquet(path, index=False)
    else:
        raise ValueError(
            f"Unsupported split manifest format '{path.suffix}'. Use .csv or .parquet."
        )

    print(f"Saved split manifest keyed by '{split_key_column}' to {path}")
    return path


def _configure_mlflow_tracking(tracking_uri: str | None = None) -> None:
    """Configure MLflow to use the same tracking backend as the preprocessing jobs."""
    import mlflow

    resolved_tracking_uri = tracking_uri or TRACKING_URI
    os.environ["MLFLOW_TRACKING_URI"] = resolved_tracking_uri
    mlflow.set_tracking_uri(resolved_tracking_uri)
    print(f"Using MLflow tracking URI: {resolved_tracking_uri}")


def _set_mlflow_experiment(experiment_name: str) -> str:
    """Ensure subsequent fluent MLflow logging targets the requested experiment."""
    import mlflow

    experiment = mlflow.set_experiment(experiment_name)
    print(f"Using MLflow experiment: {experiment.name} (id={experiment.experiment_id})")
    return experiment.experiment_id


def cmd_join(tracking_uri: str | None = None) -> None:
    """Download per-chunk artifacts from MLflow, merge, and log."""
    import mlflow
    import pandas as pd
    from mlflow.artifacts import download_artifacts
    from rationai.tiling.writers import save_mlflow_dataset

    _configure_mlflow_tracking(tracking_uri)
    _set_mlflow_experiment(MLFLOW_EXPERIMENT)
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        raise ValueError(f"MLflow experiment '{MLFLOW_EXPERIMENT}' not found")

    all_slides: list[pd.DataFrame] = []
    all_tiles: list[pd.DataFrame] = []

    for i in range(NUM_JOBS):
        uri = _find_artifact_uri(client, experiment.experiment_id, f"{DATA_NAME}_chunk{i}")
        local_dir = Path(download_artifacts(uri))

        slides = pd.read_parquet(local_dir / "slides.parquet")
        tiles = pd.read_parquet(local_dir / "tiles.parquet")
        print(f"    {len(slides)} slides, {len(tiles)} tiles")

        all_slides.append(slides)
        all_tiles.append(tiles)

    merged_slides = pd.concat(all_slides, ignore_index=True)
    merged_tiles = pd.concat(all_tiles, ignore_index=True)
    print(f"\nMerged: {len(merged_slides)} slides, {len(merged_tiles)} tiles")

    save_mlflow_dataset(
        slides=merged_slides,
        tiles=merged_tiles,
        dataset_name=DATA_NAME,
    )
    print(f"Logged merged dataset to MLflow as '{DATA_NAME}'")


def cmd_partition(
    dataset_uri: str | None = None,
    output_data_name: str | None = None,
    tracking_uri: str | None = None,
    split_manifest_path: str | None = None,
    split_key_column: str = SPLIT_KEY_COLUMN,
    data_mapping_path: str = DATA_MAPPING,
) -> None:
    """Load a dataset, split it into train/val/test, and log each subset.

    .. deprecated::
        This computes its OWN train/val/test split, which is no longer the split
        authority. The ``split`` column in ``data_mapping.csv`` (written by the
        data-exploration notebook) is the single source of truth; materialise
        per-split artifacts from it with ``scripts/preprocessing/split_dataset.py``
        instead. Kept only for backward reference; wired into nothing.
    """
    import warnings

    warnings.warn(
        "cmd_partition is deprecated: it recomputes a split. Use "
        "scripts/preprocessing/split_dataset.py, which materialises per-split "
        "artifacts from the data_mapping.csv `split` column (the sole authority).",
        DeprecationWarning,
        stacklevel=2,
    )

    import mlflow
    from rationai.tiling.writers import save_mlflow_dataset

    _configure_mlflow_tracking(tracking_uri)
    _set_mlflow_experiment(MLFLOW_EXPERIMENT)
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        raise ValueError(f"MLflow experiment '{MLFLOW_EXPERIMENT}' not found")

    if dataset_uri is not None:
        source_data_name = output_data_name or _dataset_name_from_uri(dataset_uri)
        slides, tiles = _load_dataset_frames_from_uri(dataset_uri)
        print(
            f"Loaded dataset from URI '{dataset_uri}': {len(slides)} slides, {len(tiles)} tiles"
        )
    else:
        source_data_name = output_data_name or DATA_NAME
        slides, tiles = _load_dataset_frames(client, experiment.experiment_id, DATA_NAME)
        print(f"Loaded merged dataset '{DATA_NAME}': {len(slides)} slides, {len(tiles)} tiles")

    data_mapping = _load_data_mapping(data_mapping_path)
    print(f"Loaded authoritative data mapping '{data_mapping_path}': {len(data_mapping)} rows")

    manifest_path = Path(split_manifest_path) if split_manifest_path else _default_split_manifest_path(
        data_mapping_path
    )
    print(f"Using local split manifest '{manifest_path}'")

    if manifest_path.exists():
        split_manifest = _load_split_manifest(manifest_path)
        split_manifest, added_keys = _extend_split_manifest(
            split_manifest,
            data_mapping,
            split_key_column,
        )
        print(
            f"Loaded split manifest from '{manifest_path}' and appended {added_keys} new keys"
        )
        _save_split_manifest(split_manifest, manifest_path, split_key_column)
    else:
        split_manifest = _build_split_manifest(data_mapping, split_key_column)
        _save_split_manifest(split_manifest, manifest_path, split_key_column)

    slide_splits = _apply_split_manifest(slides, split_manifest, split_key_column)

    split_frames = {
        split_name: (
            split_slides.reset_index(drop=True),
            _subset_tiles_for_slides(tiles, split_slides).reset_index(drop=True),
        )
        for split_name, split_slides in slide_splits.items()
    }

    for split_name, (split_slides, split_tiles) in split_frames.items():
        dataset_name = f"{source_data_name}_{split_name}"
        print(
            f"  {split_name}: {len(split_slides)} slides, {len(split_tiles)} tiles "
            f"-> {dataset_name}"
        )
        save_mlflow_dataset(
            slides=split_slides,
            tiles=split_tiles,
            dataset_name=dataset_name,
        )

    print(
        "Logged split datasets to MLflow as "
        f"'{source_data_name}_train', '{source_data_name}_val', and '{source_data_name}_test'"
    )


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split tiling work across parallel k8s jobs and partition the result.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Run in order:\n"
            "  1. (cluster)  python run_tiling_cropped.py split\n"
            "  2. (locally)  python run_tiling_cropped.py submit\n"
            "  3. (cluster)  python run_tiling_cropped.py join\n"
            "  4. (cluster)  python run_tiling_cropped.py partition\n"
            "\n"
            "Optional for partition:\n"
            "  --dataset-uri      explicit MLflow artifact URI to partition\n"
            "  --output-data-name base name for logged train/val/test datasets\n"
            "  --split-manifest-path local CSV/parquet split manifest next to data_mapping.csv by default\n"
            "  --split-key-column stable slide identifier used for cross-level partitioning\n"
            "  --data-mapping-path authoritative CSV used to preserve and extend split assignments\n"
            "  --tracking-uri     override MLflow tracking URI\n"
        ),
    )
    parser.add_argument(
        "mode",
        choices=["split", "submit", "join", "partition"],
    )
    parser.add_argument(
        "--dataset-uri",
        help="Direct MLflow artifact URI to a dataset directory containing slides.parquet and tiles.parquet",
    )
    parser.add_argument(
        "--output-data-name",
        help="Base dataset name to use when logging partitioned outputs",
    )
    parser.add_argument(
        "--split-manifest-path",
        help="Local CSV/parquet split manifest path. Defaults to a file next to data_mapping.csv.",
    )
    parser.add_argument(
        "--split-key-column",
        default=SPLIT_KEY_COLUMN,
        help=f"Stable slide identifier column used to build/apply partitions. Default: {SPLIT_KEY_COLUMN}",
    )
    parser.add_argument(
        "--data-mapping-path",
        default=DATA_MAPPING,
        help=f"Authoritative data mapping CSV used for partition manifests. Default: {DATA_MAPPING}",
    )
    parser.add_argument(
        "--tracking-uri",
        help="MLflow tracking URI. Defaults to the repo's cluster default.",
    )
    args = parser.parse_args()

    match args.mode:
        case "split":
            cmd_split()
        case "submit":
            cmd_submit()
        case "join":
            cmd_join(tracking_uri=args.tracking_uri)
        case "partition":
            cmd_partition(
                dataset_uri=args.dataset_uri,
                output_data_name=args.output_data_name,
                tracking_uri=args.tracking_uri,
                split_manifest_path=args.split_manifest_path,
                split_key_column=args.split_key_column,
                data_mapping_path=args.data_mapping_path,
            )


if __name__ == "__main__":
    main()
