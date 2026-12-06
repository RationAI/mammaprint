import argparse
import json

import pandas as pd

from scripts.ml.subset_size_study import analyse, make_mappings


def _mapping() -> pd.DataFrame:
    rows = []
    for record in range(20):
        if record < 16:
            split = "train"
        elif record < 18:
            split = "val"
        else:
            split = "test"
        for slide in range(1 + (record % 2)):
            rows.append(
                {
                    "record_num": record,
                    "mammaprint_index": record / 10 - 1,
                    "type": "a luminal" if record % 2 else "b luminal",
                    "split": split,
                    "path": f"/slides/{record}_{slide}.tiff",
                }
            )
    return pd.DataFrame(rows)


def test_make_mappings_are_nested_and_hold_test_out(tmp_path) -> None:
    input_path = tmp_path / "mapping.csv"
    output_dir = tmp_path / "study"
    _mapping().to_csv(input_path, index=False)
    args = argparse.Namespace(
        input=input_path,
        output_dir=output_dir,
        sizes="4,8,12",
        repeats=2,
        seed=10,
        quantile_bins=2,
    )

    make_mappings(args)

    manifest = pd.read_csv(output_dir / "manifest.csv")
    assert len(manifest) == 6
    assert (manifest["validation_records"] == 2).all()
    assert (manifest["test_records"] == 0).all()
    for _, repeat_rows in manifest.groupby("repeat"):
        previous_train_ids: set[int] = set()
        for row in repeat_rows.sort_values("subset_size").itertuples():
            mapping = pd.read_csv(row.mapping)
            assert set(mapping["split"]) == {"train", "val"}
            train_ids = set(mapping.loc[mapping["split"] == "train", "record_num"])
            assert previous_train_ids <= train_ids
            assert len(train_ids) == row.subset_size
            previous_train_ids = train_ids


def test_analyse_recommends_smallest_stable_size(tmp_path) -> None:
    rows = []
    for repeat in range(1, 6):
        for size in (4, 8, 12):
            for config, score in (("a", 0.9), ("b", 0.7), ("c", 0.5)):
                rows.append(
                    {
                        "repeat": repeat,
                        "subset_size": size,
                        "config": config,
                        "score": score + repeat / 10_000,
                    }
                )
    results_path = tmp_path / "results.csv"
    output_path = tmp_path / "summary.csv"
    pd.DataFrame(rows).to_csv(results_path, index=False)
    args = argparse.Namespace(
        results=results_path,
        output=output_path,
        direction="maximize",
        tolerance=0.02,
        reference_size=None,
        confidence=0.95,
        min_rank_correlation=0.8,
        min_success_probability=0.8,
        bootstrap_samples=100,
        seed=1,
    )

    analyse(args)

    summary = pd.read_csv(output_path)
    assert summary["passes"].all()
    decision = json.loads(output_path.with_suffix(".decision.json").read_text())
    assert decision["recommended_subset_size"] == 4
    assert decision["reference_size"] == 12
