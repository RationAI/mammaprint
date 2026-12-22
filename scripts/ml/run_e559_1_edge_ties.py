"""E559-1: the E559 edge ridge with exact ties in the top-1% edge shares.

E559 ranked tiles with ``argsort`` to find each slide's top 1% index-lowering
tiles. Clipping gives the lowest 5% of tiles one shared score, so in the clipped
arm the sort, not the model, chose which of them were counted. Here a tie at the
cut contributes its mean edge share, which is the expected share when ties are
broken at random. Without ties this equals the E559 number.

The E559 worker runs unchanged apart from ``loo_summary``, which gains two keys.
Everything else must replay the archived E559 summary.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.ml import run_e555_edge_reliance as e555
from scripts.ml import run_e559_edge_ridge as e559


REPLAY_TOLERANCE = 1e-5
# These E559 values depend on how the sort orders ties, which can change with the CPU.
TIE_DEPENDENT = ("bounded_top1pct_lowering_at_edge", "bounded_top1pct_raising_at_edge")
e555_loo_summary = e555.loo_summary


def expected_edge_share(values: np.ndarray, edge: np.ndarray, k: int) -> float:
    """Expected edge share of the ``k`` lowest values with ties broken at random."""
    cut = np.partition(values, k - 1)[k - 1]
    below, tied = values < cut, values == cut
    return float((edge[below].sum() + (k - below.sum()) * edge[tied].mean()) / k)


def loo_summary(loo: np.ndarray, edge: np.ndarray) -> dict[str, float]:
    k = max(1, round(0.01 * len(loo)))
    return e555_loo_summary(loo, edge) | {
        "top1pct_lowering_at_edge_expected": expected_edge_share(loo, edge, k),
        "top1pct_raising_at_edge_expected": expected_edge_share(-loo, edge, k),
    }


def leaves(value, path: str = "") -> dict:
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return {path: value}
    return {
        name: leaf
        for key, child in items
        for name, leaf in leaves(child, f"{path}/{key}").items()
    }


def e559_replay(summary: dict, reference: dict) -> dict:
    """Largest difference from the E559 summary outside the tie-dependent shares."""
    observed, deltas = leaves(summary), {}
    for name, value in leaves(reference).items():
        if name == "/experiment" or name.endswith(TIE_DEPENDENT):
            continue
        if isinstance(value, str):
            deltas[name] = 0.0 if observed[name] == value else float("inf")
        else:
            deltas[name] = abs(observed[name] - value)
    worst = max(deltas, key=deltas.get)
    return {
        "compared": len(deltas),
        "max_abs_delta": float(deltas[worst]),
        "max_abs_delta_at": worst,
    }


def run(config: dict, scratch: Path, workers: int) -> dict:
    reference = json.loads(Path(config["e559_summary"]).read_text(encoding="utf-8"))
    with patch.object(e555, "loo_summary", loo_summary):
        summary = e559.run(config, scratch, workers)
    replay = e559_replay(summary, reference)
    text = json.dumps(replay, indent=2)
    output = Path(config["output_root"])
    (output / "e559_replay.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    if not replay["max_abs_delta"] <= REPLAY_TOLERANCE:
        raise ValueError("The rerun does not replay E559")
    return summary


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(json.loads(args.config.read_text(encoding="utf-8")), args.scratch, args.workers)


if __name__ == "__main__":
    main()
