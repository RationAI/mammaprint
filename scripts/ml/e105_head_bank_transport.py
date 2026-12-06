"""Rebuild the exact E105 head bank using already mounted slide means."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
from pathlib import Path

import numpy as np


POOL_ARRAYS = ("slide_ids", "splits", "counts", "mean_reference")
COPIED_ARRAYS = ("folds", "head_names", "allowed")
PROJECTORS = ("assay", "pupil")
BANK_KEYS = frozenset(
    (*POOL_ARRAYS, *COPIED_ARRAYS, "assay_w", "assay_b", "pupil_w", "pupil_b")
)


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _pool_rows(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as pool:
        policy = int(np.flatnonzero(pool["policy_ids"] == "cm5").item())
        return {
            "slide_ids": pool["slide_ids"],
            "splits": pool["splits"],
            "counts": pool["counts"][policy],
            "mean_reference": pool["features"][policy],
        }


def _exact_table(weights: np.ndarray, intercepts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if weights.dtype != np.float64 or intercepts.dtype != np.float64:
        raise ValueError("Transport requires original float64 coefficients")
    if weights.ndim != 2 or intercepts.shape != (len(weights),):
        raise ValueError("Projection weights and intercepts do not align")
    joined = np.column_stack((weights, intercepts))
    positions: dict[bytes, int] = {}
    unique = []
    inverse = []
    for row in joined:
        key = row.tobytes()
        if key not in positions:
            positions[key] = len(unique)
            unique.append(row)
        inverse.append(positions[key])
    return np.asarray(unique), np.asarray(inverse, dtype=np.int16)


def pack(heads_path: Path, pool_path: Path, pool_sha256: str) -> bytes:
    """Send only coefficients, numeric fold structure and source-row offsets."""
    if file_sha256(pool_path) != pool_sha256:
        raise ValueError("Local development pool differs from its lock")
    pool = _pool_rows(pool_path)
    ids = {value: index for index, value in enumerate(pool["slide_ids"])}
    with np.load(heads_path, allow_pickle=False) as bank:
        if set(bank.files) != BANK_KEYS:
            raise ValueError("Unexpected E105 head-bank schema")
        if len(ids) != len(pool["slide_ids"]):
            raise ValueError("Development pool contains duplicate slide keys")
        rows = np.array([ids[key] for key in bank["slide_ids"]], dtype=np.int32)
        if len(rows) != len(ids) or len(np.unique(rows)) != len(rows):
            raise ValueError("Head bank differs from the development pool roster")
        dtypes = []
        for key in POOL_ARRAYS:
            expected = bank[key]
            dtypes.append(expected.dtype.str)
            recovered = pool[key][rows].astype(expected.dtype, copy=False)
            if not np.array_equal(recovered, expected):
                raise ValueError(f"Head bank does not reproduce the mounted {key} array")
        packed = {
            "rows": rows,
            "pool_dtypes": np.asarray(dtypes),
            "member_order": np.asarray(bank.files),
            **{name: bank[name] for name in COPIED_ARRAYS},
        }
        for predictor in PROJECTORS:
            table, inverse = _exact_table(bank[f"{predictor}_w"], bank[f"{predictor}_b"])
            packed[f"{predictor}_table"] = table
            packed[f"{predictor}_indices"] = inverse
    output = io.BytesIO()
    np.savez_compressed(output, **packed)
    return output.getvalue()


def rebuild(transport: bytes, pool_path: Path, pool_sha256: str) -> bytes:
    if file_sha256(pool_path) != pool_sha256:
        raise ValueError("Mounted development pool differs from its lock")
    pool = _pool_rows(pool_path)
    with np.load(io.BytesIO(transport), allow_pickle=False) as pack_file:
        member_order = pack_file["member_order"].tolist()
        if set(member_order) != BANK_KEYS or len(member_order) != len(BANK_KEYS):
            raise ValueError("Unexpected reconstructed E105 head-bank shape")
        rows = pack_file["rows"]
        if not np.array_equal(np.sort(rows), np.arange(len(pool["slide_ids"]))):
            raise ValueError("Transport contains a noncanonical row permutation")
        arrays = {
            name: pool[name][rows].astype(dtype, copy=False)
            for name, dtype in zip(POOL_ARRAYS, pack_file["pool_dtypes"], strict=True)
        }
        arrays.update({name: pack_file[name] for name in COPIED_ARRAYS})
        for predictor in PROJECTORS:
            weights = pack_file[f"{predictor}_table"][pack_file[f"{predictor}_indices"]]
            arrays[f"{predictor}_w"] = np.ascontiguousarray(weights[:, :-1])
            arrays[f"{predictor}_b"] = weights[:, -1].copy()
    reconstructed = io.BytesIO()
    np.savez(reconstructed, **{key: arrays[key] for key in member_order})
    return reconstructed.getvalue()


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("transport", "pool", "head-bank"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("transport-sha256", "pool-sha256", "head-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("worker", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sealed = args.transport.read_bytes()
    if hashlib.sha256(sealed).hexdigest() != args.transport_sha256:
        raise ValueError("Compiled coefficient packet differs from its lock")
    bank = rebuild(sealed, args.pool, args.pool_sha256)
    if hashlib.sha256(bank).hexdigest() != args.head_sha256:
        raise ValueError("Reconstructed head bank is not the locally verified bank")
    args.head_bank.parent.mkdir(parents=True, exist_ok=True)
    with args.head_bank.open("xb") as handle:
        handle.write(bank)
    if args.worker:
        if args.worker[0] != "--" or args.worker[1:3] != ["-m", "scripts.ml.pool_e105_l2_conditional_evidence"]:
            raise ValueError("Unexpected E105 worker entry point")
        os.execv(sys.executable, [sys.executable, *args.worker[1:]])


if __name__ == "__main__":
    main()
