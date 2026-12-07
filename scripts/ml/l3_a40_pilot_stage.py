"""Stage the pinned L3 inventories once and prove E529 metadata parity."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from itertools import batched
from pathlib import Path, PurePosixPath
from time import monotonic
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

from scripts.ml import e529_l3_readiness as e529
from scripts.ml import e529_l3_readiness_recovery as recovery
from scripts.ml import training_batch_resources as host
from scripts.ml.l3_a40_pilot_inputs import (
    PilotInputError,
    bind_inputs,
    match_receipts,
    read_receipt,
    require,
)


ROOT = Path("/training-scratch")
EVIDENCE = Path(__file__).resolve().parents[2] / "outputs/experiment-overview/evidence"
MAPPING_SHA = "359466bfe5a0393a9d56d4302a6a0415b94024fe87b6837b60e2ceac5e933cdc"
FOOTER_SHA = "1111351ae45120ec96cd627c24ddb8cce4e31e74cfcf9bf3cb479f25803fa88d"
ARTIFACT_ROOT = "http://mlflow-s3.rationai-mlflow/api/2.0/mlflow-artifacts/artifacts/3"
EXPECTED_BYTES = 48_687_409_957
CHUNK = 1024 * 1024
FETCH_WORKERS = 4


def fetch(run, path, expected, target):
    opener = build_opener(ProxyHandler({}), e529.NoRedirect())
    url = f"{ARTIFACT_ROOT}/{run}/artifacts/{quote(path, safe='/')}"
    request = Request(url, headers={"Accept-Encoding": "identity"})
    with opener.open(request, timeout=30) as response:
        length = response.headers.get_all("Content-Length")
        transfer = response.headers.get_all("Transfer-Encoding")
        require(
            response.status == 200
            and response.geturl() == url
            and (
                (length == [str(expected)] and transfer is None)
                or (length is None and transfer == ["chunked"])
            )
            and response.headers.get_all("Content-Encoding") in (None, ["identity"]),
            "staged artifact response disagrees with the verified listing",
        )
        checksum = sha256()
        remaining = expected
        with target.open("xb") as stream:
            while remaining:
                block = response.read(min(CHUNK, remaining))
                require(0 < len(block) <= remaining, "staged artifact body ended early")
                stream.write(block)
                checksum.update(block)
                remaining -= len(block)
            require(not response.read(1), "staged artifact body exceeded its listing")
    return checksum.hexdigest()


def stage(output, mapping, map_receipt, footer_receipt):
    start = monotonic()
    match_receipts(map_receipt, footer_receipt)
    budget = recovery.MappingBudget()
    inventories, _ = recovery.listings("mapping", budget)
    require(budget.requests == 2, "staging acquired an unexpected listing count")
    require(
        sum(n for rows in inventories.values() for _, n in rows) == EXPECTED_BYTES,
        "pinned L3 stage bytes differ",
    )
    list_seconds = monotonic() - start
    embeddings = output / "embeddings"
    embeddings.mkdir(mode=0o700, parents=True)
    files = []
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        for split, rows in inventories.items():
            folder = embeddings / split
            folder.mkdir(mode=0o700)
            run, _ = e529.SPLITS[split]
            for block in batched(rows, FETCH_WORKERS):
                futures = [
                    pool.submit(
                        fetch, run, path, size, folder / PurePosixPath(path).name
                    )
                    for path, size in block
                ]
                files.extend(
                    (path, result.result())
                    for (path, _), result in zip(block, futures, strict=True)
                )
    acquired = monotonic()
    report = bind_inputs(
        embeddings, mapping, map_receipt, footer_receipt, output / "admitted"
    )
    return report | {
        "listing_seconds": list_seconds,
        "download_seconds": acquired - start - list_seconds,
        "projection_footer_seconds": monotonic() - acquired,
        "stage_worker_seconds": monotonic() - start,
        "whole_file_fingerprints_sha256": e529.canonical_sha(files),
        "staged_bytes": EXPECTED_BYTES,
    }


def main():
    os.umask(0o077)
    try:
        result = stage(
            ROOT / "pilot-data",
            Path("/input/original-mapping.csv"),
            read_receipt(
                EVIDENCE / "e529-l3-readiness-mapping-20261207.json",
                MAPPING_SHA,
                "mapping",
            ),
            read_receipt(
                EVIDENCE / "e529-l3-readiness-footer-20261207.json",
                FOOTER_SHA,
                "footer",
            ),
        )
    except PilotInputError as error:
        raise SystemExit(f"L3 pilot stage failed: {error}") from None
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        HTTPException,
        recovery.StageError,
    ):
        raise SystemExit(
            "L3 pilot stage failed while accessing admitted inputs"
        ) from None
    result["checkout_install_seconds"] = int(os.environ["L3_INIT_SETUP_SECONDS"])
    cpu_usec = host.cpu_usage_usec()
    result["init_host_cpu_seconds"] = None if cpu_usec is None else cpu_usec / 1e6
    result["init_cgroup_memory_peak_bytes"] = host.read_int(
        "/sys/fs/cgroup/memory.peak",
        "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
    )
    (ROOT / "pilot-data/stage-receipt.json").write_text(
        json.dumps(result, sort_keys=True) + "\n"
    )
    print("l3_pilot_stage=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
