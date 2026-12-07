"""Score the E257 staged cohort after the protected-volume proof matches."""

import json
import os
import sys
from pathlib import Path

import pyarrow as pa
import torch
import torchvision

from scripts.ml import e257_volume_custody as custody
from scripts.ml import replay_e241_l2_validation as worker


def score(config, input_root, output_root):
    bundle_sha = config["bundle_sha256"]
    owner = custody.check_scoring_mounts(
        input_root, output_root, config["custody_sha256"], bundle_sha, revision=2
    )
    if (
        torch.__version__ != "2.11.0+cpu"
        or torch.version.cuda is not None
        or torchvision.__version__ != "0.26.0+cpu"
    ):
        raise ValueError("The exact CPU replay runtime is required")
    torch.set_num_threads(4)
    pa.set_cpu_count(4)
    pa.set_io_thread_count(4)
    bundle = input_root / "bundle.json"
    with bundle.open("rb") as handle:
        worker.verify_digest(handle, bundle_sha)
        worker.require(
            json.load(handle)["membership"]["sha256"] == config["membership_sha256"],
            "Mounted membership differs from the E243 proof",
        )
    out = output_root / "run"
    out.mkdir(mode=0o700)
    custody.finalize_new_directory(out, owner)
    log = out / "worker.private.log"
    with custody.private_log(log, owner):
        dry = worker.replay(bundle, bundle_sha, out / "preflight", dry_run=True)
        expected = json.loads((input_root / custody.DRY_RECEIPT).read_bytes())
        worker.require(
            dry == expected, "The scoring dry run differs from the staged proof"
        )
        result = worker.replay(bundle, bundle_sha, out / "scores")
        worker.require(
            result["scored_slide_forwards"] == len(worker.ARMS) * worker.EXPECTED_ROWS,
            "The scoring process did not cover the exact replay",
        )
        custody.private_tree(out, owner, exact=True)
    return result


def main():
    os.umask(0o077)
    try:
        config = json.loads(Path(sys.argv[1]).read_bytes())
        score(config, Path("/approved-input"), Path("/approved-output"))
    except Exception:
        raise SystemExit(
            "E244-r2 scoring failed; see the protected project log"
        ) from None
    print(
        "E244-r2 validation-only replay completed; see the protected receipt",
        flush=True,
    )


if __name__ == "__main__":
    main()
