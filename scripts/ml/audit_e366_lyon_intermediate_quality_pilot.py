"""Prepare the fixed 512 µm Lyon quality pilot without changing E362 defaults."""

import os
from pathlib import Path

from scripts.ml import audit_e362_lyon_native_quality_pilot as core


LOCK_SHA = "8b9507e3f00a19ff969c651c1f5e46652f83945841be755d734733334a5873b9"
BASE_LOCK = Path(
    "outputs/mask-error-driven-loop-20261205/e362-lyon-native-quality-pilot-lock.json"
)


def main():
    os.umask(0o077)
    args = core.parse_args(__doc__)
    lock = core.verified_json(args.lock, LOCK_SHA, private=False)
    core.verified_file(
        Path(core.__file__), lock["e362_shared_worker_sha256"], private=False
    )
    base = core.verified_json(BASE_LOCK, lock["e362_protocol_sha256"], private=False)
    geometry = lock["geometry"]
    core.require(
        lock["experiment"] == "E366"
        and base["experiment"] == "E362"
        and geometry["nominal_side_um"] == 512.0
        and geometry["hypothesis"] == base["geometry"]["hypothesis"]
        and geometry["nominal_mpp"] == base["geometry"]["nominal_mpp"],
        "Expected the exact intermediate crop rule and unchanged nominal base scale",
    )
    policy = base | {"experiment": lock["experiment"], "geometry": geometry}
    core.prepare_packets(args, policy, LOCK_SHA)


if __name__ == "__main__":
    main()
