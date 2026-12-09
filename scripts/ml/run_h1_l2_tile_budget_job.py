"""Run the pinned H1 tile-budget comparison in a read-only CPU allocation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from preprocessing.slide_statistics import file_digest
from scripts.ml import run_e536_coordinate_parity as transport
from scripts.ml.run_h1_l2_tile_budget import run


ROOT = Path("/h1-l2-tissue")
SCRATCH = Path("/scratch")
RECEIPTS = (
    "73622a90213aa80dcff02843aca28b3c612616c7e9a70e98e15ff187353b1495",
    "6b8f27ca05f27cadca945eafd8108ae4a2050b82bbef3dfa08afb0918d2677d5",
    "d5a73bb78cc9ce750401c82cf7ca48274f5209e60da50cafc263c9aa70167b3d",
    "06233f6edda921f99fe61a5630219e7ed7c1d0c8e827548cb67522d5aed043de",
)
ENCODER_SHA = "dd5fdd265b2cfe616ba427843a1cdbd05aa6735c08eb62c56935296ad125b066"


def main():
    if file_digest(ROOT / "metadata/encoder.json") != ENCODER_SHA:
        raise ValueError("The verified H1 encoder metadata changed")
    for shard, expected in enumerate(RECEIPTS):
        if file_digest(ROOT / "shards" / f"shard-{shard}-of-4.json") != expected:
            raise ValueError("A verified H1 shard receipt changed")

    paths = json.loads(Path("screen-config.json").read_text())
    with TemporaryDirectory(prefix="h1-tile-budget-", dir=SCRATCH) as tmp:
        stage = Path(tmp)
        network = {
            "requests": 0,
            "body_bytes_read": 0,
            "verified_body_bytes": 0,
            "accepted_framing": {"content_length": 0, "chunked": 0},
            "chunked_overrun_bytes": 0,
        }
        deadline = monotonic() + transport.TRANSFER_SECONDS
        for role, name in (
            ("tiler_slides", "slides.parquet"),
            ("tiler_tiles", "tiles.parquet"),
        ):
            destination = stage / name
            transport.fetch_object(name, destination, deadline, network)
            paths[role] = str(destination)
        compact = stage / "compact.json"
        compact.write_text(json.dumps(paths))
        result = run(
            SimpleNamespace(
                roster=Path("/fit-input/roster.csv"),
                mapping=Path("/fit-input/data_mapping.csv"),
                l2_tissue=ROOT,
                scratch=stage,
                compact_inputs=compact,
            )
        )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise SystemExit(
            "H1 tile-budget input verification or scoring failed"
        ) from None
