"""Compose a Hydra config with overrides and print how it resolves.

A debugging aid: shows what an experiment (or any override combination) expands to,
without running training.

Examples:
--------
Show a full experiment resolved::

    uv run python scripts/resolve_config.py +experiment=ml/train_multiscale

Select an artifact card on the fly::

    uv run python scripts/resolve_config.py +experiment=ml/train_mil_embeddings \
        data/embedded=demo_l3_embed

Inspect a single subtree (dotted path into the resolved config)::

    uv run python scripts/resolve_config.py +experiment=ml/train_multiscale --select dataset.levels

See the raw, unresolved tree (interpolations left as ``${...}``)::

    uv run python scripts/resolve_config.py +experiment=ml/train_regression --no-resolve
"""

import argparse
import random
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose a Hydra config with overrides and print how it resolves.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra overrides, e.g. '+experiment=ml/train_multiscale' "
        "'data/embedded=demo_l3_embed' 'trainer.max_epochs=5'.",
    )
    parser.add_argument(
        "--config-name",
        default="ml",
        help="Root config name (default: ml).",
    )
    parser.add_argument(
        "--config-dir",
        default=str(DEFAULT_CONFIG_DIR),
        help=f"Config directory (default: {DEFAULT_CONFIG_DIR}).",
    )
    parser.add_argument(
        "--select",
        metavar="DOTTED.PATH",
        help="Print only this subtree of the resolved config (e.g. dataset.levels).",
    )
    parser.add_argument(
        "--no-resolve",
        action="store_true",
        help="Leave interpolations as ${...} instead of resolving them.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    # Mirror ml.train's ${random_seed:} resolver so configs using it still compose.
    OmegaConf.register_new_resolver(
        "random_seed", lambda: random.randint(0, 2**31), use_cache=True, replace=True
    )

    try:
        with initialize_config_dir(config_dir=args.config_dir, version_base=None):
            cfg = compose(config_name=args.config_name, overrides=args.overrides)
    except Exception as error:
        print(f"error composing config: {error}", file=sys.stderr)
        return 1

    if args.select:
        cfg = OmegaConf.select(cfg, args.select, throw_on_missing=False)
        if cfg is None:
            print(f"error: no such config path: {args.select!r}", file=sys.stderr)
            return 1

    # resolve=True forces every ${...} to evaluate; a missing '???' or a bad
    # interpolation is reported cleanly rather than crashing with a traceback.
    try:
        print(OmegaConf.to_yaml(cfg, resolve=not args.no_resolve), end="")
    except Exception as error:
        print(f"error resolving config: {error}", file=sys.stderr)
        print("(try --no-resolve to see the unresolved tree)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
