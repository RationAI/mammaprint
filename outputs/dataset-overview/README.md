# MammaPrint dataset catalog

Open [index.html](index.html) in a browser. It works offline from a local checkout.

The YAML dataset cards under `configs/data/{tiled,embedded,derived,features}` are the only source of truth for datasets. This catalog is **generated** from them. Do not edit `datasets.jsonl` or `index.html` by hand.

```bash
uv run python scripts/ml/dataset_catalog.py build --all-refs
uv run python scripts/ml/dataset_catalog.py check --all-refs
uv run python scripts/ml/dataset_catalog.py consolidate --all-refs --dry-run
```

`--all-refs` collects cards from this checkout, every local and remote branch, and uncommitted cards in the repository's other worktrees. Use `--ref <branch>` to add a single branch instead. `check` prints every issue and note without writing files. `consolidate` copies the canonical version of each current-format card that is missing from this checkout into `configs/data`. It never overwrites a file, and it skips legacy-format cards and cards that exist only uncommitted in another worktree.

## Versions and the canonical card

The same card path can have different contents on different branches. The catalog keeps every version, records which sources hold it, and picks one canonical version, in this order:

1. this checkout;
2. `origin/feat/tiling-values`;
3. the branch whose last change to the card is newest;
4. an uncommitted copy in another worktree.

A version that points at different MLflow runs is flagged as an issue. Versions that differ only in comments or `<run_id>` placeholders are listed as notes. Each catalog entry stores the canonical card text in `content`, so a card on a stale branch is still preserved.

**Legacy cards** (`@package _global_` with a `dataset:` block, from February–April 2026, plus scratch cards in the main checkout) are catalogued with their text. They are not copied into `configs/data`, because current training configs cannot load them as level cards.

## What each card shows

- **Physical facts.** Level, µm/px, stride and the tile cap, taken from the card and `configs/data/levels`. The encoder is inferred from the card path: `h_optimus_0` and `h_optimus_1` families are H-optimus; other embedded cards are Virchow2.
- **Splits.** Each URI is shown as `mlflow`, `placeholder` (`<run_id>`, never published), `cluster_path` (outside MLflow) or `missing`.
- **Location.** Whether the card is tracked, untracked or absent in this checkout, which refs contain it, and whether its content differs between them.
- **Register links**, at three strengths:
  - *Strong:* a record contains the card path, the card name or one of its MLflow run IDs.
  - *Label match (weak):* a record names the card's mask label (for example CM5, CM9, EAN5, epithelial OR, tissue-only) and its level, and its variant (for example stain or rotation) where the card has one. These matches suggest use but do not prove it.
  - *October sweep:* the seeds 0–2 sweep in `outputs/sweep-dashboard/2026-10-17/sweep-runs.csv` trained every Virchow2 mask × L2–L5 combination. This matches by mask and level, not by the exact card version.
- **Production records without a card.** Register records whose title says they generate, publish or re-embed a dataset but that match no card.

## Rule for new datasets

1. Write a card under `configs/data/...` that holds the split URIs. Describe the selection, encoder revision and caps in the header comments, then commit it.
2. Add a production record to the [experiment register](../experiment-overview/README.md) and link the card path (`../../configs/data/...yaml`) in its `links`. Experiments that use the dataset should also name the card path or the split run IDs. Strong links in this catalog depend on that.
3. Record external or reference data with `kind: reference` in the register.
4. Rebuild this catalog.
