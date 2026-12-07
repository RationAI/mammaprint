# Optional compact inputs for the H-optimus-1 tile-budget comparison

The existing three-arm comparison, mean reductions, cap and seed, family folds, ridge recipe and paired bootstrap stay fixed. The compact route reuses the published H-optimus-1 L1 means and verifies the original L2 CM5 coordinate set before joining it to H-optimus-1 L2 tissue vectors. The default scorer command in the readiness review still uses the original full-bag inputs. [Readiness review](h1-l1-l2-tile-budget-readiness-20261207.md) · [Scorer](../../../scripts/ml/run_h1_l2_tile_budget.py)

The published L1 tile-cap experiment already opened every bag under the same inventory SHA-256 `b3ae5a0c018a553d476ee37264ff95e05374c5d700ee24f3ded88eb5adf16e7f`. Its baseline reader enforced the per-slide ceiling and verified 4,156,719 tiles. The upstream progress receipt recorded 750 of 2,042 slide Parquets and zero completion receipts at 18:31 UTC on 7 December. [L1 tile-cap result](h1-l1-cm5-tile-cap-result-20261207.json) · [H1 L2 progress at 18:31 UTC](h1-l2-uncapped-progress-20261207-1831.json)

## Exact inputs and admissible fields

| Source | Verification and scope |
| --- | --- |
| Original E90 protected roster and mapping | Use the roster and mapping checksums from the readiness review. For coordinate projection, parse only `path`, `split` and `record_num` from the mapping. Join the exact original training paths to production tiler IDs in canonical training order. |
| E90 CM5 split pool and manifest | `mammaprint/magnification-mask-screen/20261205-e90-l1-optimus-cm5-split-pool/{pooled.npz,manifest.json}`. SHA-256 `d7590898e865635d6031d0f670cb04cc354d9373b8e46edc51bff7159b80cfb2` and `69eb995e91a028ed125b11e2e3b73c094da67d1fa73b0b41b2ca0d2ebeffbc0d`. Bind the exact H1 training bag URI and inventory, 1,428 rows and 4,156,719 tiles. Only the original training spans of the H1 mean array, record, fold and count members are decoded. The E90 development ID/split metadata fixes those spans. |
| E492 training receipt and E508/E503 witness | E492 training receipt SHA-256 `4b6dfbe171eadf86f1527ab4cedbe8d0f283f197a5c6853805264dfb33714eae` fixes the original training order and H1 matrix dtype, shape and hash. E508 `fit-lock.json` SHA-256 `2a37e9abba75c59a791addc60dd5d9689ade364ea21bd800f8eb6ff5182aecd3` pins the E503 training attestation `e503-training.npz`, SHA-256 `c5fdca2ae2c78365fb96fcc4032069cfc6994dd3c1fb8ca860eecfec8799c73b`. Check exact roster, family, fold and training target equality, then reproduce all 1,428 E503 scores to `1e-10` absolute tolerance, with identical signs and 662 answered rows. Also check the published E90 grouped OOF AUROC and MAE to `1e-10` and exact wrong signs before decoding H1 L2 vectors. |
| Original E180 membership witness | E278 verified the original two protected files in `mammaprint/magnification-mask-screen/20261206-e180-input/membership/`. The `manifest.json` SHA-256 is `7cc8a26d2711bb336caa1b1fe8eb5855dfb725d8b201d5b2391cf44acba43f2b`. The exact manifest fixes `membership.npz` by raw SHA-256 and length, the train-only scope, canonical training order and original geometry total. Decode only `original_counts` and `coordinate_sha256` from the NPZ. |
| Original production tiler | The two existing local E515 cache files are from original all-split producer `698ec2dcda3a4b7aa57b250dbbbfaec0`. Verify `slides.parquet` SHA-256 `cf047512a9775b69d67c61b8b5256e5297fa855dfdb3adc9ac27f8a6534af46d` and `tiles.parquet` SHA-256 `7bd55001d46782e8a9e63c5a1eb430257bce7c1f60a29a1ce1f7aa74d5de1c02`. E473 reconciled the exact original training tile counts and sorted coordinate hashes for 1,428 bags and 11,436,024 coordinates. |
| H-optimus-1 L2 tissue | Apply the same four-receipt gate and independent receipt and roster checks in the readiness review. Use the finished Jobs, uploaded receipt copies, exact shared Parquet inventory and exact frozen 2,042-stem tiled source roster. The scorer opens H1 L2 vectors only for training filenames. |

The original physical production tiler files contain coordinates for multiple splits. The compiler hashes each exact local file in place, reads the necessary Parquet pages, and materializes coordinates in Python only for the selected training keys. It projects `id`, `path`, `level`, strides and tile extents from the tiler slide table and `slide_id`, `x` and `y` from the tile table. An ID shared with any other tiler path fails the join. The compiler checks the original 112-pixel lattice, unique coordinates, exact count and E180 digest for every training slide in canonical order. Arrow can decompress pages that also contain other splits while applying the filter. No whole-file copy is needed.

The compiler writes a disposable owner-only NPZ with `offsets` and sorted native `uint64` coordinate keys. It stores no slide identifiers, features, labels or model scores. The scorer rechecks every bag against the original E180 witness. Its JSON output contains aggregate metrics and input hashes. [E278 witness verification](../../../scripts/ml/preflight_e278_tissue_membership_oof.py) · [E473 original coordinate parity](../../../scripts/ml/audit_e473_original_piqe_covariates.py) · [E515 exact source receipts](e515-six-control-readiness-20261207.json) · [Coordinate compiler and scorer binder](../../../scripts/ml/h1_l2_tile_budget_inputs.py)

## Proposed commands and readiness

Confirm current authorized custody of the exact E180 files and the permitted local projection scope before opening either raw tiler table. Use existing read-only source paths and a private destination. No network connection is needed for the compiler.

```bash
uv run --frozen python -m scripts.ml.h1_l2_tile_budget_inputs \
  --roster "${MP_ORIGINAL_ROSTER:?}" --mapping "${MP_ORIGINAL_MAPPING:?}" \
  --e180-membership "${MP_E180_MEMBERSHIP:?}" \
  --tiler-slides "${MP_ORIGINAL_TILER_SLIDES:?}" \
  --tiler-tiles "${MP_ORIGINAL_TILER_TILES:?}" \
  --output "${MP_SCRATCH:?}/l2-original-cm5-coordinates.npz"
```

The optional scorer uses the same base command plus `--compact-inputs "${MP_H1_TILE_BUDGET_INPUTS:?}"`. The document has exactly seven absolute local paths keyed by `e90_pool`, `e90_manifest`, `e492_training_receipt`, `e508_lock`, `e503_training`, `e180_membership` and `l2_cm5_coordinates`. The route fails closed on any mismatch. The only score inputs are the pinned witnesses, original roster and mapping, private coordinate packet and verified shared H1 L2 archive. For a Kubas CPU submission under the standing authorization, verify that the exact manifest, namespace and read-only mounts are within its scope.

The packet is approximately 91.5 MB. This route can replace up to 144.54 GB of compressed MLflow bag reads. It still reads the same uncapped H1 L2 tissue vectors for each training slide. Allow roughly 1 GiB RAM for projection and four CPU threads with scorer memory sized from the largest completed H1 L2 bag. The estimate excludes existing source storage.

Synthetic tests verify bitwise equality of the L1 mean and both L2 reductions, training-only coordinate filtering, canonical order, rejection of tiler aliases, duplicate and off-grid rows, the original membership geometry member allowlist, and the four-receipt gate before feature access. No real coordinate packet has been compiled. E278 establishes historical custody. Current authorized access to its two exact files and all four H1 L2 completion receipts remain required. [Tests](../../../tests/test_h1_l2_tile_budget_inputs.py)
