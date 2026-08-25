# Lazy Multiscale Pyramids Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reuse existing level-5, level-4, and level-3 embedding Parquets to lazily build complete aligned `(R, 21, D)` pyramids and train them with a typed hierarchical MIL aggregator.

**Architecture:** A validated `PyramidLayout` owns all scale and coordinate arithmetic. `PyramidScaleDataset` scans coordinate columns once, drops incomplete anchors/slides, and gathers existing embeddings only when a slide is requested. `MultiScaleMIL` composes the existing `TransformerMIL` for each 21-token pyramid and `AttentionMIL` across pyramid vectors; the existing module, head, losses, and data module stay in place with tightened generic/union annotations.

**Tech Stack:** Python 3.12 typing (PEP 695, `NewType`, `NamedTuple`), PyTorch, pandas/Parquet, Hydra/OmegaConf, Lightning, standard-library `unittest`, Ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-08-25-lazy-multiscale-pyramids-design.md`

## Global Constraints

- Do not retile slides, recompute embeddings, or write a new embedding artifact.
- Retain only complete pyramids; there is no padding or missing-token behavior.
- Read tile extent from Hydra configuration and reject disagreement with any selected level card.
- Require positive integer MPP scale ratios and a deterministic coarse-to-fine level order.
- Reuse the existing source helpers, label handling, `DataModule`, `IdentityEncoder`, `TransformerMIL`, `AttentionMIL`, heads, losses, and training entrypoint.
- Keep all existing single-scale configuration and runtime contracts working.
- Avoid unconstrained `Any` and unchecked casts outside unavoidable Hydra/Lightning boundaries.

---

### Task 1: Typed pyramid layout and coordinate alignment

**Files:**
- Modify: `ml/typing.py`
- Create: `ml/data/datasets/pyramid.py`
- Create: `tests/data/test_pyramid_layout.py`

**Interfaces:**
- Produces: `Coordinate = tuple[int, int]`, `PyramidBag = NewType("PyramidBag", Tensor)`, `PyramidSample`, `PyramidLayout`, `PyramidDiagnostics`.
- Produces: `PyramidLayout.from_levels(levels, anchor_level, level_order, tile_extent) -> PyramidLayout`.
- Produces: `PyramidLayout.coordinates(anchor) -> tuple[Coordinate, ...]` and `coordinates_by_level(anchor) -> dict[int, tuple[Coordinate, ...]]`.
- Consumes: existing `LevelSpec` mappings containing `mpp`, `tile_extent`, and `uris`.

- [ ] **Step 1: Write failing coordinate and validation tests**

```python
class PyramidLayoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.levels: dict[int, LevelSpec] = {
            5: {"mpp": 8.0, "tile_extent": 256, "uris": {}},
            4: {"mpp": 4.0, "tile_extent": 256, "uris": {}},
            3: {"mpp": 2.0, "tile_extent": 256, "uris": {}},
        }

    def test_grid_anchor_three_maps_to_one_four_sixteen_tiles(self) -> None:
        layout = PyramidLayout.from_levels(
            self.levels, anchor_level=5, level_order=(5, 4, 3), tile_extent=256
        )
        groups = layout.coordinates_by_level((3 * 256, 3 * 256))
        self.assertEqual(groups[5], ((768, 768),))
        self.assertEqual(groups[4], tuple(
            (x, y) for y in (1536, 1792) for x in (1536, 1792)
        ))
        self.assertEqual(groups[3], tuple(
            (x, y)
            for y in (3072, 3328, 3584, 3840)
            for x in (3072, 3328, 3584, 3840)
        ))
        self.assertEqual(len(layout.coordinates((768, 768))), 21)

    def test_rejects_non_integer_ratio(self) -> None:
        self.levels[4]["mpp"] = 3.0
        with self.assertRaisesRegex(ValueError, "integer scale ratio"):
            PyramidLayout.from_levels(
                self.levels, anchor_level=5, level_order=(5, 4, 3), tile_extent=256
            )

    def test_rejects_level_tile_extent_mismatch(self) -> None:
        self.levels[3]["tile_extent"] = 224
        with self.assertRaisesRegex(ValueError, "tile_extent"):
            PyramidLayout.from_levels(
                self.levels, anchor_level=5, level_order=(5, 4, 3), tile_extent=256
            )
```

- [ ] **Step 2: Run the tests and verify the missing module failure**

Run: `.venv/bin/python -m unittest tests.data.test_pyramid_layout -v`

Expected: FAIL because `ml.data.datasets.pyramid.PyramidLayout` does not exist.

- [ ] **Step 3: Revive and tighten multiscale types**

Add shape-documented types to `ml/typing.py`:

```python
from typing import NewType

type Coordinate = tuple[int, int]
PyramidBag = NewType("PyramidBag", Tensor)
"""Tensor `(R, K, D)`: regions, fixed ordered pyramid tokens, features."""
type PyramidSample = tuple[PyramidBag, Tensor, SlideMetadata]
type Sample = MILSample | PyramidSample
```

Remove the obsolete commented `Region`/`MultiScaleBag` sketch so there is one canonical multiscale representation.

- [ ] **Step 4: Implement immutable validated layout objects**

Implement in `ml/data/datasets/pyramid.py`:

```python
class PyramidDiagnostics(NamedTuple):
    candidates: int
    complete: int
    missing_by_level: Mapping[int, int]


@dataclass(frozen=True, slots=True)
class PyramidLayout:
    anchor_level: int
    level_order: tuple[int, ...]
    ratios: tuple[int, ...]
    tile_extent: int

    @property
    def token_count(self) -> int:
        return sum(ratio * ratio for ratio in self.ratios)

    def coordinates_by_level(
        self, anchor: Coordinate
    ) -> dict[int, tuple[Coordinate, ...]]:
        x, y = anchor
        return {
            level: tuple(
                (ratio * x + column * self.tile_extent,
                 ratio * y + row * self.tile_extent)
                for row in range(ratio)
                for column in range(ratio)
            )
            for level, ratio in zip(self.level_order, self.ratios, strict=True)
        }
```

`from_levels` converts string keys to integers, requires the anchor first, rejects duplicates/missing cards/non-positive extents, compares each card extent with the hyperparameter, derives `anchor_mpp / level_mpp`, and accepts it only when `math.isclose(raw_ratio, round(raw_ratio), rel_tol=1e-6, abs_tol=1e-6)`.

- [ ] **Step 5: Run layout tests, Ruff, and mypy**

Run: `.venv/bin/python -m unittest tests.data.test_pyramid_layout -v`

Expected: PASS.

Run: `.venv/bin/ruff check ml/typing.py ml/data/datasets/pyramid.py tests/data/test_pyramid_layout.py`

Expected: PASS.

Run: `.venv/bin/mypy ml/typing.py ml/data/datasets/pyramid.py`

Expected: PASS with no issues.

- [ ] **Step 6: Commit the typed layout**

```bash
git add ml/typing.py ml/data/datasets/pyramid.py tests/data/test_pyramid_layout.py
git commit -m "feat: add typed pyramid coordinate layout"
```

---

### Task 2: Lazy complete-pyramid dataset

**Files:**
- Modify: `ml/data/datasets/pyramid.py`
- Modify: `ml/data/__init__.py`
- Modify: `ml/data/datamodule.py`
- Create: `tests/data/test_pyramid_dataset.py`

**Interfaces:**
- Consumes: `PyramidLayout`, `Coordinate`, `PyramidBag`, existing `_sources` helpers, and existing `get_label`.
- Produces: `PyramidScaleDataset(Dataset[PyramidSample])`.
- Produces: `PyramidScaleDataset.diagnostics: Mapping[str, PyramidDiagnostics]`.
- Produces: samples `(PyramidBag[R, K, D], label, SlideMetadata)` where `K == layout.token_count`.

- [ ] **Step 1: Write synthetic Parquet dataset tests**

Use `tempfile.TemporaryDirectory`, write three per-level slide Parquets, patch `download_level_sources`, and build embeddings whose scalar values identify their coordinate. Include these assertions:

```python
def test_returns_only_complete_pyramids_in_row_major_order(self) -> None:
    dataset = self.make_dataset(missing=())
    bag, label, metadata = dataset[0]
    self.assertEqual(tuple(bag.shape), (1, 21, 2))
    self.assertEqual(metadata, {"slide_id": "slide_a"})
    self.assertEqual(label.item(), 1.0)
    self.assertEqual(
        bag[:, :, 0].tolist()[0],
        self.expected_coordinate_codes,
    )

def test_drops_anchor_when_one_fine_tile_is_missing(self) -> None:
    dataset = self.make_dataset(missing=((3, 15, 15),))
    self.assertEqual(len(dataset), 0)

def test_rejects_duplicate_coordinates(self) -> None:
    with self.assertRaisesRegex(ValueError, "duplicate coordinate"):
        self.make_dataset(duplicate=(4, 6, 6))
```

Also test two anchors where only one remains complete, a slide missing from one artifact, inconsistent embedding widths, and aggregate diagnostics.

- [ ] **Step 2: Run dataset tests and verify the missing class failure**

Run: `.venv/bin/python -m unittest tests.data.test_pyramid_dataset -v`

Expected: FAIL because `PyramidScaleDataset` is not implemented/exported.

- [ ] **Step 3: Implement coordinate-only initialization scan**

Implement `PyramidScaleDataset.__init__` to:

```python
sources = {
    level: split_uri(dict(cards[level]), "uris", split, level)
    for level in layout.level_order
}
self.embeddings_dirs = download_level_sources(sources)
present = available_slides(self.embeddings_dirs)
slides = load_labeled_slides(data_mapping, self.label_mode)
slides = slides[slides["name"].isin(present)].reset_index(drop=True)
```

For each slide, read `columns=["x", "y"]`, reject duplicate coordinate pairs, treat every anchor-level row as a candidate, and retain it only when every coordinate from `layout.coordinates_by_level(anchor)` is in its level's coordinate set. Count the first missing level for mutually exclusive rejection diagnostics. Keep `self.anchors_by_slide: dict[str, tuple[Coordinate, ...]]`; filter `self.slides` to names with at least one retained anchor.

- [ ] **Step 4: Implement lazy embedding gathering**

At `__getitem__`, read each level's full slide Parquet once, validate `x`, `y`, and `embedding`, build `dict[Coordinate, Tensor]`, verify one common feature width, and gather:

```python
regions = [
    torch.stack([
        embeddings_by_level[level][coordinate]
        for level, coordinates in layout.coordinates_by_level(anchor).items()
        for coordinate in coordinates
    ])
    for anchor in self.anchors_by_slide[slide_name]
]
bag = PyramidBag(torch.stack(regions).float())
```

Return the existing label and `SlideMetadata`. Guard against Parquet mutation between initialization and access by raising a slide/level-specific error if a previously complete coordinate disappears.

- [ ] **Step 5: Export the dataset and widen only the data-module sample union**

Uncomment/replace the existing multilevel export in `ml/data/__init__.py` with `PyramidScaleDataset`. Change `ml/data/datamodule.py` to import the canonical `Sample` union from `ml.typing`; leave generic `mil_collate[S]` unchanged.

- [ ] **Step 6: Run data tests and static checks**

Run: `.venv/bin/python -m unittest discover -s tests/data -v`

Expected: PASS.

Run: `.venv/bin/ruff check ml/data ml/typing.py tests/data`

Expected: PASS.

Run: `.venv/bin/mypy ml/data ml/typing.py`

Expected: PASS with no issues.

- [ ] **Step 7: Commit the lazy dataset**

```bash
git add ml/data ml/typing.py tests/data/test_pyramid_dataset.py
git commit -m "feat: lazily assemble complete embedding pyramids"
```

---

### Task 3: Hierarchical multiscale aggregator by composition

**Files:**
- Create: `ml/models/aggregators/multiscale.py`
- Modify: `ml/models/aggregators/__init__.py`
- Create: `tests/models/test_multiscale_aggregator.py`

**Interfaces:**
- Consumes: `PyramidBag`, existing `TransformerMIL`, and existing `AttentionMIL`.
- Produces: `MultiScaleMIL(Aggregator[PyramidBag])`.
- Produces: `forward(bag: PyramidBag) -> tuple[Tensor, Tensor]`, with slide vector `(D,)` and normalized per-pyramid attention `(R,)`.

- [ ] **Step 1: Write failing shape, reuse, and validation tests**

```python
class MultiScaleMILTest(unittest.TestCase):
    def test_pools_twenty_one_token_pyramids(self) -> None:
        model = MultiScaleMIL(
            feature_dim=16,
            level_ratios=(1, 2, 4),
            num_heads=4,
            num_layers=1,
            attention_dim=8,
            dropout=0.0,
        )
        pooled, attention = model(PyramidBag(torch.randn(3, 21, 16)))
        self.assertEqual(tuple(pooled.shape), (16,))
        self.assertEqual(tuple(attention.shape), (3,))
        torch.testing.assert_close(attention.sum(), torch.tensor(1.0))
        self.assertTrue(torch.isfinite(pooled).all())

    def test_rejects_wrong_token_count(self) -> None:
        model = MultiScaleMIL(feature_dim=16, level_ratios=(1, 2, 4), num_heads=4)
        with self.assertRaisesRegex(ValueError, "21 pyramid tokens"):
            model(PyramidBag(torch.randn(2, 20, 16)))
```

Also assert wrong rank, wrong feature width, zero pyramids, invalid ratios, and that `model.local_transformer`/`model.slide_attention` are instances of the existing aggregators.

- [ ] **Step 2: Run the test and verify the missing module failure**

Run: `.venv/bin/python -m unittest tests.models.test_multiscale_aggregator -v`

Expected: FAIL because `ml.models.aggregators.multiscale` does not exist.

- [ ] **Step 3: Implement learned scale/position tokens and composed pooling**

Implement `MultiScaleMIL` with:

```python
self.level_ratios = tuple(level_ratios)
self.token_count = sum(ratio * ratio for ratio in self.level_ratios)
self.level_embedding = nn.Embedding(len(self.level_ratios), feature_dim)
self.position_embedding = nn.Embedding(self.token_count, feature_dim)
self.local_transformer = TransformerMIL(
    feature_dim, num_heads, num_layers, mlp_ratio, dropout
)
self.slide_attention = AttentionMIL(feature_dim, attention_dim)
```

Build `token_levels` exactly with `torch.repeat_interleave(torch.arange(len(level_ratios)), torch.tensor(level_ratios).square())` and register it as a buffer. Register `torch.arange(token_count)` as `token_positions`. In `forward`, validate `(R, K, D)`, add both embeddings, run the shared local transformer independently across `R`, stack the returned CLS vectors, then call the existing slide attention module. Do not copy either existing aggregator's implementation.

- [ ] **Step 4: Run aggregator tests and static checks**

Run: `.venv/bin/python -m unittest tests.models.test_multiscale_aggregator -v`

Expected: PASS.

Run: `.venv/bin/ruff check ml/models/aggregators tests/models/test_multiscale_aggregator.py`

Expected: PASS.

Run: `.venv/bin/mypy ml/models/aggregators ml/typing.py`

Expected: PASS with no issues.

- [ ] **Step 5: Commit the hierarchical aggregator**

```bash
git add ml/models/aggregators tests/models/test_multiscale_aggregator.py
git commit -m "feat: add hierarchical multiscale MIL aggregator"
```

---

### Task 4: Tighten encoder/module typing without breaking flat bags

**Files:**
- Modify: `ml/models/encoders/base.py`
- Modify: `ml/models/encoders/identity.py`
- Modify: `ml/models/encoders/vgg16.py`
- Modify: `ml/models/module.py`
- Create: `tests/models/test_typed_module_paths.py`

**Interfaces:**
- Produces: generic `Encoder[InputT, OutputT]` and shape-preserving generic `IdentityEncoder[TensorT]`.
- Produces: generic `MammaprintModule[InputBagT, EncodedBagT]` pairing its encoder output with its aggregator input.
- Consumes: canonical `Sample` union for Lightning batch hooks while preserving the narrower generic forward path.

- [ ] **Step 1: Add runtime regression tests for both paths**

Build one module with `IdentityEncoder + MeanPool + LinearHead` and a flat `(4, 16)` bag, and another with `IdentityEncoder + MultiScaleMIL + LinearHead` and a `(2, 21, 16)` `PyramidBag`. Assert both predictions have shape `(1,)`, flat attention is `None`, and pyramid attention is `(2,)`.

- [ ] **Step 2: Run tests before annotation changes**

Run: `.venv/bin/python -m unittest tests.models.test_typed_module_paths -v`

Expected: the flat test passes and the pyramid import/construction fails until Tasks 3-4 are connected.

- [ ] **Step 3: Make encoder and module contracts generic**

Use bounded PEP 695 parameters. Change the complete abstract encoder declaration to:

```python
class Encoder[InputT: Tensor, OutputT: Tensor](nn.Module, ABC):
    @abstractmethod
    def forward(self, tiles: InputT) -> OutputT:
        """Encode one typed bag into another typed tensor bag."""
        raise NotImplementedError


class IdentityEncoder[TensorT: Tensor](Encoder[TensorT, TensorT]):
    def forward(self, tiles: TensorT) -> TensorT:
        return tiles
```

Change `MammaprintModule` to carry `InputBagT` and `EncodedBagT`. Its constructor
must annotate `encoder` as `Encoder[InputBagT, EncodedBagT]` and `aggregator` as
`Aggregator[EncodedBagT]`; keep the existing head, activation, loss, optimizer,
scheduler, and metrics parameters because they are orthogonal to bag shape. Replace
the forward method with:

```python
def forward(self, bag: InputBagT) -> tuple[Tensor, Tensor | None]:
    encoded = self.encoder(bag)
    pooled, attention = self.aggregator(encoded)
    return self.output_activation(self.head(pooled)), attention
```

Specialize VGG16 as `Encoder[Tensor, Tensor]`. Keep Lightning batch methods on the runtime `Sample` union and isolate the necessary narrowing in a small typed `_unpack_batch` helper rather than using `Aggregator[Any]` throughout the module.

- [ ] **Step 4: Run runtime and static regression checks**

Run: `.venv/bin/python -m unittest discover -s tests/models -v`

Expected: PASS.

Run: `.venv/bin/ruff check ml/models tests/models`

Expected: PASS.

Run: `.venv/bin/mypy ml/models ml/typing.py`

Expected: PASS with no issues; no new untyped definitions.

- [ ] **Step 5: Commit the typed integration**

```bash
git add ml/models ml/typing.py tests/models/test_typed_module_paths.py
git commit -m "refactor: type MIL bag flow end to end"
```

---

### Task 5: Hydra configuration and end-to-end verification

**Files:**
- Create: `configs/data/_pyramid_template.yaml`
- Create: `configs/data/pyramid/tissue_only_l5_l4_l3.yaml`
- Create: `configs/ml/aggregator/multiscale.yaml`
- Create: `configs/experiment/ml/train_mil_embeddings_multiscale.yaml`
- Create: `tests/config/test_multiscale_config.py`
- Modify: `README.md`

**Interfaces:**
- Produces: `+experiment=ml/train_mil_embeddings_multiscale` with existing tissue-only l3/l4/l5 URI cards.
- Produces: Hydra `pyramid.tile_extent` override and dataset/model `level_order`/`level_ratios` values.
- Consumes: current training entrypoint unchanged.

- [ ] **Step 1: Write a failing Hydra composition test**

```python
def test_multiscale_experiment_composes(self) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        cfg = compose(
            config_name="ml",
            overrides=["+experiment=ml/train_mil_embeddings_multiscale"],
        )
    self.assertEqual(cfg.datamodule.train._target_, "ml.data.PyramidScaleDataset")
    self.assertEqual(list(cfg.pyramid.level_order), [5, 4, 3])
    self.assertEqual(cfg.pyramid.tile_extent, 224)
    self.assertEqual(cfg.ml.aggregator._target_, "ml.models.aggregators.MultiScaleMIL")
    self.assertEqual(set(map(int, cfg.dataset.levels.keys())), {3, 4, 5})
```

- [ ] **Step 2: Run the config test and verify missing configuration failure**

Run: `.venv/bin/python -m unittest tests.config.test_multiscale_config -v`

Expected: FAIL because the experiment config does not exist.

- [ ] **Step 3: Add reusable pyramid configuration**

Create `_pyramid_template.yaml` mirroring `_template.yaml` but targeting `ml.data.PyramidScaleDataset` and passing:

```yaml
anchor_level: ${pyramid.anchor_level}
level_order: ${pyramid.level_order}
tile_extent: ${pyramid.tile_extent}
```

Create the combined data card by composing the existing cards into distinct packages:

```yaml
# @package _global_
defaults:
  - /data/embedded/tissue_only/l3@dataset.levels.3
  - /data/embedded/tissue_only/l4@dataset.levels.4
  - /data/embedded/tissue_only/l5@dataset.levels.5
  - _self_
```

Do not duplicate any MLflow URI.

- [ ] **Step 4: Add aggregator and experiment configurations**

The aggregator config passes `feature_dim`, `level_ratios: [1, 2, 4]`, transformer hyperparameters, and `attention_dim`. The experiment selects identity encoding, multiscale aggregation, the existing linear head/BCE/optimizer/scheduler/metrics, the pyramid template, and the combined data card. It defines:

```yaml
pyramid:
  anchor_level: 5
  level_order: [5, 4, 3]
  tile_extent: 224
```

Document the launch command and `pyramid.tile_extent=256` override in `README.md`.

- [ ] **Step 5: Run config and complete verification suite**

Run: `.venv/bin/python -m unittest discover -s tests -v`

Expected: PASS.

Run: `.venv/bin/ruff check .`

Expected: PASS.

Run: `.venv/bin/mypy ml/data ml/models ml/typing.py`

Expected: PASS with no issues.

Run: `.venv/bin/python -m ml.train --cfg job +experiment=ml/train_mil_embeddings_multiscale`

Expected: composed YAML containing all three existing level cards, `PyramidScaleDataset`, and `MultiScaleMIL`; no artifact download or training begins under `--cfg job`.

- [ ] **Step 6: Commit configuration and documentation**

```bash
git add configs README.md tests/config/test_multiscale_config.py
git commit -m "feat: configure lazy multiscale training"
```

- [ ] **Step 7: Review the final diff for scope and data safety**

Run: `git diff HEAD~5 --stat && git status --short`

Expected: only the planned typing, data, model, tests, configuration, and documentation files changed; no tiled or embedded data files exist in the diff.
