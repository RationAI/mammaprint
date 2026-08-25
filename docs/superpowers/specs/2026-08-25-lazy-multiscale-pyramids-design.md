# Lazy Multiscale Pyramids Design

## Goal

Train a hierarchical MIL model on aligned level-5, level-4, and level-3 views
without creating new tiles or recomputing Virchow2 embeddings. Each training
region is a complete spatial pyramid containing one coarse tile, four
intermediate tiles, and sixteen fine tiles that cover the same physical field of
view.

## Existing data

Each configured embedding artifact contains one Parquet file per slide. A row
contains:

- `x`, `y`: the tile's top-left coordinate in pixels of that slide level;
- `embedding`: the existing Virchow2 vector.

The existing level cards provide `mpp`, `tile_extent`, and split-specific MLflow
artifact URIs. Levels 3, 4, and 5 currently use a tile extent of 224 pixels and
nominal MPP values of 1.94, 3.88, and 7.76, respectively. Tiling uses a stride of
112 pixels, so adjacent candidate pyramids may overlap. This is expected and
preserves the current sampling density.

## Coordinate model

The coarsest configured level is the anchor level. For an anchor tile at stored
coordinate `(x, y)`, define the integer scale ratio for another level as:

```text
ratio(level) = anchor_mpp / level_mpp
```

The implementation obtains `tile_extent` from configuration and never hardcodes
224. All selected levels must have that configured extent in the first version.
Every MPP-derived ratio must be within a small numerical tolerance of a positive
integer; otherwise dataset construction fails with a descriptive error.

For a ratio `r` and configured tile extent `T`, the required tiles are:

```text
(r*x + column*T, r*y + row*T)
for row, column in range(r)
```

For levels 5, 4, and 3, the ratios are 1, 2, and 4. Thus an anchor at grid index
`(3, 3)` corresponds to level-4 grid indices `(6..7, 6..7)` and level-3 grid
indices `(12..15, 12..15)`. In stored pixel coordinates, the same rule uses `T`
as the offset between non-overlapping children.

Required tiles are ordered first by configured level order and then row-major
within a level:

```text
token 0:     level 5 (1x1)
tokens 1-4: level 4 (2x2)
tokens 5-20: level 3 (4x4)
```

## Completeness policy

Only complete pyramids are retained. An anchor is removed if any one of its 21
required coordinates is absent from the independently filtered embedding
artifacts. A slide with no complete pyramid is removed from the dataset.

Dataset construction records, per slide and in aggregate:

- candidate anchor count;
- complete pyramid count;
- anchors rejected for missing tiles at each level;
- retention percentage;
- slides rejected because no complete pyramid remains.

These diagnostics are logged; they are not stored as a new data artifact in the
initial implementation.

## Dataset architecture

Add a `PyramidScaleDataset` alongside the current single-scale datasets. Its
configuration contains the selected level cards, anchor level, level order,
tile extent, split, label mapping, and label mode.

The implementation revives and tightens the repository's existing commented
multiscale vocabulary in `ml/typing.py` rather than introducing a second set of
competing concepts. The old loose `Region = dict[int, Tensor]` and
`MultiScaleBag = list[Region]` sketches are adapted to the fixed, tensorized
pyramid representation `(R, K, D)`, with explicit aliases or typed metadata for
anchor coordinates, per-level token slices, and pyramid samples. Single-scale
`Bag` and `MILSample` remain unchanged so existing experiments retain their
current static and runtime contracts.

Shared source resolution, label loading, slide intersection, collation, identity
encoding, and slide-level gated attention are reused from the current modules.
New classes are introduced only where the input shape or responsibility is
genuinely different. Public constructors and return types must be fully annotated;
unconstrained `Any`, unchecked casts, and shape-obscuring container types are
avoided unless required at an existing third-party boundary.

At initialization the dataset:

1. downloads the existing split-specific embedding artifacts using the current
   source helpers;
2. keeps only slide names present at every selected level and in the label map;
3. reads only `x` and `y` columns to determine complete anchors;
4. removes slides with zero complete anchors;
5. stores only the retained anchor coordinates and diagnostics in memory.

At `__getitem__` time it:

1. reads that slide's three existing embedding Parquets;
2. builds coordinate-to-row lookups for each level;
3. gathers the 21 embeddings for every retained anchor in deterministic order;
4. returns a pyramid bag of shape `(R, 21, D)`, where `R` varies by slide;
5. returns the existing label and slide metadata.

No embedding vectors are copied to a new persistent dataset. Repeated embeddings
caused by overlapping anchor views are gathered as tensor views/copies only for
the current training sample.

The dataset validates duplicate coordinates, embedding-width consistency,
configured level order, tile extents, scale ratios, and the final token count.
Malformed slides fail with the slide and level named in the error.

## Configuration

Add a pyramid data template that instantiates `PyramidScaleDataset` for train,
validation, and test. A concrete experiment composes the existing level-3,
level-4, and level-5 embedded data cards; it does not add new artifact URIs.

The relevant configuration shape is:

```yaml
pyramid:
  anchor_level: 5
  level_order: [5, 4, 3]
  tile_extent: 224
  require_complete: true
```

`tile_extent` is a Hydra hyperparameter. The dataset also compares it with every
selected level card so a wrong override cannot silently create incorrect views.
`require_complete` is fixed to `true` for this implementation; no padding or
missing-token path is included.

## Model architecture

Add a hierarchical pyramid aggregator consuming `(R, 21, D)`:

```text
21 aligned tile embeddings
  -> learned level embedding + learned relative-position embedding
  -> local Transformer with one pyramid CLS token
  -> one D-dimensional pyramid vector

R pyramid vectors
  -> gated-attention MIL pooling
  -> one D-dimensional slide vector
  -> existing prediction head
```

Level identities and relative positions are derived once from the configured
integer ratios and deterministic token layout. They tell the local transformer
both the magnification and location of every token. The pyramid CLS output is
computed independently for every pyramid. Gated-attention pooling across pyramid
vectors keeps slide-level cost linear in `R` and returns one interpretable weight
per pyramid.

The current `MammaprintModule` remains the outer training module. Its identity
encoder accepts the extra leading dimensions unchanged, and the new aggregator
reduces `(R, 21, D)` to the same slide-vector interface used by existing heads and
losses. Existing single-scale experiments remain unchanged.

Where the current `Aggregator[Bag]`, `MammaprintModule`, or collation annotations
are unnecessarily single-scale, their generics are tightened so both flat and
pyramid bags are accepted without weakening types globally. The change should
make invalid dataset/aggregator pairings visible to static checking wherever the
existing Hydra runtime boundary permits it.

## Testing

Unit tests use small synthetic Parquets and patched artifact downloads. They
cover:

- the `(3, 3)` mapping at levels 5, 4, and 3;
- arbitrary tile extent, including `T=256`;
- deterministic 1/4/16 row-major token ordering;
- removal of an anchor missing one level-4 or level-3 tile;
- removal of a slide with zero complete pyramids;
- rejection of non-integer MPP ratios, mismatched tile extents, and duplicate
  coordinates;
- returned `(R, 21, D)` shape, labels, and metadata;
- hierarchical aggregator input validation, output shape, finite values, and
  per-pyramid attention normalization;
- an end-to-end synthetic training forward pass through identity encoder,
  pyramid aggregator, and existing head.

Static verification runs mypy over the touched data, typing, aggregator, and
module files in addition to the repository's Ruff checks. Tests also assert that
single-scale samples still pass through the unchanged path.

Existing single-scale dataset and aggregator tests remain valid and their public
configuration paths do not change.

## Out of scope

- retiling slides;
- recomputing or rewriting embeddings;
- incomplete pyramids or learned missing-tile tokens;
- different tile extents within one pyramid;
- non-integer or irregular scale ratios;
- changing current single-scale spatial-coordinate behavior;
- deduplicating shared fine-level embeddings across overlapping pyramids inside a
  training batch.
