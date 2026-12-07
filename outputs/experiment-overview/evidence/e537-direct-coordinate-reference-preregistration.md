# E537 direct original L2 coordinate reference

Verify that the original CM5 Virchow2 L2 training archive yields the same coordinates as the pinned original CM5 tiler. The comparison covers all 1,428 original training bags and 11,436,024 original retained coordinates in canonical training order. E536 stopped at a protected-mount precheck with zero artifact GETs. E537 uses the published archive as an independent reference for the same coordinates. [E536](../index.html#E536) · [Existing H1 tile-budget comparison](../index.html#MP-H1-L1-L2-TILE-BUDGET)

## Read scope

Pass the existing owner-only E515 cache directory through `--sources` on the workstation. Verify the directory and regular-file custody, size and whole-file SHA-256 for each input before HTTP access.

| Local file | Bytes | SHA-256 |
| --- | ---: | --- |
| `roster.csv` | 54,910 | `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54` |
| `l2-slides.parquet` | 171,598 | `cf047512a9775b69d67c61b8b5256e5297fa855dfdb3adc9ac27f8a6534af46d` |
| `l2-tiles.parquet` | 67,490,364 | `7bd55001d46782e8a9e63c5a1eb430257bce7c1f60a29a1ce1f7aa74d5de1c02` |

Bind only the exact original training roster in canonical order. From the slide table's `path` metadata, require one tiler path per training stem across the physical file. Use the existing training path-to-ID join to verify 112-pixel stride, 224-pixel extent and no tiler ID shared with any other path. The original tiler tables physically contain mixed splits. The tile-table projection selects `slide_id`, `x` and `y` by training-only tiler IDs before handing rows to Python. Parquet may decompress mixed row groups while applying that filter. The coordinate verification uses no mapping or assay file. [Original tiler pins](e515-six-control-readiness-20261207.json) · [Canonical E492 order](e492-training-source-lock-20261206.json) · [Existing join and projection](../../../scripts/ml/h1_l2_tile_budget_inputs.py)

Use the read-only workstation MLflow listing endpoint and xOpat `/api/raw` route already used in the E509 review. Make one listing GET for run `b88229631c214c8e8d1161ce5f2ef23b`, directory `l2_cancer_mask_5_embed_train`. Verify the original E509 names-and-byte-sizes inventory SHA-256 `fcb9fa3066807588aaf190f6466254d99bbeeb89df3c3b973bb6262a87fb3e2c`. The extra listed object stays excluded from body access. Read only the original training files in the exact `/secure_mlflow/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train/` path. The opener disables proxies and redirects and supplies no cookies or credentials. [E509 full audit](e509-full-coordinate-audit-20261207.json) · [Prior two-format L2 range check](e509-spatial-fit-result-review-20261207.md) · [Archive card](../../../configs/data/embedded/cancer_mask_5/l2.yaml)

## Projection and proof

Read one eight-byte trailer and one bounded footer per admitted bag. Require an exact HTTP 206 response, `Content-Range` with the pinned object size, exact `Content-Length` and identity encoding for every requested interval. When the trailer provides a strong ETag, require it on later responses and send it as a condition. Require consistent Last-Modified headers across responses when present. Without a strong ETag, reread the exact footer and trailer together after the coordinate transfers and before decoding coordinates. Require byte equality with the first reads. Every bag must match the independently hash-pinned tiler set. This verifies projected x/y values and the inventory. A same-size object change with identical metadata is possible, and this run does not establish immutable full embedding files.

Use the original E509 float32 list, large-list or fixed-width-list metadata contract for `embedding`. A fixed-width list must declare 2,560 features. Verify column chunk bounds and disjoint spans against every column before requesting the exact x/y pages. Load the footer and coordinate pages into memory and expose only those pages to the Parquet reader. Require non-null, nonnegative coordinates on the original absolute 112-pixel lattice, unique coordinates, positive row counts and one sorted native-key SHA-256 match per bag. Verify the total and sorted canonical uint64 key array and int64 offsets across the whole cohort. The aggregate verifies the complete parity and reports canonical hashes, total requests, bytes and elapsed time. It contains no row identifiers, coordinates, embedding values, validation/test data values or assay values. The Parquet footers contain embedding metadata. Keep no coordinate packet or object copy. [Worker](../../../scripts/ml/run_e537_coordinate_reference.py) · [Synthetic checks](../../../tests/test_e537_coordinate_reference.py)

## Fixed operating bounds

The workstation command uses four workers, one listing, at most 15,708 range GETs and a 256 MiB budget reserved before requests. The listing is limited to 1 MiB plus one chunked EOF check byte. Per bag allow 180,000 footer bytes, four row groups, up to 65,535 rows as in the verified E184 count format, and 400,000 compressed x/y bytes total. Cap each declared uncompressed coordinate chunk at 2 MiB. The existing per-slide writer uses PyArrow's default row-group sizing and the original compact count domain is far below its default group size. The four-group ceiling allows limited variation in the original writer layout. All-count scope, page validation and hard request budgets remain binding. Use a 12-second inactivity timeout, a cooperative 1,160-second budget and an external watchdog that kills the worker at 1,200 seconds. Stop on any unverified object, format, path, limit or digest. There are zero retries and no transport fallback.

The exact local tiler files occupy 67.66 MB. The canonical coordinate buffers occupy about 91.5 MB. The projected reader uses memory and makes no sparse or full-file copies. Four CPU threads and a 4 GiB working allocation are sufficient for the bounded projection and the existing Arrow join. With one group per bag and no strong ETags, the run would make 7,141 requests. A strong ETag on every bag would bring that to 5,713 requests. The prior E529 workstation run returned 3,470 L3 footer requests in 114 seconds. That timing supports a minutes-scale estimate for E537. Full L2 transport and page sizes remain untested. [E529 metadata receipt](e529-l3-readiness-footer-20261207.json)

Run once from the registered source with the existing workstation Python environment and redirect stdout to a fresh owner-only aggregate file.

```bash
umask 077
/path/to/workstation/python -B -m scripts.ml.run_e537_coordinate_reference \
  --sources /owner-only/existing-e515-cache > /owner-only/e537-aggregate.json
```

A full pass gives an aggregate canonical geometry witness for a future optional H1 input route. The existing H1 fit still requires all four verified H1 L2 completion receipts and its exact scorer inputs.
