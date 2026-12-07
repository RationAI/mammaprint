# E538 original CM5 tiler custody and scorer geometry

Verify that the two exact original CM5 tiler objects can reach an isolated Kubas CPU worker and reproduce the E537 geometry needed by the registered H1 tile-budget scorer. E536 failed its protected-input precheck before any GET. E538 uses the original roster, original mapping and committed E537 parity. The H1 fit still requires its upstream embedding receipts and the existing L1 parity checks. [E536](../index.html#E536) · [E537 aggregate](e537-direct-coordinate-reference-aggregate.json) · [H1 geometry option](h1-l1-l2-tile-budget-e537-route-20261207.md)

## Exact input scope

Mount two file-specific `projects-rw` subpaths read-only. Verify both are regular files. Verify their exact hashes and the E492 canonical training order. Read the roster's split metadata and project only `path`, `split` and `record_num` from the mapping. The geometry join uses the original training paths. No assay values are decoded. The E537 result is in the reviewed source payload with SHA-256 `ac498d810252ec9d7f841a4ab3c40f4dcf2baaeb40b33b90d49ac0c7ad28892c`. These checks finish before the first tiler GET. The worker uses the same pinned runtime dependency bootstrap as E536.

| Source | Read-only subpath | SHA-256 |
| --- | --- | --- |
| Roster | `mammaprint/magnification-mask-screen/20261204/report/roster.csv` | `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54` |
| Mapping | `mammaprint/data_mapping.csv` | `90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286` |

Use the existing E536 transport unchanged. Make at most one GET per object through `http://mlflow-s3.rationai-mlflow` under `/api/2.0/mlflow-artifacts/artifacts/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask/`. Require HTTP 200, identity encoding and either one exact Content-Length or a single chunked transfer with no Content-Length. Reject redirects, partial responses and contradictory framing. Check exact length and SHA-256. Use a 15-second socket inactivity timeout and check the shared 240-second monotonic transfer budget between reads and before success. The separate 1,200-second Job deadline covers blocking operations. Chunked framing allows one extra byte to test for end of stream. An extra byte fails the object and never reaches scratch. The worker uses no credential sources or alternate read routes.

| Object | Bytes | SHA-256 |
| --- | ---: | --- |
| `slides.parquet` | 171,598 | `cf047512a9775b69d67c61b8b5256e5297fa855dfdb3adc9ac27f8a6534af46d` |
| `tiles.parquet` | 67,490,364 | `7bd55001d46782e8a9e63c5a1eb430257bce7c1f60a29a1ce1f7aa74d5de1c02` |

Only open the tiler Parquets after both exact bodies verify. The physical files contain multiple splits. The scorer matches full original mapping paths and checks exclusive tiler IDs, then filters training IDs while selecting `slide_id`, `x` and `y`. Arrow may decompress pages with other splits while applying the filter. Require exactly 1,428 training bags, exactly 11,436,024 unique on-lattice coordinates within bags, and the unchanged E537 canonical byte hashes for little-endian `int64` offsets and `uint64` native keys. The sorted native key arrays remain in memory. [Frozen E536 transport](../../../scripts/ml/run_e536_coordinate_parity.py) · [Exact H1 scorer geometry binder](../../../scripts/ml/h1_l2_tile_budget_e537_inputs.py)

## Operating bounds and output

The exact Job targets `kubas-cluster/rationai-jobs-ns` with no GPU, 2 CPU and 4 GiB RAM requests and limits, and a 2 GiB ephemeral-storage scheduling request. Disk scratch has no hard size limit. Use a single Pod attempt and a 1,200-second active deadline. The tiler bodies use 67,661,962 bytes of disposable scratch. Read-only roots and the two read-only file mounts isolate the work under `/scratch`. On success, verify temporary tiler file cleanup. An interrupted or expired run cannot attest cleanup.

Emit one aggregate JSON to scratch and stdout with input pins, transport counts and bytes, timings, canonical hashes and success or a fixed failure code. The run emits no row identifiers or coordinates. It reads no embeddings, H1 vectors, masks, imagery or checkpoints and performs no fit or project write. No output packet is retained. The successful result establishes exact geometry custody for the observed CPU environment. H1 scoring separately requires exact tiler files in its scoring environment, the four independently verified H1 L2 receipts and E90/E503 parity. [Exact Job](e538-tiler-custody.job.json) · [Scope](e538-tiler-custody-scope.json)

Synthetic checks use both GET framing forms, reproduce the scorer geometry hashes, and fail closed on changed preflight sources, changed bodies and a mismatched full training path. The exact payload imported in isolation and stopped on a synthetic missing roster with zero requests. [Tests](../../../tests/test_e538_tiler_custody.py)
