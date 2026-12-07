# E536 original L2 CM5 coordinate parity

Verify the compact coordinate compiler from `63d31f59755197afd2f3bd650b97aab2bfbf6561` against all 1,428 original training bags. The H1 tile-budget fit still requires the four upstream embedding receipts. This CPU check measures source custody, exact coordinate parity, packet size and elapsed time. [Compact route](h1-l1-l2-tile-budget-compact-20261207.md) · [Existing compiler](../../../scripts/ml/h1_l2_tile_budget_inputs.py)

## Protected inputs

Mount only the four files below from `projects-rw`. All mounts are read-only and use file-specific subpaths. Verify the fixed E492 metadata lock, original roster and mapping hashes, exact E180 manifest and the membership packet's size and hash before either artifact GET. Standard dependency bootstrapping can occur earlier. Apply the UID-1000 owner and group/other mode checks to the two E180 files. E278 verified the original sealed witness. Whether its physical pair remains mountable in Kubas has not been verified. [E492 source lock](e492-training-source-lock-20261206.json) · [E278 verification worker](../../../scripts/ml/preflight_e278_tissue_membership_oof.py)

| Source | `projects-rw` subpath | SHA-256 |
| --- | --- | --- |
| Roster | `mammaprint/magnification-mask-screen/20261204/report/roster.csv` | `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54` |
| Mapping | `mammaprint/data_mapping.csv` | `90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286` |
| E180 manifest | `mammaprint/magnification-mask-screen/20261206-e180-input/membership/manifest.json` | `7cc8a26d2711bb336caa1b1fe8eb5855dfb725d8b201d5b2391cf44acba43f2b` |
| E180 membership | `mammaprint/magnification-mask-screen/20261206-e180-input/membership/membership.npz` | Exact size and SHA-256 from the verified manifest |

The mapping reader projects `path`, `split` and `record_num` and joins the original training paths one to one with the canonical roster. The membership reader decodes only `original_counts` and `coordinate_sha256`. It verifies the original training order, all positive per-bag counts, 11,436,024 total rows and one well-formed coordinate digest per bag. Whole-file hashes include any unprojected columns or members. The worker does not decode assay values or packed retained memberships. [E180 coordinate contract](../../../scripts/ml/e180_tissue_membership_contract.py)

## Two exact tiler reads

Use the established internal `http://mlflow-s3.rationai-mlflow` service. Make at most one direct GET per object under `/api/2.0/mlflow-artifacts/artifacts/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask/`. Require HTTP 200 and identity content encoding. Accept either one exact `Content-Length` or one `Transfer-Encoding: chunked` header with no length. Reject redirects, partial responses, contradictory framing and any `Content-Range` before reading a body. For chunked framing, read at most one decoded byte past the pinned size to check for EOF. Any extra byte fails the object and is never written. Record framing counts, decoded bytes read, verified bytes and any overrun byte. Use a 15-second socket inactivity timeout and check the cumulative 240-second transfer budget between reads and before success. The hard 1,200-second Job deadline covers blocking operations. Verify the two complete mixed-split Parquet bodies, totaling 67,661,962 bytes, against their pinned hashes before opening either. [Original E515 source receipts](e515-six-control-readiness-20261207.json)

| Object | Bytes | SHA-256 |
| --- | ---: | --- |
| `slides.parquet` | 171,598 | `cf047512a9775b69d67c61b8b5256e5297fa855dfdb3adc9ac27f8a6534af46d` |
| `tiles.parquet` | 67,490,364 | `7bd55001d46782e8a9e63c5a1eb430257bce7c1f60a29a1ce1f7aa74d5de1c02` |

## Verification and output

Use the existing compact compiler to project path and geometry metadata from the slide table and `slide_id`, `x` and `y` from the tile table. Arrow may decode mixed row groups while applying the training filter. The coordinate rows handed to Python and the resulting packet contain only the original training tiler keys. Require an exclusive path-to-key join, native L2 geometry (112-pixel stride and 224-pixel extent), unique on-lattice coordinates, and exact count and sorted uint64 coordinate SHA-256 for every bag. The only success condition is full parity for all 1,428 bags and 11,436,024 coordinates. No feature, H1 L2, image, mask or assay data enter the verification.

Write the identifier-free packet with little-endian `offsets` and `native_keys` in private scratch. Record the NPZ size and SHA-256, canonical array hashes, source hashes and separate timing for protected binding, transfer, projection and packet writing. Verify cleanup of the packet and staged Parquets before reporting success. On forced termination the scratch volume is private for the pod's lifetime and cleanup is unverified. Emit one aggregate JSON to scratch and stdout, with a fixed reason code and no source rows if a stage fails. Use zero retries and no fallback paths. A missing `subPath` can prevent the container from starting, in which case Kubernetes status is the receipt.

The exact Job targets `kubas-cluster/rationai-jobs-ns`. It requests 2 CPUs, 4 GiB RAM and 2 GiB ephemeral storage. It limits CPU and RAM and uses an emptyDir without a separate size limit. Its hard deadline is 1,200 seconds. Staged data and the packet together need about 160 MB before dependency and interpreter overhead. The worker writes only inside scratch. [Exact Job](e536-coordinate-parity.job.json) · [Scope](e536-coordinate-parity-scope.json)

Synthetic checks exercised a complete compile with mixed splits, proved that it matches the existing compiler's packet bytes, and rejected incorrect custody, headers and body digests. [Synthetic tests](../../../tests/test_e536_coordinate_parity.py)
