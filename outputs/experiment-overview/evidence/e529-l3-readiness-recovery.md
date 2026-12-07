# E529 metadata recovery

The first E529 Job stopped on its first listing request after 12.021 seconds, before accepting any body bytes. The worker's `invalid_metadata` diagnostic did not identify the exception. The Job produced no inventory or mapping receipt. [Terminal receipt](e529-l3-readiness-terminal-20261207.json) · [Worker aggregate](e529-l3-readiness-aggregate-20261207.json)

The recovery separates the two read paths and uses the same pinned training and reused-validation sources. Both phases must reproduce their existing canonical listing digests. The split inventory counts, listed bytes and ordered listing-stem digests must match across receipts. The footer receipt will also record nonempty bag counts, tile totals and maxima, and ordered footer inventory digests. The mapping receipt will record the original mapping digest and per-split mapping order digests. Require `verified_footer_metadata` and `verified_mapping_metadata` statuses with 3,470 and two requests, respectively. Treat missing, incomplete or divergent receipts as blocked.

## Workstation footer scan

Run the registered source from the repository root with this command. Redirect stdout to an owner-only file when collecting the receipt.

```bash
timeout --kill-after=10s 3600s .venv/bin/python -B -m scripts.ml.e529_l3_readiness_recovery footer
```

The workstation uses the same two public read-only MLflow listings and xOpat exact Range route tested for the original preregistration. The code only accepts a 206 response with exact range bounds, total size and body length for the eight-byte trailer and the resulting footer. It closes rejected responses without reading them. The scan covers 1,429 train files and 305 validation files, with four requests in flight, at most 3,470 requests and 115,764,320 accepted application body bytes. The socket inactivity timeout is 12 seconds and the worker only accepts completion within 50 minutes. The command stops the process at 3,600 seconds, with a ten-second grace period before forced termination. The workstation phase never opens the mapping.

## Kubas mapping join

The distinct Job `mammaprint-e529-l3-mapping-retry-20261207` in `kubas-cluster/rationai-jobs-ns` makes at most two requests with a combined 2 MiB response-body ceiling against the established internal MLflow listing endpoint. The requests go directly to the pinned service DNS name with no external proxy, credentials or redirects. The input is the original protected mapping at the exact read-only subpath from the initial Job. The worker verifies its SHA-256, parses CSV framing in bytes, decodes only split and train/validation path metadata, and checks complete unique membership for both listings. It emits aggregate metadata and digests for comparison with the workstation receipt. This phase makes no footer or feature request. [Exact mapping retry manifest](e529-l3-mapping-retry-job-20261207.json)

The mapping manifest SHA-256 is `8483028ddb52424d693870fd9c1f7bac841df267bad3fdf351d16d76c1c7219e`. It pins the recovery worker SHA-256 `1c71981de2463cbd85635d51f3a9b3b5500d943fe5e9b75ee799e3e65237b736` and the original metadata primitives SHA-256 `9d59b167765d237e50e0d6940c81981397b81e7009d6e461f7f5de9252d0484d`. The CPU request and limit are two CPUs, 4 GiB host RAM and 4 GiB ephemeral storage. The Job uses a 2 GiB scratch volume, the original pinned image, a 600-second deadline and zero retries. It does not mount other project inputs.

The retained footer digest certifies only the listed metadata. The archive's variable-length embedding type does not establish a width of 2,560 in each row. An authorized training staging check will have to verify full embedding dimensions and label eligibility separately. E529 does not fit or evaluate a model.
