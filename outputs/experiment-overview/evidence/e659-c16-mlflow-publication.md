# E659 publication of the frozen C16 model to MLflow

Publish the checksum-verified H-optimus-1 PANTHER C16 fit with FCOS mitotic-density interaction to the existing MammaPrint MLflow experiment 3. Use the exact E649-r2 array bundle evaluated by E650. The frozen model SHA-256 is `d6128d38c2704d0467d72f0ffa6d168ddef46d359da239f9f9b1be5132325f17`. [Frozen fit](../index.html#E649) · [Test evaluation](../index.html#E650)

The run will contain the fitted PCA, diagonal Gaussian mixture, affine Ridge head, and FCOS coefficients at `model/frozen-c16.npz`, along with its inference contract and provenance. Record grouped OOF aggregate metrics from the separate E636 fold fits, validation aggregates from the frozen fit replay in E652, and the historical test aggregates from E650. The test reference is 308 slides with AUROC 0.88064 and index MAE 0.15591. [Development comparison](../index.html#E636) · [Validation replay](../index.html#E652)

The publication worker checks the source hash and array schema, reuses a run tagged with the same frozen model hash on retry, reads back every uploaded artifact and metric, then finishes the run and reports its URL.

## Proposed submission

One CPU Job named `mammaprint-e659-publish-c16-mlflow-20261214` on `kubas-cluster` in `rationai-jobs-ns`. It requests one CPU and 2 GiB RAM. Its only protected storage mount is the E649 frozen model file, read-only. Aggregate metrics and lineage are packaged from the committed receipts. Outputs are the checked model and aggregate information in the existing RationAI MammaPrint MLflow experiment. [Exact Job manifest](e659-publish-c16-mlflow.job.json)
