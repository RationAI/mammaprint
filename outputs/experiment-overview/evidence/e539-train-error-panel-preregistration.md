# E539 original-training panel selection for the CM5 error review

Freeze one wrong-sign slide and one correctly scored control on each recorded MammaPrint sign. Use only the original family-excluded L2 CM5 raw α100 out-of-fold predictions from E492 and the original E508 training attestation. This preparatory selection supplies four cases for the existing visual review. It does not evaluate imagery, masks or tile contributions. [Training error review](../index.html#MP-FOLD-HONEST-TRAIN-ERROR-REVIEW) · [E492](../index.html#E492) · [E512 sealed replay](e512-mask-audit-20261207.md)

## Exact existing inputs

Use the existing owner-only E512 and E515 source directories, supplied through runtime arguments. Verify ordinary files, ownership, mode 0600, byte sizes and SHA-256 for all eight inputs before decoding any rows. They total 67,972,706 bytes. The exact names and checksums are in the scope record. These are existing local files. The selector makes no network requests and opens no original embedding bags, image or mask files. [Exact local scope](e539-train-error-panel-scope.json)

Read the sealed E492 fit manifest, training input receipt and raw L2 prediction archive from E512. Decode only `ids`, `folds` and `raw_l2_cm5_alpha100` from the predictions. Verify the E508 fit lock and decode only `ids`, `families`, `folds` and `target` from its training-only attestation. Verify order, 1,428 training rows, the original 1,413 normalized families, canonical family and fold digests, exact training target digest, original negative/nonnegative call counts and the raw-L2-only member contract. The original source lock pins the metadata and defines the match to the roster. [Training source lock](e492-training-source-lock-20261206.json)

Use the exact original roster and E537's two pinned production tiler inputs. The local Parquet tables physically contain mixed splits. Read the slide path column across the tiler table to detect aliases of any training stem. Require a unique tiler path and exclusive internal ID for every training stem. Derive format from the verified suffix and require the E492 exact `<U4` training format digest. Scan only `slide_id` in the tile table after filtering to those training IDs. Require the exact E537 canonical count offsets digest and 11,436,024 original retained rows. Decode no x/y or other tile values. [E537 aggregate](e537-direct-coordinate-reference-aggregate.json)

## Frozen selection and outputs

A qualifying slide has `abs(recorded index) ≥ 0.30`. The recorded and predicted signs use the rule index ≥ 0 for nonnegative. For each recorded sign, match one wrong-sign call to one correct-sign call from another normalized family. Both slides in a pair must have the same original held fold and format, an absolute-index difference ≤ 0.08 and a maximum-to-minimum original CM5 tile count ratio ≤ 1.25. Verify the last cutoff with exact integers `4 × maximum ≤ 5 × minimum`. Interpret stored finite numeric targets through their shortest round-trip decimal strings for target cutoffs and gap comparisons. Accession year is not matched. Disjointness from historical visual panels is unverified.

Select both pairs jointly with four distinct families. Minimize the worst exact rational tile count ratio, then the sum of absolute-index gaps. Break ties by the SHA-256 of `E539-l2-cm5-train-error-panel-20261207` and the four zero-based canonical training ordinals joined by colons. The ordinal order is negative miss, negative correct control, nonnegative miss, nonnegative correct control. Use that ordinal tuple only if the hash ties. A failure to find two disjoint admissible pairs produces a fixed aggregate status and no ledger. No matching conditions change after running.

Run once using the existing local Python environment. Pass the exact existing private directories and a new private destination with no existing ledger. Emit a single aggregate JSON with scope, counts, source hashes and a whole-ledger digest on success. No case formats, folds, tile counts, targets, scores, residuals, paths, identifiers or per-role digests enter the public aggregate. [Selector](../../../scripts/ml/run_e539_train_error_panel.py) · [Synthetic checks](../../../tests/test_e539_train_error_panel.py)

```bash
umask 077
/path/to/workstation/python -B -m scripts.ml.run_e539_train_error_panel \
  --e512-sources /owner-only/existing-e512-sources \
  --e515-sources /owner-only/existing-e515-sources \
  --ledger-dir /owner-only/new-e539-ledger-dir
```

The ledger is a 0600 operator-only file. Its A–D operator slots are ordered by role, and its individual rows remain private. Fresh independently opaque aliases are required for any later blinded reader packet. Do not send the ledger or any case metadata to readers. This selection uses no model fitting and does not qualify future image or mask access. The visual review still requires verified source bags, exact mask custody and separate authorization for their use.
