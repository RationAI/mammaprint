# L3 within-slide coordinate shuffle

The running A40 comparison tests PE 0.1 against PE off. This follow-up holds PE at 0.1 in both arms. It measures the effect of spatial correspondence by comparing true x/y pairs with the same pairs reassigned to tiles within a slide. [Original PE comparison](../index.html#MP-L3-SPATIAL-TRANSFORMER-MIL)

The shuffle uses a local PCG64 generator keyed by fit seed, split and slide ID, fixed across epochs. It leaves the embedding rows, label, bag size and coordinate-pair multiset intact. The verified loader applies each arm’s treatment to both train and reused validation. The seed pairing and training order are the same as the original alternating-arm design. Select checkpoints by the first minimum validation loss. Report shuffled minus true MAE and MSE by seed, mean and range, with selected epochs and runtime headroom. The result characterizes the bounded development recipe on reused validation.

## Exact Job for review

| Item | Scope |
|---|---|
| Target | `kubas-cluster` / `rationai-jobs-ns`. Job `mammaprint-l3-a40-coordinate-shuffle`. |
| Resources | One full NVIDIA A40, 8 CPUs, 32 GiB staging RAM and 48 GiB trainer RAM. Scratch is disk-backed with no size limit. Existing 8 GiB memory-backed shared memory. Zero retries. |
| Execution | Six serial fits, paired seeds 0–2, up to 30 epochs with patience 10. Original 2-hour staging and 4-hour-45-minute per-fit command watchdogs. No Job or pod deadline and no ephemeral-storage resource reservations or limits. |
| Data | The original 1,429 training and 305 reused validation slides. Reuse 48,687,409,957 staged bytes and the E530 whole-file fingerprints. No test access. |
| Output | Aggregate-only logs. Checkpoints and fit artifacts stay in Job-local scratch. Retain the original FP32 and 80% CUDA/NVML headroom checks. |

Manifest SHA-256 `b0478f7c7b9fa7d5a4e35f3b2a8e4e296111657241907663413ca1d808d1ef4e`. The renderer verifies the original approved efficacy manifest bytes and checks each source substitution. Offline checks covered deterministic coordinate-pair preservation, all six resolved configs, payload binding and resource constraints.

This Job is prepared for review. Review the original finished PE comparison before selecting a launch and obtain explicit submission approval for this exact manifest. [Exact manifest](mp-l3-a40-coordinate-shuffle.job.json)
