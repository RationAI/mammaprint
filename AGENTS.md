# Cluster access

- Never submit anything to any cluster without the user's explicit approval for that submission. This includes jobs, workloads, deployments, manifests, and commands or scripts that submit them indirectly. A general request to prepare or modify code does not authorize cluster submission.
- Prepare and review changes locally. Before submitting, show the intended submission, target cluster and namespace, and affected scope, then obtain explicit approval.
- For new or revised cluster Jobs, omit explicit ephemeral-storage requests and limits, size limits on disk-backed scratch volumes, and Job or pod execution deadlines unless the user explicitly requests them. Keep the scratch mounts the workload needs.

# Experiment and dataset registration

- Add and commit an [experiment record](outputs/experiment-overview/README.md#record-an-experiment) to `outputs/experiment-overview/experiments.jsonl` when you define an experiment, before any run or cluster submission. Assign an ID and an initial status, usually `planned`.
- When you define a dataset, create its [YAML card](outputs/dataset-overview/README.md#rule-for-new-datasets) under `configs/data/` and link it from a production record in the experiment register. Commit both at creation, before any production run. Use the existing `<run_id>` placeholder for pending split artifact URIs and update the card once you verify the URIs. Link the input dataset cards from experiments that use them.
- Make a Git commit for each change to an experiment or dataset. Include the affected records and cards together with the scripts and configs added or changed for that work. Link any existing scripts and configs used in the experiment record.
- Update and commit the records as work progresses. Record job and run links as soon as they are available and add results or failures when known. Rebuild the affected overviews when their source records or cards change and include them in the same commit.
