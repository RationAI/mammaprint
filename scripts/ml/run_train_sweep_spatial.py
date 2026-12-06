from kube_jobs import storage, submit_job


# Spatial-aggregator twin of run_train_sweep.py. The spatial path CANNOT be reached
# by overriding ml/aggregator=spatial_transformer on a plain experiment: the spatial
# aggregator needs ${spatial.tile_extent}/${spatial.mpp} AND the coord-aware
# SpatialScaleDataset (the (N, D+2) bag), both of which live in the spatial
# *experiment* config. So we sweep by selecting the spatial experiment per loss and
# override ONLY the head — never ml/aggregator.
#
# Each loss has its own self-consistent experiment (head out_dim, label_mode,
# output_activation and metrics all set together).
EXPERIMENT = {
    "bce": "ml/train_mil_embeddings_spatial_transformer",
    "mse": "ml/train_mil_embeddings_spatial_transformer_regression",
    "joint": "ml/train_mil_embeddings_spatial_transformer_joint",
}
HEAD = ["mlp", "linear"]


for loss, experiment in EXPERIMENT.items():
    for head in HEAD:
        name = f"mammaprint-train-prod-l3-{head}-spatial-transformer-{loss}-2"

        submit_job(
            job_name=name,
            username="kissmi",
            image="cerit.io/rationai/base:2.0.6",
            cpu=16,
            memory="48Gi",
            gpu="H100",
            public=False,
            script=[
                "git clone https://github.com/rationAI/mammaprint workdir",
                "cd workdir",
                "git checkout feat/tiling-values",
                "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
                # "export HF_TOKEN=",
                "uv sync --frozen",
                f"""
                uv run -m ml.train +experiment={experiment} \
                data/embedded=tissue_only/l3 \
                ml/head={head} \
                metadata.run_name={name} \
                """,
            ],
            storage=[storage.secure.DATA, storage.secure.PROJECTS],
        )
