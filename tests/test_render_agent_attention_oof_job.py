import argparse

from hydra import compose, initialize_config_dir
from mlflow.entities import RunTag
from omegaconf import OmegaConf

from scripts.ml import render_agent_attention_oof_job as job


def test_fold_tags_serialize_in_mlflow(monkeypatch, tmp_path):
    for label in ("BATCH", "ATTEMPT", "RUN", "EXECUTION"):
        monkeypatch.setenv(f"TRAIN_{label}_ID", "fixture")
    monkeypatch.setenv("TRAIN_RUN_DIR", str(tmp_path))
    args = argparse.Namespace(
        experiment=job.compact.EXPERIMENT,
        source_commit="a" * 40,
        overlay_base=job.compact.BASE,
        batch_id=job.JOB_NAME,
        max_parallel=2,
        seeds=(0,),
    )
    with initialize_config_dir(
        config_dir=str(job.batch.ROOT / "configs"), version_base=None
    ):
        for fold in job.FOLDS:
            argv = job.fold_run(args, fold, "agent")["argv"]
            config = compose(config_name="ml", overrides=argv[6:])
            tags = OmegaConf.to_container(config.logger.tags, resolve=True)
            assert tags["training_outer_fold"] == f"fold-{fold}"
            for name, value in tags.items():
                assert RunTag(name, value).to_proto().value == value
