"""Build and compare the two resolved operational pilot configurations."""

import copy
import re

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from scripts.ml.l3_a40_pilot_inputs import require


EXPERIMENT = "ml/train_mil_embeddings_spatial_transformer_regression"
DATA_CARD = "tissue_only/l3"
DATASET = "scripts.ml.l3_a40_pilot_dataset.CheckedL3SpatialScaleDataset"
TELEMETRY = "scripts.ml.l3_a40_pilot_telemetry.PilotCallback"
TRACKING_URI = "sqlite:////training-scratch/pilot-work/mlflow.sqlite"
ARMS = {"pe-zero": 0.0, "pe-point-one": 0.1}


def arm_overrides(staged, admitted, attestation_sha, output_root, arm):
    require(arm in ARMS, "unknown L3 pilot arm")
    require(
        re.fullmatch(r"[a-f0-9]{64}", attestation_sha),
        "invalid pilot input lock digest",
    )
    require(
        all(path.is_absolute() for path in (staged, admitted, output_root)),
        "pilot paths must be absolute",
    )
    output = output_root / arm
    scale = ARMS[arm]
    return [
        f"+experiment={EXPERIMENT}",
        f"data/embedded={DATA_CARD}",
        "ml/metrics=[mae,mse,spearman,thresholded_f1,thresholded_precision,thresholded_recall,thresholded_specificity]",
        "seed=0",
        "mode=fit",
        "checkpoint=null",
        "+initialize_index_head=false",
        "test_after_fit=false",
        "~data_path",
        "~datamodule.test",
        "~dataset.levels.3.uris.all",
        "~dataset.levels.3.uris.test",
        f"dataset.data_mapping={admitted / 'mapping.csv'}",
        "datamodule.batch_size=1",
        "+datamodule.eval_batch_size=1",
        "datamodule.num_workers=0",
        "+datamodule.train_seed=0",
        "ml.aggregator.final_cls_query_only=true",
        f"ml.aggregator.pe_scale={scale}",
        "trainer.accelerator=gpu",
        "trainer.devices=1",
        "+trainer.precision=32-true",
        "trainer.max_epochs=1",
        "+trainer.accumulate_grad_batches=1",
        "+trainer.limit_train_batches=1.0",
        "+trainer.limit_val_batches=1.0",
        "+trainer.num_sanity_val_steps=0",
        "+trainer.val_check_interval=1.0",
        "+trainer.check_val_every_n_epoch=1",
        "+trainer.enable_progress_bar=false",
        "trainer.log_every_n_steps=2000",
        "+logger.log_model=false",
        f"+logger.tracking_uri={TRACKING_URI}",
        f"+trainer.callbacks.pilot._target_={TELEMETRY}",
        f"metadata.run_name=l3-a40-{arm}-seed-0",
        f"+trainer.default_root_dir={output}",
        f"+trainer.callbacks.model_checkpoint.dirpath={output / 'checkpoints'}",
        f"hydra.run.dir={output}",
        "hydra.job.chdir=true",
        *(
            override
            for split in ("train", "val")
            for override in (
                f"dataset.levels.3.uris.{split}={staged / split}",
                f"datamodule.{split}._target_={DATASET}",
                f"+datamodule.{split}.attestation={admitted / 'input-lock.private.json'}",
                f"+datamodule.{split}.attestation_sha={attestation_sha}",
            )
        ),
    ]


def resolve(config_dir, overrides):
    # This mirrors the public resolve_config.py helper and ml.train. The
    # random_seed resolver is never evaluated when seed=0 is bound.
    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base=None):
        config = compose(config_name="ml", overrides=overrides)
    return OmegaConf.to_container(config, resolve=True, throw_on_missing=True)


def comparable(config, arm, staged, admitted, attestation_sha, output_root):
    result = copy.deepcopy(config)
    scale = ARMS[arm]
    output = output_root / arm
    ml, trainer, logger = (result[key] for key in ("ml", "trainer", "logger"))
    module, data = result["datamodule"], result["dataset"]
    levels = data["levels"]
    require(set(levels) in ({3}, {"3"}), "unexpected configured level")
    level = next(iter(levels.values()))
    require(
        level["name"] == "l3_tissue_embed"
        and level["level"] == 3
        and level["mpp"] == 1.94
        and level["tile_extent"] == 224
        and data["data_mapping"] == str(admitted / "mapping.csv")
        and level["uris"] == {split: str(staged / split) for split in ("train", "val")}
        and "data_path" not in result
        and "test" not in module,
        "unexpected local inputs or held split in pilot",
    )
    for split in ("train", "val"):
        expected = {
            "_target_": DATASET,
            "split": split,
            "label_mode": "index",
            "levels": levels,
            "data_mapping": str(admitted / "mapping.csv"),
            "attestation": str(admitted / "input-lock.private.json"),
            "attestation_sha": attestation_sha,
        }
        require(module[split] == expected, "pilot dataset launch contract changed")
    require(
        result["seed"] == 0
        and result["mode"] == "fit"
        and result["checkpoint"] is None
        and result["test_after_fit"] is False
        and result["initialize_index_head"] is False
        and result["feature_dim"] == 2560
        and result["label_mode"] == "index"
        and module["train_seed"] == 0
        and module["batch_size"] == module["eval_batch_size"] == 1
        and module["num_workers"] == 0
        and "cache_bag_means" not in module,
        "pilot workload or cache changed",
    )
    require(
        ml["aggregator"]["_target_"] == "ml.models.aggregators.SpatialTransformerMIL"
        and ml["aggregator"]["final_cls_query_only"] is True
        and ml["aggregator"]["pe_scale"] == scale
        and ml["encoder"]["_target_"] == "ml.models.encoders.IdentityEncoder"
        and ml["head"]["_target_"] == "ml.models.heads.LinearHead"
        and ml["head"]["out_dim"] == 1
        and ml["head"]["dropout"] == 0.5
        and ml["loss"]["_target_"] == "torch.nn.MSELoss"
        and ml["optimizer"]["_target_"] == "torch.optim.Adam"
        and ml["optimizer"]["lr"] == ml["optimizer"]["weight_decay"] == 0.001,
        "pilot model, loss, or optimizer recipe differs",
    )
    callback = trainer["callbacks"]["model_checkpoint"]
    require(
        trainer["accelerator"] == "gpu"
        and trainer["devices"] == 1
        and trainer["precision"] == "32-true"
        and trainer["max_epochs"] == trainer["accumulate_grad_batches"] == 1
        and trainer["limit_train_batches"] == trainer["limit_val_batches"] == 1.0
        and trainer["num_sanity_val_steps"] == 0
        and trainer["val_check_interval"] == trainer["check_val_every_n_epoch"] == 1
        and trainer["log_every_n_steps"] == 2000
        and logger["log_model"] is False
        and logger["tracking_uri"] == TRACKING_URI
        and trainer["callbacks"]["pilot"] == {"_target_": TELEMETRY}
        and callback["monitor"] == "valid/loss"
        and callback["mode"] == "min"
        and callback["save_top_k"] == 1
        and callback["filename"] == "best",
        "pilot trainer, telemetry, or checkpoint contract changed",
    )
    metadata = result["metadata"]
    run_name = f"l3-a40-{arm}-seed-0"
    require(
        metadata["run_name"] == logger["run_name"] == run_name
        and metadata["hyperparameters"]["pe_scale"] == scale
        and trainer["default_root_dir"] == str(output)
        and callback["dirpath"] == str(output / "checkpoints"),
        "unexpected arm identity or output path",
    )
    del ml["aggregator"]["pe_scale"]
    del metadata["hyperparameters"]["pe_scale"]
    del metadata["run_name"]
    del logger["run_name"]
    del trainer["default_root_dir"]
    del callback["dirpath"]
    return result


def resolved_pair(config_dir, staged, admitted, attestation_sha, output_root):
    commands, normalized = {}, {}
    for arm in ARMS:
        overrides = arm_overrides(staged, admitted, attestation_sha, output_root, arm)
        normalized[arm] = comparable(
            resolve(config_dir, overrides),
            arm,
            staged,
            admitted,
            attestation_sha,
            output_root,
        )
        commands[arm] = ("-m", "ml.train", *overrides)
    require(
        normalized["pe-zero"] == normalized["pe-point-one"],
        "pilot arms differ beyond PE and run identity",
    )
    return commands
