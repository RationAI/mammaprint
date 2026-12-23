import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from ml.models.aggregators import SpatialTransformerMIL, TransformerMIL
from scripts.ml import render_mp_l3_transformer_mil_sweep_1_job as renderer


ROOT = Path(__file__).resolve().parents[1]


def test_job_trains_the_pilot_recipe_on_cm5():
    job = renderer.render()
    pod = job["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    assert "activeDeadlineSeconds" not in job["spec"]
    assert "ephemeral-storage" not in json.dumps(container["resources"])
    assert [v for v in pod["volumes"] if v["name"] == "scratch"] == [
        {"name": "scratch", "emptyDir": {}}
    ]
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-A40"}

    spec = json.loads(container["args"][3].replace("$$", "$"))
    assert [run["id"] for run in spec["runs"]] == ["seed-0", "seed-1", "seed-2"]
    assert spec["max_parallel"] == 2
    overrides = [
        value for value in spec["runs"][1]["argv"][6:] if not value.startswith("hydra.")
    ]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        config = compose(config_name="ml", overrides=overrides)
    level = config.dataset.levels["3"]
    assert level.name == "l3_cancer_mask_5_embed"
    assert level.uris.val.endswith("shared-embeddings/val")
    assert "test" not in config.datamodule and not config.test_after_fit
    assert config.label_mode == "index" and config.datamodule.batch_size == 1
    assert config.seed == config.datamodule.train_seed == 1
    assert config.ml.aggregator._target_ == "ml.models.aggregators.TransformerMIL"
    assert config.ml.aggregator.final_cls_query_only
    assert config.ml.optimizer.lr == 1e-5 and config.ml.optimizer.weight_decay == 1e-3
    assert config.ml.head.dropout == 0 and config.trainer.max_epochs == 30
    assert config.trainer.precision == "32-true"
    assert set(config.ml.metrics) == {"mae", "mse", "spearman", "sign_auroc"}
    assert all(instantiate(metric) for metric in config.ml.metrics.values())


def test_positional_scale_zero_is_the_plain_transformer():
    # The tissue-only fits are taken from the arm with positional scale 0.
    torch.manual_seed(0)
    plain = TransformerMIL(16, num_heads=2, final_cls_query_only=True)
    torch.manual_seed(0)
    spatial = SpatialTransformerMIL(
        16, 224, 1.94, num_heads=2, pe_scale=0.0, final_cls_query_only=True
    )
    bag, coordinates = torch.randn(20, 16), torch.rand(20, 2) * 1e5
    torch.manual_seed(1)
    expected, _ = plain(bag)
    torch.manual_seed(1)
    observed, _ = spatial(torch.cat([bag, coordinates], dim=1))
    assert torch.equal(expected, observed)
