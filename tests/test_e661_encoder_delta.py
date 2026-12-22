"""Offline tests for the E661 end-to-end encoder adaptation."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.ml import e595_ridge_core as core
from scripts.ml import run_e661_encoder_delta as e661
from scripts.ml.e563_residual_core import (
    compare,
    outer_fold,
    residual_correlation,
    ridge_head,
)
from scripts.ml.render_e661_encoder_delta_jobs import AGGREGATE, ENTRY, STAGES
from scripts.ml.render_magnification_mask_screen_jobs import ROOT
from tests.e563_fixtures import (
    SLIDE_PREFIX,
    development,
    slide_image,
    tiny_vit,
    write_pyramid,
)
from tests.e563_fixtures import frozen_selection as frozen_selection
from tests.test_residual_jobs import (
    check_isolated_import,
    check_job,
    check_remote_base,
)


# ------------------------------------------------------------------ shared ridge


def test_ridge_head_matches_the_e563_dual_ridge():
    dev = development()
    for _, fit, held in core.cross_validation(
        dev.train, dev.folds, dev.families, dev.target
    ):
        weight, intercept = ridge_head(dev.features, dev.target, fit)
        dual = core.ridge_scores(dev.features @ dev.features.T, dev.target, fit, held)
        assert np.allclose(dev.features[held] @ weight + intercept, dual, atol=1e-12)


def test_outer_fold_rejects_an_unknown_fold():
    with pytest.raises(ValueError, match="Fold 9"):
        outer_fold(development(), 9)


def test_residual_correlation_and_go_rule():
    rng = np.random.default_rng(0)
    target = rng.normal(size=400) * 0.3
    baseline = target + 0.3 * rng.normal(size=400)
    families = np.arange(400).astype(str)
    link = residual_correlation(target - baseline, target - baseline, families)
    assert link["r"] == pytest.approx(1)
    assert residual_correlation(target, np.zeros(400), families)["r"] == 0
    better = compare(target, (target + baseline) / 2, baseline, families)
    assert better["go"] and better["contrast"]["delta_auroc"] > 0.005
    assert not compare(target, baseline, baseline, families)["go"]


# ------------------------------------------------------------------ partitions


@pytest.mark.parametrize("fold", e661.FOLDS)
def test_training_plan_never_shares_a_family_and_scores_out_of_fold(fold):
    dev = development()
    plan = e661.training_plan(dev, fold, "lora")
    parts = [set(dev.families[plan[k]]) for k in ("learn", "check", "held")]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert set(np.concatenate([plan[k] for k in ("learn", "check", "held")])) == set(
        dev.train
    )
    assert set(dev.folds[plan["held"]]) == {fold}
    # Each learn slide is scored by a ridge fitted without its own fold.
    row = 3
    slide = plan["learn"][row]
    rows = plan["learn"][dev.folds[plan["learn"]] != dev.folds[slide]]
    weight, intercept = ridge_head(dev.features, dev.target, rows)
    assert np.allclose(plan["learn_weight"][row], weight)
    assert plan["learn_residual"][row] == pytest.approx(
        dev.target[slide] - dev.features[slide] @ weight - intercept
    )


def test_shuffled_arm_only_permutes_the_training_residuals():
    dev = development()
    real, null = (e661.training_plan(dev, 1, arm) for arm in e661.ARMS)
    assert not np.array_equal(real["learn_residual"], null["learn_residual"])
    assert np.allclose(np.sort(real["learn_residual"]), np.sort(null["learn_residual"]))
    assert np.array_equal(real["check_residual"], null["check_residual"])


# ------------------------------------------------------------------ encoder


def test_a_fresh_adapter_changes_nothing_and_only_the_adapter_trains():
    module, reference = tiny_vit(), tiny_vit()
    encoder = e661.DeltaEncoder(module, tail=2, rank=2)
    images = torch.randn(3, 3, 224, 224)
    delta = encoder(images)
    assert encoder.checked and torch.equal(delta, torch.zeros_like(delta))
    trainable = {id(p) for p in module.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in encoder.parameters()}
    assert len(encoder.layers) == 4  # qkv and proj of two blocks
    with torch.no_grad():
        encoder.layers[0].up.fill_(0.5)
        changed = encoder(images)
        encoder._set(False)
        assert torch.equal(module(images), reference(images))  # frozen path intact
        encoder._set(True)
        assert torch.allclose(changed, module(images) - reference(images), atol=1e-6)
    assert changed.abs().max() > 0


def test_a_split_forward_that_differs_from_the_vit_is_refused():
    module = tiny_vit()
    encoder = e661.DeltaEncoder(module, tail=2, rank=2)
    encoder._head = lambda tokens: tokens[:, 0].float() * 2
    with pytest.raises(ValueError, match="Split forward differs"):
        encoder(torch.randn(1, 3, 224, 224))


def test_full_size_encoder_has_the_documented_adapter():
    import timm

    with torch.device("meta"):
        module = timm.create_model(
            "vit_giant_patch14_reg4_dinov2", pretrained=False, num_classes=0,
            init_values=1e-5, dynamic_img_size=False, img_size=224,
        )  # fmt: skip
        encoder = e661.DeltaEncoder(module)
        encoder.checked = True
        assert encoder(torch.empty(2, 3, 224, 224)).shape == (2, 1536)
    assert len(module.blocks) == 40
    assert sum(p.numel() for p in encoder.parameters()) == 589_824


# ------------------------------------------------------------------ tiles


def test_tile_sample_is_deterministic_per_slide_and_draw():
    first = e661.tile_sample("a", 50, 32, 1)
    assert np.array_equal(first, e661.tile_sample("a", 50, 32, 1))
    assert not np.array_equal(first, e661.tile_sample("a", 50, 32, 2))
    assert not np.array_equal(first, e661.tile_sample("b", 50, 32, 1))
    assert len(set(first)) == 32
    assert e661.tile_sample("a", 3, 8, 1).max() < 3  # small bags repeat tiles


# ------------------------------------------------------------------ whole fold


@pytest.fixture
def study(tmp_path, monkeypatch, frozen_selection):
    """Slides whose E563 residual is their stain tint, which only pixels reveal."""
    pytest.importorskip("openslide")
    tint = np.random.default_rng(5).permutation(np.repeat([-1, 1], 25)).repeat(2)
    dev = development(extra=0.25 * tint)
    frozen_selection.wsi.mkdir()
    paths = {}
    for sign in (-1, 1):
        for copy in range(2):
            path = frozen_selection.wsi / f"tint{sign}-{copy}.tiff"
            write_pyramid(path, slide_image(copy, tint=60 * sign))
            paths[sign, copy] = path
    config = frozen_selection.build(dev, lambda i: paths[tint[i], i % 2])
    monkeypatch.setattr(e661, "load_development", lambda config: dev)
    for name, value in {
        "EPOCHS": 6,
        "TRAIN_TILES": 3,
        "INNER_TILES": 3,
        "SCORE_TILES": 3,
        "LEARNING_RATE": 3e-2,
        "INNER_FRACTION": 0.2,
    }.items():
        monkeypatch.setattr(e661, name, value)

    def fit(fold, arm="lora", workers=0):
        return e661.fit_fold(
            config,
            fold,
            arm,
            tmp_path / "out",
            tmp_path / "scratch",
            workers=workers,
            device="cpu",
            encoder_factory=lambda device: e661.DeltaEncoder(
                tiny_vit(dim=dev.features.shape[1]), tail=2, rank=2
            ),
        )

    return dev, config, fit, tmp_path / "out"


def test_encoder_learns_a_pixel_signal_the_ridge_misses(study):
    _, config, fit, out = study
    results = [fit(fold) for fold in e661.FOLDS]
    assert all(r["best_epoch"] > 0 and r["continue"] for r in results)
    assert min(r["held_residual_correlation"]["r"] for r in results) > 0.5
    result = e661.aggregate(config, out)
    train = result["grouped_oof_1428"]
    assert train["go"] and train["residual_correlation"]["r"] > 0.5
    assert result["validation_304"]["contrast"]["delta_index_mae"] < 0
    # Printed and shared aggregates carry no slide IDs or paths.
    for path in [*out.glob("*.json")]:
        assert SLIDE_PREFIX not in path.read_text()
    with pytest.raises(ValueError, match="already finished"):
        fit(1)
    (out / "lora-fold3.private.npz").unlink()
    with pytest.raises(FileNotFoundError):
        e661.aggregate(config, out)


def test_no_improvement_returns_the_baseline(study, monkeypatch):
    _, _, fit, out = study
    monkeypatch.setattr(e661, "LEARNING_RATE", 0.0)
    result = fit(2)
    assert result["best_epoch"] == 0 and not result["continue"]
    with np.load(out / "lora-fold2.private.npz") as data:
        assert not data["held"].any() and not data["val"].any()


def test_worker_processes_read_the_same_tiles(study):
    dev, config, _, out = study
    from scripts.ml.magnification_mask_policies import load_reference_roster

    work = out.parent / "work"
    work.mkdir()
    slides = e661.staged_slides(
        config, load_reference_roster(config), [str(s) for s in dev.ids[:4]], work
    )
    bags = [slides[str(s)] for s in dev.ids[:4]]
    assert all(len(b["xy"]) == 5 for b in bags)  # residual 0.90 is excluded
    direct = [images for _, images in e661.loader(bags, 3, 1, 0)]
    spawned = [images for _, images in e661.loader(bags, 3, 1, 2)]
    assert all(torch.equal(a, b) for a, b in zip(direct, spawned, strict=True))
    changed = {**bags[0], "source_stat": [1, 1]}
    with pytest.raises(ValueError, match="source WSI changed"):
        e661.SlideTiles([changed], 3, 1)[0]


def test_unknown_arm_or_fold_is_refused(tmp_path):
    for fold, arm in ((0, "lora"), (1, "other")):
        with pytest.raises(ValueError, match="Unknown arm or fold"):
            e661.fit_fold({}, fold, arm, tmp_path, tmp_path)


def test_worker_never_names_the_test_split():
    text = Path(e661.__file__).read_text()
    assert json.dumps("test") not in text and "'test'" not in text


# ------------------------------------------------------------------ jobs


def test_bfloat16_gradients_match_full_precision():
    images, direction = torch.randn(2, 3, 224, 224), torch.randn(8)
    gradients = []
    for enabled in (False, True):  # the GPU run uses bfloat16 autocast
        torch.manual_seed(0)
        encoder = e661.DeltaEncoder(tiny_vit(), tail=2, rank=2)
        with torch.autocast("cpu", torch.bfloat16, enabled=enabled):
            delta = encoder(images)
        assert delta.dtype == torch.float32
        (delta @ direction).sum().backward()
        gradients.append(torch.cat([p.grad.flatten() for p in encoder.parameters()]))
    assert gradients[0].norm() > 0
    assert torch.cosine_similarity(*gradients, dim=0) > 0.999


def test_committed_manifests_are_current_and_follow_the_rules(tmp_path):
    jobs = {}
    for path, render in STAGES.items():
        items = json.loads((ROOT / path).read_text())["items"]
        assert items == render(), "Re-run scripts.ml.render_e661_encoder_delta_jobs"
        jobs |= {job["metadata"]["name"]: job for job in items}
    assert len(jobs) == 7
    for name, job in jobs.items():
        aggregate = "aggregate" in name
        files = check_job(job, gpu=not aggregate)
        if aggregate:
            check_isolated_import(AGGREGATE, files, tmp_path)
        else:
            check_remote_base(ENTRY, files)
