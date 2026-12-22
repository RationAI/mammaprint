"""Offline tests for the E662 nucleus embedding and fit."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import e595_ridge_core as core
from scripts.ml import run_e662_h1_nucleus_embed as embed
from scripts.ml import run_e662_h1_nucleus_fit as nucleus_fit
from scripts.ml.render_e662_h1_nucleus_jobs import CARD, EMBED, FIT, STAGES
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, ROOT
from tests.e563_fixtures import GRID, SLIDE_PREFIX, development, tiny_vit, write_pyramid
from tests.e563_fixtures import frozen_selection as frozen_selection
from tests.test_residual_jobs import (
    check_isolated_import,
    check_job,
    check_remote_base,
    payload_files,
)


BACKGROUND, NUCLEUS = (228, 168, 198), (105, 68, 140)


def stained(height, width, centres, radius=14, seed=0):
    """Pink stroma with round purple nuclei of known position and size."""
    rng = np.random.default_rng(seed)
    image = np.empty((height, width, 3))
    image[:] = BACKGROUND
    y, x = np.mgrid[:height, :width]
    for cy, cx in centres:
        image[(y - cy) ** 2 + (x - cx) ** 2 <= radius**2] = NUCLEUS
    noisy = image + rng.normal(0, 4, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


CENTRES = [(60, 60), (60, 200), (224, 224), (300, 100), (380, 380)]


# ------------------------------------------------------------------ segmentation


def test_known_nuclei_are_found_with_their_physical_size():
    field = stained(448, 448, [*CENTRES, (2, 300)])  # the last one is cut off
    nuclei = embed.find_nuclei(field[None])
    rows = nuclei["morphometry"]
    assert len(rows) == len(CENTRES)  # the border nucleus is dropped
    expected = np.pi * 14**2 * embed.UM_PER_PX**2
    assert np.allclose(rows[:, 0], expected, rtol=0.15)
    assert (rows[:, 1] < 0.4).all() and (rows[:, 2] > 0.9).all()  # round and convex
    assert pytest.approx(0.2425) == embed.UM_PER_PX


def test_touching_nuclei_are_split_and_specks_and_blobs_are_dropped():
    pair = embed.find_nuclei(stained(448, 448, [(200, 200), (200, 226)])[None])
    assert len(pair["morphometry"]) == 2
    assert (pair["morphometry"][:, 5] < 8).all()  # nearest neighbour, um
    assert (pair["morphometry"][:, 6] == 1).all()
    speck = stained(448, 448, [(100, 100)], radius=4)
    blob = stained(448, 448, [(224, 224)], radius=60)
    assert not len(embed.find_nuclei(np.stack((speck, blob)))["morphometry"])


def test_black_artefacts_do_not_hide_the_nuclei():
    fields = np.stack([stained(448, 448, CENTRES, seed=i) for i in range(4)])
    fields[0, :200] = 0  # pen or a scan hole: far darker than any nucleus
    nuclei = embed.find_nuclei(fields)
    assert nuclei["threshold"] < 0.1
    assert len(nuclei["morphometry"]) >= 3 * len(CENTRES)


def test_patch_overlap_counts_every_nuclear_pixel():
    labels = np.zeros((448, 448), dtype=int)
    labels[14:28, 14:42] = 7  # exactly two patches of row 1
    labels[30:34, 0:4] = 9
    nucleus, patch, pixels = embed.patch_overlap(labels)
    assert nucleus.tolist() == [0, 0, 1]
    assert patch.tolist() == [33, 34, 64]
    assert pixels.tolist() == [196, 196, 16]


# ------------------------------------------------------------------ embedding


def test_patch_tokens_are_in_field_raster_order():
    """A module that returns each patch's mean pixel must reproduce the field."""

    class PatchMean:
        def forward_features(self, images):
            grid = images[:, 0].unfold(1, 14, 14).unfold(2, 14, 14).mean((-1, -2))
            tokens = torch.zeros(len(images), 261, 1)
            tokens[:, 5:, 0] = grid.flatten(1)
            return tokens

    fields = torch.randint(0, 255, (2, 448, 448, 3), dtype=torch.uint8)
    _, patches = embed.field_tokens(
        PatchMean(), fields, lambda t: t.float().permute(0, 3, 1, 2), batch=3
    )
    expected = fields[..., 0].float().view(2, 32, 14, 32, 14).mean((2, 4)).flatten()
    assert torch.allclose(patches[:, 0], expected, atol=1e-3)


def test_pool_is_the_area_weighted_average_of_covered_patches():
    patches = torch.randn(1024, 4)
    nuclei = {
        "morphometry": np.zeros((3, 7), np.float32),
        "nucleus": np.array([0, 0, 1, 2]),
        "patch": np.array([5, 6, 6, 9]),
        "pixels": np.array([100, 50, 30, 196], np.float32),
    }
    result = embed.pool(torch.randn(4, 4), patches, nuclei, np.array([0, 2]))
    assert np.allclose(
        result["nuclei"][0], (100 * patches[5] + 50 * patches[6]) / 150, atol=2e-3
    )
    assert np.allclose(result["nuclei"][1], patches[9], atol=2e-3)
    share = np.zeros(1024)
    share[[5, 6, 9]] = np.array([100, 80, 196]) / 196
    x = patches.numpy()
    assert np.allclose(result["means"][2], share @ x / share.sum(), atol=1e-5)
    assert np.allclose(result["means"][3], (1 - share) @ x / (1 - share).sum(), atol=1e-5)  # fmt: skip
    none = {k: v[:0] for k, v in nuclei.items()}
    empty = embed.pool(torch.randn(4, 4), patches, none, np.array([], int))
    assert np.array_equal(empty["means"][2], empty["means"][1])


@pytest.fixture
def slides(tmp_path, monkeypatch, frozen_selection):
    pytest.importorskip("openslide")
    dev = development(train=20, val=4)
    frozen_selection.wsi.mkdir()
    rng = np.random.default_rng(1)
    height, width = GRID[1] * 448, GRID[0] * 448
    paths = []
    for copy in range(2):
        centres = np.column_stack(
            (rng.integers(30, height - 30, 60), rng.integers(30, width - 30, 60))
        )
        image = stained(height, width, centres, seed=copy)
        path = frozen_selection.wsi / f"slide{copy}.tiff"
        write_pyramid(path, image)
        paths.append((path, image))
    config = frozen_selection.build(dev, lambda i: paths[i % 2][0])
    monkeypatch.setattr(embed, "FIELDS", 4)
    monkeypatch.setattr(embed, "NUCLEI", 20)
    return SimpleNamespace(dev=dev, config=config, paths=paths, root=tmp_path)


def test_fields_are_the_level_0_pixels_under_the_level_1_tile(slides):
    path, image = slides.paths[0]
    xy = np.array([[224, 224]])
    slide = {"slide_id": "a", "path": str(path), "level": 1, "source_stat": None}
    field = embed.read_fields({**slide, "xy": xy})
    assert np.array_equal(field[0], image[448:896, 448:896])
    # A slide whose finest level is the L1 resolution is upsampled to 448 px.
    coarse = embed.read_fields({**slide, "level": 0, "xy": xy})
    assert coarse.shape == (1, 448, 448, 3)
    changed = {**slide, "xy": xy, "source_stat": [1, 1]}
    with pytest.raises(ValueError, match="source WSI changed"):
        embed.read_fields(changed)


def corrupt_level_0_tile(path, row, column):
    """Damage one compressed level-0 tile in place, as in the cohort's bad slides."""
    tifffile = pytest.importorskip("tifffile")
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        across = -(-page.imagewidth // page.tilewidth)
        tile = row * across + column
        offset, size = page.dataoffsets[tile], page.databytecounts[tile]
        side = page.tilewidth
    with path.open("r+b") as file:
        file.seek(offset)
        file.write(b"\xff" * size)
    return side


def test_unreadable_fields_are_skipped_and_the_reader_recovers(slides):
    path, image = slides.paths[0]
    side = corrupt_level_0_tile(path, 0, 0)
    assert side <= 448
    # The damaged field is read first, so a poisoned handle would lose the second.
    xy = np.array([[0, 0], [224, 224]])
    slide = {"slide_id": "a", "path": str(path), "level": 1, "source_stat": None}
    fields = embed.read_fields({**slide, "xy": xy})
    assert len(fields) == 1
    assert np.array_equal(fields[0], image[448:896, 448:896])
    with pytest.raises(ValueError, match="No readable field"):
        embed.read_fields({**slide, "xy": xy[:1]})


def test_a_corrupt_slide_does_not_stop_the_shard(slides):
    corrupt_level_0_tile(slides.paths[0][0], 0, 2)
    result = embed.run(
        slides.config, 0, slides.root / "out", slides.root / "scratch",
        workers=0, device="cpu", module_factory=lambda device: tiny_vit(),
    )  # fmt: skip
    assert result["slide_count"] == 12
    assert result["unreadable_fields"] >= result["slides_with_unreadable_fields"] > 0
    assert result["fields"] + result["unreadable_fields"] == 12 * embed.FIELDS


def test_embedding_shards_cover_the_roster_and_resume(slides):
    out = slides.root / "out"
    calls = []

    def factory(device):
        calls.append(device)
        return tiny_vit()

    def run(shard, workers=0):
        return embed.run(
            slides.config, shard, out, slides.root / "scratch",
            workers=workers, device="cpu", module_factory=factory,
        )  # fmt: skip

    first = run(0)
    assert first["embedded_this_run"] == first["slide_count"] == 12
    assert first["nuclei_per_field_quantiles"][1] > 3
    assert SLIDE_PREFIX not in json.dumps(first)
    second = run(1, workers=2)
    assert second["slide_count"] == 12
    files, _ = nucleus_fit.load_files(out, slides.dev)
    data = nucleus_fit.read_slide(out, files[slides.dev.ids[0]])
    assert data["means"].shape == (4, 8) and data["nuclei"].shape == (20, 8)
    assert len(list((out / "qc").iterdir())) == 12
    # A restart recomputes only what is missing, with an identical result.
    victim = out / files[slides.dev.ids[0]]["file"]
    victim.unlink()
    again = run(0)
    assert again["embedded_this_run"] == 1 and again["unreadable_fields"] == 0
    repeat = nucleus_fit.read_slide(out, nucleus_fit.load_files(out, slides.dev)[0][slides.dev.ids[0]])  # fmt: skip
    assert all(np.array_equal(data[key], repeat[key]) for key in data)


# ------------------------------------------------------------------ fit


def write_study(root, dev, phenotype, *, sparse=()):
    """Shard outputs in which only one nuclear phenotype's shift carries signal."""
    rng = np.random.default_rng(3)
    width = dev.features.shape[1]
    centres = rng.normal(size=(4, width)) * 6
    for split in ("train", "val"):
        (root / split).mkdir(parents=True)
    slides = [{}, {}]
    for i, slide in enumerate(dev.ids):
        kind = rng.integers(4, size=120)
        nuclei = centres[kind] + rng.normal(size=(120, width))
        nuclei[kind == 0, 0] += 3 * phenotype[i]
        nuclei[kind == 1, 0] -= 3 * phenotype[i]  # the mean hides the change
        rows = rng.normal(size=(10 if i in sparse else 120, 7))
        split = "train" if i in dev.train else "val"
        path = root / split / f"{slide}.npz"
        np.savez(
            path,
            means=rng.normal(size=(4, width)).astype(np.float32),
            nuclei=nuclei.astype(np.float16)[: len(rows)],
            morphometry=rows.astype(np.float32),
            fields=4,
        )
        entry = {"file": f"{split}/{path.name}", "sha256": file_digest(path)}
        slides[i % 2][str(slide)] = entry
    for shard, part in enumerate(slides):
        write_json(
            root / f"shard{shard}.private.json",
            {"experiment": "E662", "shard": shard, "slides": part},
        )
    return {"nuclei": {"directory": str(root)}}


@pytest.fixture
def fit_study(tmp_path, monkeypatch):
    phenotype = np.random.default_rng(9).choice([-1.0, 1.0], size=250)
    dev = development(train=200, val=50, extra=0.25 * phenotype)
    monkeypatch.setattr(nucleus_fit, "load_development", lambda config: dev)
    return dev, phenotype, tmp_path


def test_nucleus_prototypes_recover_a_phenotype_that_slide_means_hide(fit_study):
    dev, phenotype, root = fit_study
    config = write_study(root / "in", dev, phenotype, sparse=(3, 210))
    result = nucleus_fit.run(config, root / "out")
    train = result["cohorts"]["grouped_oof_1428"]
    assert train["blend_vs_e563"]["nucleus_panther"]["go"]
    assert train["primary_vs_magnification_control"]["go"]
    # Arms made of noise stay close to the baseline.
    for arm in ("cls", "patch", "nuclear", "background", "morphometry"):
        assert not train["blend_vs_e563"][arm]["go"]
    assert result["slides_below_min_nuclei"] == 2
    assert SLIDE_PREFIX not in (root / "out" / "aggregate.json").read_text()
    with np.load(root / "out" / "predictions.private.npz") as data:
        scores = data["blend__nucleus_panther__validation_304"]
    assert np.isfinite(scores[dev.val]).all() and np.isnan(scores[dev.train]).all()
    with pytest.raises(ValueError, match="already finished"):
        nucleus_fit.run(config, root / "out")


def test_zero_weight_is_exactly_the_e563_ridge(monkeypatch):
    dev = development()
    monkeypatch.setattr(nucleus_fit, "WEIGHTS", (0.0,))
    noise = nucleus_fit.linear(np.random.default_rng(0).normal(size=(100, 5)))
    base = nucleus_fit.linear(dev.features)
    for cohort, fit, assess in nucleus_fit.partitions(dev):
        assert not set(dev.families[fit]) & set(dev.families[assess])
        blend, _, w = nucleus_fit.blended_scores(base, noise, dev, fit, assess)
        saved = dev.scores[cohort][assess if cohort == core.COHORTS[0] else assess - 80]
        assert w == 0 and np.allclose(blend, saved, atol=1e-10)


def test_bad_inputs_are_refused(fit_study):
    dev, phenotype, root = fit_study
    config = write_study(root / "in", dev, phenotype, sparse=range(20))
    with pytest.raises(ValueError, match="segmentation failed"):
        nucleus_fit.run(config, root / "out")
    files, _ = nucleus_fit.load_files(root / "in", dev)
    entry = files[dev.ids[0]]
    (root / "in" / entry["file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from its shard manifest"):
        nucleus_fit.read_slide(root / "in", entry)
    manifest = root / "in" / "shard1.private.json"
    broken = json.loads(manifest.read_text())
    broken["slides"].popitem()
    manifest.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="do not match the development roster"):
        nucleus_fit.load_files(root / "in", dev)


def test_embed_and_fit_agree_on_the_file_layout():
    assert embed.SHARDS == nucleus_fit.SHARDS and embed.MEANS == nucleus_fit.MEANS
    assert set(embed.selection.SPLITS) == {"train", "val"}


# ------------------------------------------------------------------ jobs and card


def test_committed_manifests_are_current_and_follow_the_rules(tmp_path):
    jobs = []
    for path, render in STAGES.items():
        items = json.loads((ROOT / path).read_text())["items"]
        assert items == render(), "Re-run scripts.ml.render_e662_h1_nucleus_jobs"
        jobs += items
    *shards, fit = jobs
    assert len(shards) == embed.SHARDS
    for job in shards:
        check_remote_base(EMBED, check_job(job, gpu=True))
    check_isolated_import(FIT, check_job(fit, gpu=False), tmp_path)


def test_dataset_card_matches_the_producer():
    card = yaml.safe_load((ROOT / CARD).read_text())
    embed_stage, fit_stage = (render() for render in STAGES.values())
    prefix = "mammaprint.rationai.org/output-root"
    roots = {job["metadata"]["annotations"][prefix] for job in embed_stage}
    assert roots == {card["artifact_root"]}
    assert card["producer"]["jobs"] == [job["metadata"]["name"] for job in embed_stage]
    assert card["uris"] == {s: f"{card['artifact_root']}/{s}" for s in ("train", "val")}
    config = json.loads(payload_files(fit_stage[0])[CONFIG_NAME])
    assert config["nuclei"]["card"] == CARD
    assert config["nuclei"]["directory"].endswith(card["artifact_root"].split("/")[-1])
    assert all(name in card["arrays"]["morphometry"] for name in embed.MORPHOMETRY)
