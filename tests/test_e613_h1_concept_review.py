"""Synthetic tests for the E613 contributions, dictionary, packet and analysis.

Nothing here reads real slides, embeddings or labels.
"""

import csv
import io
import json
import tarfile
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from scipy.stats import chi2, false_discovery_control

from scripts.ml import analyze_e613_concept_ratings as analysis
from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.ml import run_e613_h1_concept_contributions as worker
from scripts.ml import run_e613_h1_concept_review_packet as packet
from scripts.ml.render_e613_h1_concept_contributions_job import (
    JOB as CONTRIBUTIONS_JOB,
)
from scripts.ml.render_e613_h1_concept_contributions_job import MANIFEST as MANIFEST_A
from scripts.ml.render_e613_h1_concept_contributions_job import render as render_a
from scripts.ml.render_e613_h1_concept_review_packet_job import JOB as PACKET_JOB
from scripts.ml.render_e613_h1_concept_review_packet_job import MANIFEST as MANIFEST_B
from scripts.ml.render_e613_h1_concept_review_packet_job import (
    VERIFIED_CONTRIBUTIONS_MANIFEST_SHA256,
)
from scripts.ml.render_e613_h1_concept_review_packet_job import render as render_b
from scripts.ml.render_magnification_mask_screen_jobs import ROOT


WIDTH = 4


def synthetic(n_families=60, per_family=2, seed=0):
    rng = np.random.default_rng(seed)
    families = np.repeat([f"fam{i:03d}" for i in range(n_families)], per_family)
    folds = np.repeat(np.arange(n_families) % 5 + 1, per_family)
    target = np.clip(rng.normal(0.0, 0.35, size=len(families)), -0.9, 0.9)
    return families, folds, target


def bags(target, seed=1, low=5, high=13):
    """Tile coordinates and vectors whose mean tracks the target."""
    rng = np.random.default_rng(seed)
    result = []
    for t in target:
        n = int(rng.integers(low, high))
        cells = rng.choice(4096, size=n, replace=False)
        xy = np.column_stack((cells % 64, cells // 64)).astype(np.int64) * e563.STRIDE
        vectors = rng.normal(size=(n, WIDTH)) + np.array([t / 0.3, -t, 0.5, 0.0])
        result.append((xy, vectors.astype(np.float32)))
    return result


def table(xy, vectors):
    return pa.table(
        {
            "x": pa.array(xy[:, 0], pa.int64()),
            "y": pa.array(xy[:, 1], pa.int64()),
            "embedding": pa.array(list(vectors), pa.list_(pa.float32())),
        }
    )


def means(slide_bags):
    out = []
    for xy, vectors in slide_bags:
        total = vectors.sum(axis=0, dtype=np.float64)
        out.append(total / len(xy))
    return np.array(out)


# ------------------------------------------------------------------ contributions


def test_tile_contributions_sum_to_the_slide_score_exactly(monkeypatch):
    monkeypatch.setattr(worker, "WIDTH", WIDTH)
    families, folds, target = synthetic()
    slide_bags = bags(target)
    mean64 = means(slide_bags)
    features = mean64.astype(np.float32)
    train, val = np.arange(100), np.arange(100, 120)
    heads, owner, scores, deltas = worker.partition_heads(
        features, target, families, folds, train, val
    )
    # The affine heads replay E563's own grouped OOF and validation code path.
    replay = e563.score_cohorts(features, target, families, folds, train, val)
    for cohort in e563.COHORTS:
        assert np.max(np.abs(scores[cohort] - replay[cohort])) <= e563.TOL
    assert max(deltas.values()) <= e563.TOL
    assert len(heads) == 6 and set(owner[train]) == set(range(5))
    assert set(owner[val]) == {5}
    centroids = np.random.default_rng(2).normal(size=(3, WIDTH))
    dual = np.concatenate((scores["grouped_oof_1428"], scores["validation_304"]))
    for row, (xy, vectors) in enumerate(slide_bags):
        head = heads[owner[row]]
        tiles, summary = worker.explain_slide(xy, vectors, mean64[row], head, centroids)
        total = tiles.contributions.sum() + head.intercept
        # Exact decomposition of the head on the slide mean.
        assert abs(total - head.score(mean64[row])) <= 1e-12
        assert summary["decomposition_delta"] <= 1e-12
        # E563 scored the float32 mean; the gap is float32 pooling only.
        assert abs(head.score(features[row]) - dual[row]) <= e563.TOL
        assert abs(total - dual[row]) <= worker.FLOAT32_POOLING_TOL
        assert np.allclose(tiles.contributions * len(xy), tiles.effects)
        assert summary["counts"].sum() == len(xy)
        # Contributions do not depend on the stored row order.
        order = np.random.default_rng(row).permutation(len(xy))
        again, _ = worker.explain_slide(
            xy[order], vectors[order], mean64[row], head, centroids
        )
        np.testing.assert_array_equal(again.xy, tiles.xy)
        np.testing.assert_allclose(again.contributions, tiles.contributions, atol=1e-15)


def test_bag_reader_matches_the_e563_slide_mean(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "WIDTH", WIDTH)
    ((xy, vectors),) = bags([0.2], low=600, high=601)
    path = tmp_path / "bag.parquet"
    pq.write_table(table(xy, vectors), path, row_group_size=100)
    read_xy, read_vectors, mean64 = worker.read_bag(path)
    _, e563_mean = e563.bag_mean(path, WIDTH)
    np.testing.assert_array_equal(mean64.astype(np.float32), e563_mean)
    np.testing.assert_array_equal(read_vectors, vectors)
    np.testing.assert_array_equal(read_xy, xy)


def test_cluster_drop_equals_rescoring_the_reduced_bag():
    rng = np.random.default_rng(4)
    head = worker.Head("fold_1", rng.normal(size=WIDTH), rng.normal(size=WIDTH), 0.1)
    centroids = rng.normal(size=(3, WIDTH))
    slide_bags = bags([0.4, -0.3, 0.0], seed=5)
    rows = []
    for xy, vectors in slide_bags:
        _, summary = worker.explain_slide(
            xy, vectors, vectors.astype(np.float64).mean(axis=0), head, centroids
        )
        rows.append(summary)
    stack = {k: np.array([r[k] for r in rows]) for k in ("counts", "effect_sums")}
    tiles = np.array([r["tiles"] for r in rows], dtype=np.float64)
    base = np.array([r["full_score_float64"] for r in rows])
    intercepts = np.full(3, head.intercept)
    dropped, empty = worker.drop_scores(
        base,
        intercepts,
        stack["effect_sums"].sum(axis=1),
        tiles,
        stack["effect_sums"],
        stack["counts"],
    )
    for s, (_, vectors) in enumerate(slide_bags):
        labels = worker.assign(vectors, centroids)
        for k in range(3):
            kept = vectors[labels != k].astype(np.float64)
            expected = head.score(kept.mean(axis=0)) if len(kept) else head.intercept
            assert empty[s, k] == (len(kept) == 0)
            assert abs(dropped[s, k] - expected) <= 1e-12


# ------------------------------------------------------------------ dictionary


def test_dictionary_sampling_and_assignment_are_deterministic():
    rng = np.random.default_rng(7)
    sample = np.concatenate(
        [rng.normal(loc, 0.3, size=(200, WIDTH)) for loc in (-2.0, 0.0, 2.5)]
    ).astype(np.float32)
    first, receipt = worker.fit_dictionary(sample, clusters=3, threads=1)
    again, receipt_again = worker.fit_dictionary(sample, clusters=3, threads=1)
    np.testing.assert_array_equal(first, again)
    assert receipt == receipt_again
    assert receipt["sample_tiles_per_cluster"] == sorted(
        receipt["sample_tiles_per_cluster"], reverse=True
    )
    labels = worker.assign(sample, first)
    brute = np.argmin(((sample[:, None, :] - first[None]) ** 2).sum(axis=2), axis=1)
    np.testing.assert_array_equal(labels, brute)
    # Tile and slide samples depend on coordinates and identifiers, not on order.
    xy = np.column_stack((np.arange(40) * 224, np.zeros(40, dtype=np.int64)))
    order = rng.permutation(40)
    picked = worker.sample_rows("slide-a", xy, limit=10)
    shuffled = worker.sample_rows("slide-a", xy[order], limit=10)
    np.testing.assert_array_equal(xy[picked], xy[order][shuffled])
    assert worker.sample_rows("slide-b", xy, limit=10).tolist() != picked.tolist()
    ids = [f"s{i:03d}" for i in range(30)]
    assert worker.dictionary_slides(ids, 8) == worker.dictionary_slides(ids[::-1], 8)
    assert len(worker.dictionary_slides(ids, 8)) == 8


# ------------------------------------------------------------------ selection


def selection_fixture(n=160, seed=11):
    rng = np.random.default_rng(seed)
    ids = np.array([f"private-slide-{i:03d}" for i in range(n)])
    families = np.array([f"fam{i // 2 if i < 20 else i}" for i in range(n)])
    scores = rng.normal(0, 0.3, size=n)
    target = scores + rng.normal(0, 0.2, size=n)
    target[:6] = -0.5
    scores[:6] = np.abs(scores[:6]) + 0.01  # strong high-risk misses
    tiles = {}
    for slide in ids:
        m = int(rng.integers(120, 160))
        cells = rng.choice(400, size=m, replace=False)
        xy = np.column_stack((cells % 20, cells // 20)).astype(np.int64) * 224
        xy = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
        effects = rng.normal(size=m)
        tiles[str(slide)] = packet.SlideTiles(
            xy,
            rng.integers(0, 5, size=m),
            effects,
            effects / m,
            worker.top_ranks(xy, effects).astype(np.int64),
        )
    return ids, scores, target, families, tiles


def test_review_selection_is_deterministic_and_stratified():
    ids, scores, target, families, tiles = selection_fixture()
    chosen = packet.select_slides(ids, scores, target, families)
    misses = set(np.flatnonzero((target <= -0.30) & (scores >= 0)).tolist())
    assert set(chosen[packet.MISS]) == misses
    assert len(chosen[packet.HIGH]) == len(chosen[packet.LOW]) == 50
    assert not misses & set(chosen[packet.LOW])
    extremes = chosen[packet.HIGH] + chosen[packet.LOW]
    assert len({families[r] for r in extremes}) == len(extremes)
    assert not {families[r] for r in extremes} & {families[r] for r in misses}
    assert max(scores[chosen[packet.HIGH]]) < 0 < min(scores[chosen[packet.LOW]])

    selection = packet.build_selection(ids, scores, target, families, tiles, 5)
    again = packet.build_selection(ids, scores, target, families, tiles, 5)
    assert json.dumps(selection, sort_keys=True) == json.dumps(again, sort_keys=True)
    # Reordering the stored tiles of every slide gives the same panels.
    shuffled = {}
    for slide, t in tiles.items():
        order = np.random.default_rng(len(slide)).permutation(len(t.xy))
        shuffled[slide] = packet.SlideTiles(
            t.xy[order],
            t.clusters[order],
            t.effects[order],
            t.contributions[order],
            t.top_rank[order],
        )
    moved = packet.build_selection(ids, scores, target, families, shuffled, 5)
    assert json.dumps(moved, sort_keys=True) == json.dumps(selection, sort_keys=True)

    panels = selection["panels"]
    by_slide = {}
    for panel in panels:
        by_slide.setdefault(panel["slide_id"], []).append(panel)
        assert panel["slide_id"] not in panel["code"] and len(panel["tiles"]) <= 4
        if panel["role"] == packet.CONTROL:
            continue
        t = tiles[panel["slide_id"]]
        rows = np.flatnonzero((t.top_rank >= 0) & (t.clusters == panel["cluster"]))
        ordered = rows[
            np.lexsort((t.xy[rows, 1], t.xy[rows, 0], -np.abs(t.effects[rows])))
        ]
        strata = np.array_split(ordered, min(4, len(ordered)))
        shown = {(tile["x"], tile["y"]) for tile in panel["tiles"]}
        assert len(shown) == len(strata)
        for stratum in strata:  # exactly one shown tile per contribution stratum
            assert sum((int(x), int(y)) in shown for x, y in t.xy[stratum]) == 1
        sign = -1 if panel["role"] == packet.HIGH else 1
        assert sign * panel["cluster_top_contribution"] > 0
    for members in by_slide.values():
        controls = [p for p in members if p["role"] == packet.CONTROL]
        directional = [p for p in members if p["role"] != packet.CONTROL]
        assert len(directional) <= 2
        # Every predicted-high or predicted-low slide with a panel has one control.
        extreme = directional[0]["role"] in (packet.HIGH, packet.LOW)
        assert len(controls) == int(extreme)
        if controls:
            first = next(p for p in directional if p["panel_rank"] == 1)
            assert len(controls[0]["tiles"]) == len(first["tiles"])
            shown = {(t["x"], t["y"]) for p in directional for t in p["tiles"]}
            assert not shown & {(t["x"], t["y"]) for t in controls[0]["tiles"]}
    summary = packet.selection_summary(selection)
    extremes_with_panels = sum(
        any(p["role"] in (packet.HIGH, packet.LOW) for p in members)
        for members in by_slide.values()
    )
    assert 90 <= summary["roles"][packet.CONTROL]["panels"] == extremes_with_panels
    for role in packet.ROLES:
        count = summary["roles"][role]["panels"]
        assert summary["roles"][role]["second_reader_panels"] == round(0.2 * count)
    assert "private-slide" not in json.dumps(summary)


# ------------------------------------------------------------------ statistics


def test_benjamini_hochberg_and_chi_square_match_references():
    q = analysis.benjamini_hochberg([0.01, 0.04, None, 0.03, 0.005])
    assert q[2] is None
    np.testing.assert_allclose([q[i] for i in (0, 1, 3, 4)], [0.02, 0.04, 0.04, 0.02])
    p = np.random.default_rng(3).uniform(size=40) ** 3
    np.testing.assert_allclose(
        analysis.benjamini_hochberg(p.tolist()), false_discovery_control(p), atol=1e-12
    )
    assert analysis.benjamini_hochberg([None, None]) == [None, None]
    result = analysis.chi_square([[10, 20, 0], [20, 10, 0]])
    assert result["dof"] == 1
    assert result["statistic"] == pytest.approx(4 * 25 / 15)
    assert result["p"] == pytest.approx(chi2.sf(4 * 25 / 15, 1))
    assert analysis.chi_square([[3, 0], [5, 0]]) is None
    assert analysis.cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert analysis.cohen_kappa(list("abab"), list("abba")) == pytest.approx(0.0)
    # Observed weighted disagreement 1/12, expected 5/12.
    assert analysis.cohen_kappa(
        ["1", "2", "3"], ["1", "3", "3"], ("1", "2", "3"), weighted=True
    ) == pytest.approx(0.8)


def rating(values=None):
    base = {
        name: allowed[-1] if name != "gradability" else "gradable"
        for name, allowed in packet.CONCEPTS.items()
    }
    base.update(values or {})
    return base


def test_ratings_analysis_finds_a_planted_enrichment(tmp_path):
    roles, first = {}, {}
    for i in range(120):
        role = packet.ROLES[i % 4]
        cluster = None if role == packet.CONTROL else i % 3
        code = f"P{i:04d}"
        roles[code] = {"role": role, "cluster": cluster, "second_reader": i % 5 == 0}
        grade = "3" if role == packet.HIGH else "1"
        tubules = "under_10pct" if role == packet.HIGH else "over_75pct"
        first[code] = rating(
            {
                "nuclear_atypia": grade,
                "tubule_formation": tubules,
                "mitoses_seen": "yes" if role == packet.HIGH else "no",
                "fat": "yes" if (i // 4) % 2 else "no",
            }
        )
    second = {c: dict(first[c]) for c, r in roles.items() if r["second_reader"]}
    contributions = {
        "cohorts": {
            "grouped_oof_1428": {
                "clusters": [
                    {
                        "cluster": k,
                        "cluster_drop": {
                            "mean_index_shift": {
                                analysis.DROP_GROUPS[0]: 0.01 * (1 if k == 0 else -1),
                                analysis.DROP_GROUPS[1]: -0.01,
                            }
                        },
                    }
                    for k in range(3)
                ]
            }
        }
    }
    result = analysis.analyze(
        roles, ("reader-a", first), ("reader-b", second), contributions
    )
    text = json.dumps(result, allow_nan=False)
    primary = {r["feature"]: r for r in result["primary"]["results"]}
    assert primary["nuclear_atypia"]["significant"]
    assert not primary["fat"]["significant"]
    assert result["positive_control"]["all_retrieved"]
    assert result["second_reader"]["features"]["nuclear_atypia"]["kappa"] == 1.0
    found = {(c["cluster"], c["feature"]) for c in result["candidate_concepts"]}
    assert (0, "nuclear_atypia") in found
    assert all(cluster == 0 for cluster, _ in found)
    assert result["panels"]["gradable_by_role"][packet.HIGH] == 30
    assert "reader-a" not in text

    # The CSV readers enforce the dictionary, full coverage and one reader.
    path = tmp_path / "sheet.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=packet.SHEET_FIELDS)
        writer.writeheader()
        for code, values in first.items():
            writer.writerow(
                {"panel_code": code, "reader_id": "reader-a", "note": "", **values}
            )
    reader, parsed = analysis.read_ratings(path, set(roles))
    assert reader == "reader-a" and parsed == first
    with pytest.raises(ValueError, match="cover"):
        analysis.read_ratings(path, set(roles) | {"PXXXX"})
    rows = path.read_text().replace("under_10pct", "few", 1)
    path.write_text(rows)
    with pytest.raises(ValueError, match="Invalid tubule_formation"):
        analysis.read_ratings(path, set(roles))


# ------------------------------------------------------------------ end to end


def write_e563_root(root, ids, target, families, folds, train, val, slide_bags):
    """A synthetic E563 output root built with E563's own scoring functions."""
    pooled = means(slide_bags).astype(np.float32)
    scores = e563.score_cohorts(pooled, target, families, folds, train, val)
    weights, bias, _, _ = e563.affine_head(pooled, target, train)
    root.mkdir()
    np.savez(root / "reference-head.npz", weights=weights, intercept=np.float64(bias))
    np.savez_compressed(
        root / "pooled-h1_residual90.private.npz",
        slide_ids=ids,
        counts=np.array([len(xy) for xy, _ in slide_bags]),
        features=pooled,
    )
    np.savez_compressed(
        root / "predictions.private.npz",
        train_ids=ids[train],
        val_ids=ids[val],
        **{f"h1_residual90__{name}": value for name, value in scores.items()},
    )
    artifacts = {p.name: worker.file_digest(p) for p in sorted(root.iterdir())}
    head_sha = artifacts["reference-head.npz"]
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "experiment": "E563",
                "head_sha256": head_sha,
                "roster_sha256": e563.ROSTER_SHA256,
                "artifacts": artifacts,
            }
        )
    )
    return scores, head_sha


class FakeSlide:
    level_downsamples = (1.0, 2.0)

    def __init__(self, path):
        self.path = path
        self.properties = {"openslide.mpp-x": "0.2425"}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read_region(self, location, level, size):
        return Image.new("RGBA", size, (200, 100, 150, 255))

    def read_tile(self, x, y, width, height, level):
        return np.full((height, width, 3), 220, dtype=np.uint8)


class CorruptSlide(FakeSlide):
    """Level 0 and the recorded-level context fail to decode, as in a damaged TIFF."""

    level_downsamples = (1.0, 2.0, 4.0)

    def read_region(self, location, level, size):
        raise packet.read_errors()[0]("ZIPDecode: Decoding error")

    def read_tile(self, x, y, width, height, level):
        if level == 1 and width > 16:
            raise packet.read_errors()[0]("ZIPDecode: Decoding error")
        return np.full((height, width, 3), 180 + level, dtype=np.uint8)


def test_undecodable_blocks_fall_back_to_recorded_reads():
    hires, context, scale = packet.render_tile(CorruptSlide("x"), 32, 32, 1, 16)
    assert hires.size == (16, 16)
    assert np.asarray(hires)[0, 0, 0] == 181  # the recorded level the encoder saw
    assert context.size == (48, 48)
    assert scale["hires_source"] == "recorded_level"
    assert scale["context_source"] == "next_coarser_level"
    assert scale["hires_um_per_px"] == pytest.approx(0.2425 * 2.0)
    assert scale["context_um_per_px"] == pytest.approx(0.2425 * 2.0)
    _, _, clean = packet.render_tile(FakeSlide("x"), 32, 32, 1, 16)
    assert clean["hires_source"] == "level_0"
    assert clean["context_source"] == "recorded_level"


class StickySlide(CorruptSlide):
    """Like OpenSlide, a handle fails every call after its first decoding error."""

    opened = 0

    def __init__(self, path):
        super().__init__(path)
        type(self).opened += 1
        self.broken = False

    def read_region(self, location, level, size):
        self.broken = True
        return super().read_region(location, level, size)

    def read_tile(self, x, y, width, height, level):
        if self.broken:
            raise packet.read_errors()[0]("TIFFRGBAImageGet failed")
        try:
            return super().read_tile(x, y, width, height, level)
        except packet.read_errors():
            self.broken = True
            raise


def test_fallback_reads_reopen_a_handle_left_broken_by_a_decoding_error():
    with pytest.raises(packet.read_errors()[0]):
        packet.render_tile(StickySlide("x"), 32, 32, 1, 16)
    StickySlide.opened = 0
    with packet.FreshReader("x", StickySlide) as reader:
        for _ in range(2):
            hires, context, scale = packet.render_tile(reader, 32, 32, 1, 16)
            assert np.asarray(hires)[0, 0, 0] == 181
            assert context.size == (48, 48)
            assert scale["hires_source"] == "recorded_level"
            assert scale["context_source"] == "next_coarser_level"
    assert reader.reopens == 4 and StickySlide.opened == 5


def test_pipeline_end_to_end_on_synthetic_slides(tmp_path, monkeypatch):
    families, folds, target = synthetic(n_families=90, per_family=2, seed=8)
    n = len(families)  # 180 slides: 150 train, 30 validation
    ids = np.array([f"private-slide-{i:03d}" for i in range(n)])
    splits = np.array(["train"] * 150 + ["val"] * 30)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    slide_bags = bags(target, seed=9)
    roster = {
        s: {"split": sp, "record_num": f, "fold": int(k) if sp == "train" else 0}
        for s, sp, f, k in zip(ids, splits, families, folds, strict=True)
    }
    members = {
        s: SimpleNamespace(split=sp, record_num=f, target=float(t))
        for s, sp, f, t in zip(ids, splits, families, target, strict=True)
    }
    folds = np.where(splits == "train", folds, 0)
    for scope in ("train", "val"):
        (tmp_path / "bags" / scope).mkdir(parents=True)
    for slide, split, (xy, vectors) in zip(ids, splits, slide_bags, strict=True):
        pq.write_table(
            table(xy, vectors), tmp_path / "bags" / split / f"{slide}.parquet"
        )
    root = tmp_path / "e563"
    scores, head_sha = write_e563_root(
        root, ids, target, families, folds, train, val, slide_bags
    )
    spec = {
        "width": WIDTH,
        "uris": {s: str(tmp_path / "bags" / s) for s in ("train", "val")},
    }
    _, inventory = e563.open_archives(spec, roster)
    expected = {}
    for cohort, rows in zip(e563.COHORTS, (train, val), strict=True):
        metrics = e563.arm_metrics(target[rows], scores[cohort])
        draws = worker.stratified_record_draws(
            target[rows] >= 0, families[rows], 20, e563.SEED
        )
        expected[cohort] = {k: metrics[k] for k in worker.METRICS}
        expected[cohort]["bootstrap_draw_sha256"] = e563.draw_digest(draws)
    config = {
        "reference_roster": {"path": "roster", "sha256": e563.ROSTER_SHA256},
        "data_mapping": {"path": "mapping", "sha256": worker.MAPPING_SHA256},
        "archive": {"uris": spec["uris"], "inventory": inventory},
        "e563": {
            "root": str(root),
            "manifest_sha256": worker.file_digest(root / "manifest.json"),
            "head_sha256": head_sha,
        },
        "expected": expected,
        "residual_tiles": {
            s: int(sum(len(slide_bags[i][0]) for i in rows))
            for s, rows in (("train", train), ("val", val))
        },
        "residual_coordinates": {"train": "0" * 64, "val": "0" * 64},
    }
    for name, value in {
        "WIDTH": WIDTH,
        "SPLIT_COUNTS": {"train": 150, "val": 30},
        "DRAWS": 20,
        "CLUSTERS": 4,
        "DICTIONARY_SLIDES": 40,
        "DICTIONARY_TILES": 6,
        "load_reference_roster": lambda config: roster,
        "load_membership": lambda path, labels: members,
        "check_file": lambda spec: spec["path"],
        "canonical_family": lambda record: record,
        "refuse_unpublished": lambda arms: None,
    }.items():
        monkeypatch.setattr(worker, name, value)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "out" / CONTRIBUTIONS_JOB
    out.parent.mkdir()
    aggregate = worker.run(config, out, scratch, threads=1)
    text = json.dumps(aggregate, allow_nan=False)
    assert "private-slide" not in text
    checks = aggregate["contribution_checks"]
    assert (
        checks["decomposition"] <= 1e-12 and checks["head_on_stored_mean"] <= e563.TOL
    )
    assert checks["contributions_vs_e563_score"] <= worker.FLOAT32_POOLING_TOL
    assert aggregate["dictionary"]["clusters"] == 4
    oof = aggregate["cohorts"]["grouped_oof_1428"]["clusters"]
    assert len(oof) == 4
    assert sum(c["tiles"] for c in oof) == config["residual_tiles"]["train"]
    assert sum(c["share_of_absolute_contribution"] for c in oof) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="new output"):
        worker.run(config, out, scratch, threads=1)
    # The stored per-tile contributions reproduce every slide's E563 score.
    tiles = pq.read_table(out / "tile-contributions.private.parquet").to_pandas()
    slides = pq.read_table(out / "slide-scores.private.parquet").to_pandas()
    totals = tiles.groupby(tiles["slide_id"].astype(str))["contribution"].sum()
    rebuilt = totals[slides["slide_id"]].to_numpy() + slides["intercept"].to_numpy()
    assert np.max(np.abs(rebuilt - slides["e563_score"].to_numpy())) <= 1e-5
    assert set(tiles["split"].astype(str)) == {"train", "val"}

    # Packet: freeze the selection, render blinded crops with a fake WSI reader.
    for name, value in {"PREDICTED_SLIDES": 10}.items():
        monkeypatch.setattr(packet, name, value)
    misses = int(((target[train] <= -0.30) & (scores["grouped_oof_1428"] >= 0)).sum())
    wsi_root = packet.WSI_ROOTS[0]
    manifest = {
        "level": 1,
        "slides": [
            {
                "slide_id": str(s),
                "split": sp,
                "path": str(wsi_root / f"{s}.mrxs"),
                "level": 1,
                "tile_extent_x": 224,
                "tile_extent_y": 224,
            }
            for s, sp in zip(ids, splits, strict=True)
        ],
    }
    archive = tmp_path / "frozen.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for slide, (xy, _) in zip(ids, slide_bags, strict=True):
            buffer = io.BytesIO()
            pq.write_table(pa.table({"x": xy[:, 0], "y": xy[:, 1]}), buffer)
            info = tarfile.TarInfo(f"selection/tiles/{slide}.parquet")
            info.size = buffer.getbuffer().nbytes
            buffer.seek(0)
            bundle.addfile(info, buffer)
    packet_config = {
        "contributions_root": str(out),
        "contributions_manifest_sha256": aggregate["manifest_sha256"],
        "expected_strong_high_risk_misses": misses,
    }
    packet_out = tmp_path / "out" / PACKET_JOB
    result = packet.run(
        packet_config,
        packet_out,
        scratch,
        fetch=lambda scratch: (manifest, archive),
        opener=FakeSlide,
    )
    assert "private-slide" not in json.dumps(result)
    assert result["selection"]["slides"][packet.MISS] == misses
    blinded = packet_out / "packet"
    for path in blinded.rglob("*"):
        if path.is_file() and path.suffix != ".png":
            assert "private-slide" not in path.read_text()
        assert "private-slide" not in str(path.relative_to(packet_out))
    images = sorted(blinded.rglob("*.png"))
    assert len(images) == 2 * result["packet"]["tiles"]
    with Image.open(next(p for p in images if p.name.endswith("-hires.png"))) as image:
        assert image.size == (448, 448)
    with Image.open(
        next(p for p in images if p.name.endswith("-context.png"))
    ) as image:
        assert image.size == (672, 672)
    key = (packet_out / "custody" / "panel-key.private.csv").read_text()
    assert "private-slide" in key
    with pytest.raises(ValueError, match="Pin the verified"):
        packet.run(
            packet_config | {"contributions_manifest_sha256": "<pending>"},
            tmp_path / "out" / "other",
            scratch,
        )

    # Analysis of a synthetic completed sheet over the real role table.
    roles = analysis.read_roles(packet_out / "custody" / "panel-roles.csv")
    sheet = list(csv.DictReader((blinded / "rating-sheet-reader-1.csv").open()))
    assert [row["panel_code"] for row in sheet] == sorted(roles)
    ratings = {code: rating() for code in roles}
    summary = analysis.analyze(roles, ("reader-a", ratings), None, aggregate)
    assert summary["panels"]["rated"] == len(roles)
    json.dumps(summary, allow_nan=False)


# ------------------------------------------------------------------ manifests


@pytest.mark.parametrize(
    ("render", "manifest", "job"),
    (
        (render_a, MANIFEST_A, CONTRIBUTIONS_JOB),
        (
            lambda: render_b(VERIFIED_CONTRIBUTIONS_MANIFEST_SHA256),
            MANIFEST_B,
            PACKET_JOB,
        ),
    ),
)
def test_offline_manifests_are_reproducible_and_follow_the_cluster_rules(
    render, manifest, job
):
    rendered = render()
    assert (ROOT / manifest).read_text() == json.dumps(rendered, indent=2) + "\n"
    assert rendered["metadata"]["name"] == job
    assert rendered["metadata"]["namespace"] == "rationai-jobs-ns"
    text = json.dumps(rendered)
    assert "activeDeadlineSeconds" not in text
    assert "ephemeral-storage" not in text and "sizeLimit" not in text
    pod = rendered["spec"]["template"]["spec"]
    scratch = next(v for v in pod["volumes"] if v["name"] == "scratch")
    assert scratch["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["resources"]["requests"] == container["resources"]["limits"]
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    writable = [m for m in mounts.values() if not m.get("readOnly")]
    assert {m["mountPath"] for m in writable} == {"/fit-output", "/scratch"}
    assert "embeddings_test" not in text


def test_packet_manifest_is_a_draft_until_the_contributions_are_pinned():
    draft = render_b()
    assert (
        draft["metadata"]["annotations"][
            "mammaprint.rationai.org/contributions-manifest-pinned"
        ]
        == "false"
    )
    pinned = render_b("a" * 64)
    assert (
        pinned["metadata"]["annotations"][
            "mammaprint.rationai.org/contributions-manifest-pinned"
        ]
        == "true"
    )
    with pytest.raises(ValueError):
        render_b("not-a-digest")
