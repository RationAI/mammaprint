"""E633-1: E633 prototype maps with a direction label that can point both ways.

E633 called a prototype "high_risk" when its mean contribution was lower in
high-risk than in low-risk slides. A contribution already contains the fitted
weight and is centred on the training mean. A ridge fitted to the same slides
tends to give every block a lower contribution in high-risk slides, whether more
of the prototype raises or lowers the index, so that gap measures how strongly a
block separates the groups. All 24 prototypes came out "high_risk", and the
"top-3 Low-Risk" layers showed the three weakest ones.

Here the reference is the slide without the prototype. The presence effect

    w_pi[c] * pi[c] + <w_shift[c], shift[c]>

is the exact change in the predicted index when the prototype's block goes from
absent (all zeros) to the slide's values and the other inputs stay fixed. It
equals E633's contribution plus the constant that centring removed. A prototype
is low_risk if the 95% family-bootstrap interval of its mean presence effect
lies above 0, high_risk if it lies below 0, and has no clear direction
otherwise. Each draw refits the ridge and keeps the dictionary fixed.

The direction describes this linear model, not biology. In a real slide other
tiles would take the place of an absent prototype.

``run`` follows E633's ``run`` line by line except for the label, the comparison
with the E633 dictionary and slides, and the summary fields. That comparison is
only reported: k-means adds the partial sums of its threads in the order in which
they finish, so a prototype fit is not exactly repeatable. The labels, maps and
gallery all come from the fit made here.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from ml.explainability.tile_removal_viewer import SlideGeometry, tile_rectangles
from preprocessing.slide_statistics import _matrix, _staged_file
from scripts.ml.e595_ridge_core import (
    ALPHA,
    BLOCK_ROWS,
    POOL_WORKERS,
    TOL,
    WIDTH,
    arm_metrics,
    check_embedding_schema,
    cohort_draws,
    cross_validation,
    draw_digest,
    dual_predictions,
    open_archives,
    refuse_unpublished,
)
from scripts.ml.panther_core import (
    PCA_DIM,
    PROTO_SEED,
    SAMPLE_PER_SLIDE,
    PrototypeModel,
    fit_prototype_models,
    load_dev_cohort,
    panther_blocks,
    sample_slide_mean_and_tiles,
)
from scripts.ml.run_e633_h1_panther_xopat_maps import (
    ARTIFACT_ROOT,
    CM5_SELECTION_RUN,
    DEFAULT_XOPAT_URL,
    HIGH_RISK_COLORS,
    LOW_RISK_COLORS,
    NOMINAL_L1_MPP,
    PROTO_C,
    TOP_PROTOS_PER_SIGN,
    PrimalPantherHead,
    _load_verified_cm5_geometry,
    _record_stage,
    build_panther_xopat_url,
    decompose_slide_contributions,
    normalize_signed_channel,
    recover_primal_panther_head,
    select_gallery_slides,
    tile_prototype_attributions,
    write_value_overlay,
)


EXPERIMENT = "E633-1"
E633_REPORT = f"{ARTIFACT_ROOT}/report/panther_c24_xopat_report.html"
# The same fit moved the OOF AUROC by 2e-6 between nodes (E621 and E632).
E621_OOF_TOL = 1e-5
PROTOTYPE_TOL = 1e-4
DIRECTION_DEFINITION = (
    "Presence effect: exact change in the predicted index when a prototype's "
    "abundance and shift go from zero to the slide's values, other inputs fixed. "
    "low_risk or high_risk if the 95% family-bootstrap interval of its mean over "
    "the training slides lies above or below 0, otherwise no_clear_direction. "
    "A property of this linear model, not of biology."
)


def presence_effects(
    head: PrimalPantherHead, pis: np.ndarray, shifts: np.ndarray
) -> np.ndarray:
    """Return (N, C) index changes relative to a slide without the prototype."""
    p = pis.astype(np.float64, copy=False)
    s = shifts.astype(np.float64, copy=False)
    return p * head.w_pi[None, :] + np.einsum("ncd,cd->nc", s, head.w_shift)


def resampled_presence(
    means: np.ndarray,
    pis: np.ndarray,
    shifts: np.ndarray,
    target: np.ndarray,
    draws: list[np.ndarray],
) -> np.ndarray:
    """Refit the ridge on each draw and return the (draws, C) mean presence effects."""
    m = means.astype(np.float64)
    p = pis.astype(np.float64)
    gram = m @ m.T + p @ p.T
    # Inner product of every slide's prototype block with the mean training block.
    profile = p * p.mean(axis=0)
    for c in range(p.shape[1]):
        s = shifts[:, c].astype(np.float64)
        gram += s @ s.T
        profile[:, c] += s @ s.mean(axis=0)
    out = np.empty((len(draws), p.shape[1]))
    for i, draw in enumerate(draws):
        _, coefficients, _, variance = dual_predictions(
            gram, target, draw, draw[:1], ALPHA
        )
        drawn = profile[draw]
        out[i] = (drawn - drawn.mean(axis=0)).T @ coefficients[:, 0] / variance
    return out


def describe_prototypes(
    contribs: np.ndarray, pis: np.ndarray, hr_mask: np.ndarray
) -> list[dict]:
    """Return the E633 statistics of every prototype, without a direction."""
    return [
        {
            "prototype": c,
            "mean_pi": float(pis[:, c].mean()),
            "mean_contrib": float(contribs[:, c].mean()),
            "sd_contrib": float(contribs[:, c].std()),
            "hr_minus_lr_contrib": float(
                contribs[hr_mask, c].mean() - contribs[~hr_mask, c].mean()
            ),
        }
        for c in range(contribs.shape[1])
    ]


def label_prototypes(
    rows: list[dict], effects: np.ndarray, resampled: np.ndarray
) -> list[dict]:
    """Add effect and direction, ordered from the strongest high-risk effect."""
    low, high = np.percentile(resampled, [2.5, 97.5], axis=0)
    labelled = []
    for row in rows:
        c = row["prototype"]
        direction = "no_clear_direction"
        if low[c] > 0.0:
            direction = "low_risk"
        elif high[c] < 0.0:
            direction = "high_risk"
        labelled.append(
            {
                **row,
                "presence_effect": float(effects[:, c].mean()),
                "presence_effect_ci": [float(low[c]), float(high[c])],
                "direction": direction,
            }
        )
    return sorted(labelled, key=lambda r: r["presence_effect"])


def top_prototypes(rows: list[dict], direction: str) -> list[int]:
    """Return at most TOP_PROTOS_PER_SIGN prototypes that have this direction."""
    qualified = [r for r in rows if r["direction"] == direction]
    qualified.sort(key=lambda r: -abs(r["presence_effect"]))
    return [r["prototype"] for r in qualified[:TOP_PROTOS_PER_SIGN]]


def e633_differences(
    expected: dict, rows: list[dict], e621_auroc: float
) -> dict[str, float]:
    """Largest difference from the E633 run for every replayed statistic."""
    recorded = {r["prototype"]: r for r in expected["prototype_ranking"]}
    if set(recorded) != {r["prototype"] for r in rows}:
        raise ValueError("Prototype indices differ from E633")
    diff = {
        key: max(abs(r[key] - recorded[r["prototype"]][key]) for r in rows)
        for key in ("mean_pi", "sd_contrib", "hr_minus_lr_contrib")
    }
    return diff | {"e621_oof_auroc": abs(e621_auroc - expected["e621_oof_auroc"])}


def same_dictionary(diff: dict[str, float]) -> bool:
    """Whether prototype numbers and statistics can be read as those of E633."""
    return (
        diff["e621_oof_auroc"] <= E621_OOF_TOL and max(diff.values()) <= PROTOTYPE_TOL
    )


def original_gallery(report: str) -> list[tuple[str, str, str]]:
    """Read (code, group, WSI path below /mnt) of every slide in the E633 report."""
    rows = re.findall(r'<tr><td>(S\d+)</td><td>(\w+)</td>.*?<a href="([^"]+)"', report)
    return [
        (
            code,
            group,
            json.loads(unquote(html.unescape(url).split("#", 1)[1]))["data"][0][
                "dataID"
            ],
        )
        for code, group, url in rows
    ]


def render_gallery_html(
    proto_rows: list[dict],
    gallery_entries: list[dict],
    run_id: str,
    experiment_id: str,
) -> str:
    """Render the E633 gallery with presence effects and the direction definition."""
    p_rows_html = "\n".join(
        f"<tr><td>P{r['prototype']:02d}</td>"
        f"<td>{r['mean_pi']:.4f}</td>"
        f"<td>{r['presence_effect']:+.5f}</td>"
        f"<td>[{r['presence_effect_ci'][0]:+.5f}, {r['presence_effect_ci'][1]:+.5f}]</td>"
        f"<td>{html.escape(r['direction'])}</td>"
        f"<td>{r['sd_contrib']:.5f}</td>"
        f"<td>{abs(r['hr_minus_lr_contrib']):.5f}</td></tr>"
        for r in proto_rows
    )
    g_rows_html = "\n".join(
        f"<tr><td>{html.escape(g['code'])}</td>"
        f"<td>{html.escape(g['group'])}</td>"
        f"<td>{g['assay_index']:+.3f}</td>"
        f"<td>{g['e563_oof']:+.3f}</td>"
        f"<td>{g['e621_oof']:+.3f}</td>"
        f"<td>{html.escape(g['top_prototypes'])}</td>"
        f'<td><a href="{html.escape(g["xopat_url"])}" target="_blank" rel="noopener">Open in xOpat</a></td></tr>'
        for g in gallery_entries
    )
    shown = "; ".join(
        f"{name}: {', '.join(f'P{c:02d}' for c in top_prototypes(proto_rows, key)) or 'none qualified'}"
        for name, key in (("high risk", "high_risk"), ("low risk", "low_risk"))
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>E633-1 PANTHER C=24 Prototype Direction Maps (xOpat Gallery)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #1b1f23; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0 32px; font-size: 13px; }}
  th, td {{ border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; }}
  th {{ background: #f6f8fa; }}
  a {{ color: #0969da; font-weight: 600; }}
</style>
</head>
<body>
<h1>E633-1: PANTHER C=24 Prototype Direction &amp; xOpat Spatial Gallery</h1>
<p>MLflow Experiment {html.escape(str(experiment_id))}, Run <code>{html.escape(run_id)}</code>.
Replaces the prototype directions of E633. The slides and the High-Risk (red) and Low-Risk (blue)
prototype-shift tile heatmaps are defined as in E633. The toggleable responsibility maps show up to
three prototypes per direction, and only prototypes that qualify. Shown here: {html.escape(shown)}.
The prototypes were refitted for this page, so their numbers may not match those in E633.</p>
<p>{html.escape(DIRECTION_DEFINITION)}</p>

<h2>Gallery Slides ({len(gallery_entries)} Training Slides, 1 per Family)</h2>
<table>
<thead><tr><th>Code</th><th>Group</th><th>Assay Index</th><th>E563 OOF</th><th>E621 OOF</th><th>Largest Contributions vs Training Mean</th><th>xOpat Viewer</th></tr></thead>
<tbody>
{g_rows_html}
</tbody>
</table>

<h2>Prototype Direction (C=24 Global Training Dictionary)</h2>
<p>Separation is the absolute contribution gap between true high-risk and low-risk slides. It says how
strongly a prototype's block separates the groups and carries no direction.</p>
<table>
<thead><tr><th>Prototype</th><th>Mean &pi;<sub>c</sub></th><th>Mean Presence Effect</th><th>95% CI</th><th>Direction</th><th>SD Contrib</th><th>Separation</th></tr></thead>
<tbody>
{p_rows_html}
</tbody>
</table>
</body>
</html>
"""


def run(config: dict, scratch: Path, output_dir: Path) -> dict:
    import mlflow
    from mlflow.artifacts import download_artifacts

    started = perf_counter()
    _record_stage(scratch, "startup")
    refuse_unpublished({"h1": config["archive"]})
    cohort = load_dev_cohort(config)
    _record_stage(scratch, "cohort_loaded")
    roster = cohort.roster
    ids = cohort.ids
    target = cohort.target
    families = cohort.families
    folds = cohort.folds
    train_idx = cohort.train_idx

    cv_splits = list(cross_validation(train_idx, folds, families, target))
    archives, receipts = open_archives(config["archive"], roster)
    if (
        receipts["train"]["inventory_sha256"]
        != config["archive"]["inventory"]["train"]["inventory_sha256"]
    ):
        raise ValueError("H1 residual90 train archive inventory SHA-256 mismatch")

    n_train = len(train_idx)
    train_ids = ids[train_idx]
    train_target = target[train_idx]
    train_families = families[train_idx]
    train_archive = archives["train"]
    stage_dir = scratch / "h1_train"
    stage_dir.mkdir(parents=True, exist_ok=True)

    means = np.empty((n_train, WIDTH), dtype=np.float32)
    samples: list[np.ndarray | None] = [None] * n_train

    def load_one(local_i: int) -> tuple[int, np.ndarray, np.ndarray]:
        slide = str(train_ids[local_i])
        info = train_archive.files[slide]
        with _staged_file(
            train_archive.uri,
            train_archive.directory,
            info["name"],
            info["bytes"],
            stage_dir,
        ) as path:
            m, s, _ = sample_slide_mean_and_tiles(path, slide, WIDTH, SAMPLE_PER_SLIDE)
        return local_i, m, s

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for local_i, m, s in pool.map(load_one, range(n_train)):
            means[local_i] = m
            samples[local_i] = s
    sample_list = [s for s in samples if s is not None]

    g_mean = means.astype(np.float64) @ means.astype(np.float64).T
    e563_oof = np.full(n_train, np.nan, dtype=np.float64)
    e621_oof = np.full(n_train, np.nan, dtype=np.float64)
    global_to_local = {int(g): i for i, g in enumerate(train_idx)}

    for _, fit_g, held_g in cv_splits:
        fit_l = np.array([global_to_local[int(g)] for g in fit_g], dtype=np.int64)
        held_l = np.array([global_to_local[int(g)] for g in held_g], dtype=np.int64)
        e563_oof[held_l] = dual_predictions(g_mean, train_target, fit_l, held_l, ALPHA)[
            0
        ][:, 0]

        fit_tiles = np.concatenate([sample_list[int(i)] for i in fit_l], axis=0)
        fold_model = fit_prototype_models(fit_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED)[
            PROTO_C
        ]
        pis = np.empty((n_train, PROTO_C), dtype=np.float32)
        shifts = np.empty((n_train, PROTO_C, WIDTH), dtype=np.float32)

        def enc_fold(
            local_i: int, model: PrototypeModel = fold_model
        ) -> tuple[int, np.ndarray, np.ndarray]:
            slide = str(train_ids[local_i])
            info = train_archive.files[slide]
            chunks = []
            with (
                _staged_file(
                    train_archive.uri,
                    train_archive.directory,
                    info["name"],
                    info["bytes"],
                    stage_dir,
                ) as path,
                pq.ParquetFile(path) as source,
            ):
                check_embedding_schema(source.schema_arrow, WIDTH)
                for batch in source.iter_batches(
                    batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
                ):
                    chunks.append(_matrix(batch["embedding"], WIDTH))
            blk = panther_blocks(
                np.concatenate(chunks, axis=0), model, include_sd=False
            )
            return local_i, blk["pi"], blk["shift"].reshape(PROTO_C, WIDTH)

        with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
            for local_i, pi, sh in pool.map(enc_fold, range(n_train)):
                pis[local_i] = pi
                shifts[local_i] = sh

        _, fold_pred = recover_primal_panther_head(
            means, pis, shifts, train_target, fit_l, held_l
        )
        e621_oof[held_l] = fold_pred

    e563_m = arm_metrics(train_target, e563_oof)
    e563_diff = {
        k: abs(float(e563_m[k]) - float(config["baseline"]["grouped_oof_1428"][k]))
        for k in ("auroc", "index_mae")
    }
    if max(e563_diff.values()) > TOL:
        raise ValueError(f"E563 replay failed: {e563_diff}")
    _record_stage(scratch, "oof_complete")

    # Global training C=24 dictionary + primal head for unified gallery prototype indices.
    all_tiles = np.concatenate(sample_list, axis=0)
    global_model = fit_prototype_models(all_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED)[
        PROTO_C
    ]
    g_pis = np.empty((n_train, PROTO_C), dtype=np.float32)
    g_shifts = np.empty((n_train, PROTO_C, WIDTH), dtype=np.float32)

    def enc_global(local_i: int) -> tuple[int, np.ndarray, np.ndarray]:
        slide = str(train_ids[local_i])
        info = train_archive.files[slide]
        chunks = []
        with (
            _staged_file(
                train_archive.uri,
                train_archive.directory,
                info["name"],
                info["bytes"],
                stage_dir,
            ) as path,
            pq.ParquetFile(path) as source,
        ):
            for batch in source.iter_batches(
                batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
            ):
                chunks.append(_matrix(batch["embedding"], WIDTH))
        blk = panther_blocks(
            np.concatenate(chunks, axis=0), global_model, include_sd=False
        )
        return local_i, blk["pi"], blk["shift"].reshape(PROTO_C, WIDTH)

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for local_i, pi, sh in pool.map(enc_global, range(n_train)):
            g_pis[local_i] = pi
            g_shifts[local_i] = sh

    all_idx = np.arange(n_train, dtype=np.int64)
    global_head, _ = recover_primal_panther_head(
        means, g_pis, g_shifts, train_target, all_idx, all_idx
    )
    _, proto_contribs = decompose_slide_contributions(
        global_head, means, g_pis, g_shifts
    )

    proto_stats = describe_prototypes(proto_contribs, g_pis, train_target < 0.0)
    e621_auroc = float(arm_metrics(train_target, e621_oof)["auroc"])
    effects = presence_effects(global_head, g_pis, g_shifts)
    draws = cohort_draws(train_target, train_families)
    full, *resampled = resampled_presence(
        means, g_pis, g_shifts, train_target, [all_idx, *draws]
    )
    if not np.allclose(full, effects.mean(axis=0), rtol=0.0, atol=1e-10):
        raise RuntimeError("Resampled presence effect disagreed with the primal head")
    proto_rows = label_prototypes(proto_stats, effects, np.array(resampled))
    e633_diff = e633_differences(config["e633"], proto_stats, e621_auroc)
    # Aggregates only, printed here so that a later rendering error loses nothing.
    print(
        json.dumps(
            {
                "e621_oof_auroc": e621_auroc,
                "e633_replay_max_abs_diff": e633_diff,
                "prototype_ranking": proto_rows,
            }
        ),
        flush=True,
    )
    top_hr_protos = top_prototypes(proto_rows, "high_risk")
    top_lr_protos = top_prototypes(proto_rows, "low_risk")
    _record_stage(scratch, "global_c24_complete")

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", "http://mlflow-s3.rationai-mlflow"
    )
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = str(config.get("mlflow_experiment_id", "3"))
    xopat_url = str(config.get("xopat_url", DEFAULT_XOPAT_URL))

    gallery = select_gallery_slides(
        train_ids, train_families, train_target, e563_oof, e621_oof
    )
    _record_stage(scratch, "cm5_geometry_fetch")
    geom_map = _load_verified_cm5_geometry(
        scratch / "cm5_selection", {g["slide_id"] for g in gallery}
    )
    _record_stage(scratch, "cm5_geometry_verified")
    report = download_artifacts(
        run_id=config["e633"]["mlflow_run_id"],
        artifact_path=E633_REPORT,
        dst_path=str(scratch / "e633_report"),
    )
    original = original_gallery(Path(report).read_text(encoding="utf-8"))
    shared_slides = {path for _, _, path in original} & {
        Path(geom_map[g["slide_id"]]["path"]).relative_to("/mnt").as_posix()
        for g in gallery
    }
    _record_stage(scratch, "e633_gallery_compared")

    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_root = output_dir / "overlays"
    overlays_root.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(
        experiment_id=experiment_id, run_name="E633-1-panther-c24-direction-maps"
    ) as active_run:
        _record_stage(scratch, "overlays_rendering")
        run_id = active_run.info.run_id
        mlflow.set_tags(
            {
                "experiment_code": EXPERIMENT,
                "parent_experiment": "E633",
                "proto_c": str(PROTO_C),
                "cm5_selection_run": CM5_SELECTION_RUN,
            }
        )
        gallery_entries = []
        for idx, g in enumerate(gallery, start=1):
            slide = g["slide_id"]
            code = f"S{idx:02d}"
            g_info = geom_map[slide]
            wsi = Path(g_info["path"])
            wsi_geom = SlideGeometry.from_wsi(wsi, NOMINAL_L1_MPP)

            info = train_archive.files[slide]
            xs_list, ys_list, emb_list = [], [], []
            with (
                _staged_file(
                    train_archive.uri,
                    train_archive.directory,
                    info["name"],
                    info["bytes"],
                    stage_dir,
                ) as bag_path,
                pq.ParquetFile(bag_path) as source,
            ):
                check_embedding_schema(source.schema_arrow, WIDTH)
                for batch in source.iter_batches(
                    batch_size=BLOCK_ROWS,
                    columns=["x", "y", "embedding"],
                    use_threads=False,
                ):
                    xs_list.append(batch["x"].to_numpy())
                    ys_list.append(batch["y"].to_numpy())
                    emb_list.append(_matrix(batch["embedding"], WIDTH))
            frame = pd.DataFrame(
                {
                    "x": np.concatenate(xs_list, axis=0),
                    "y": np.concatenate(ys_list, axis=0),
                }
            )
            rects = tile_rectangles(frame, int(g_info["extent"]), wsi_geom)
            matrix = np.concatenate(emb_list, axis=0)
            resp, tile_contrib = tile_prototype_attributions(
                matrix, global_model, global_head
            )

            slide_dir = overlays_root / code
            write_value_overlay(
                slide_dir / "panther_hr_shift.ome.tif",
                rects,
                normalize_signed_channel(-tile_contrib),
                wsi_geom,
            )
            write_value_overlay(
                slide_dir / "panther_lr_shift.ome.tif",
                rects,
                normalize_signed_channel(tile_contrib),
                wsi_geom,
            )

            layers: list[dict[str, str | float | bool]] = [
                {
                    "key": "panther_hr_shift",
                    "name": "PANTHER High-Risk Shift",
                    "relpath": f"overlays/{code}/panther_hr_shift.ome.tif",
                    "color": "#e63946",
                    "opacity": 0.55,
                    "visible": True,
                },
                {
                    "key": "panther_lr_shift",
                    "name": "PANTHER Low-Risk Shift",
                    "relpath": f"overlays/{code}/panther_lr_shift.ome.tif",
                    "color": "#1d70b8",
                    "opacity": 0.55,
                    "visible": True,
                },
            ]
            for c_idx, proto in enumerate(top_hr_protos):
                p_path = slide_dir / f"proto_hr_p{proto:02d}.ome.tif"
                vals = np.rint(np.clip(resp[:, proto], 0.0, 1.0) * 255.0).astype(
                    np.uint8
                )
                write_value_overlay(p_path, rects, vals, wsi_geom)
                layers.append(
                    {
                        "key": f"proto_hr_p{proto:02d}",
                        "name": f"Proto P{proto:02d} (HR)",
                        "relpath": f"overlays/{code}/proto_hr_p{proto:02d}.ome.tif",
                        "color": HIGH_RISK_COLORS[c_idx],
                        "opacity": 0.45,
                        "visible": False,
                    }
                )
            for c_idx, proto in enumerate(top_lr_protos):
                p_path = slide_dir / f"proto_lr_p{proto:02d}.ome.tif"
                vals = np.rint(np.clip(resp[:, proto], 0.0, 1.0) * 255.0).astype(
                    np.uint8
                )
                write_value_overlay(p_path, rects, vals, wsi_geom)
                layers.append(
                    {
                        "key": f"proto_lr_p{proto:02d}",
                        "name": f"Proto P{proto:02d} (LR)",
                        "relpath": f"overlays/{code}/proto_lr_p{proto:02d}.ome.tif",
                        "color": LOW_RISK_COLORS[c_idx],
                        "opacity": 0.45,
                        "visible": False,
                    }
                )

            url = build_panther_xopat_url(
                xopat_url, str(wsi), experiment_id, run_id, layers
            )
            row_i = g["row"]
            top3 = np.argsort(-np.abs(proto_contribs[row_i]))[:3]
            top_str = ", ".join(
                f"P{int(c):02d} ({proto_contribs[row_i, int(c)]:+.3f}, pi={g_pis[row_i, int(c)]:.2f})"
                for c in top3
            )
            gallery_entries.append(
                {
                    "code": code,
                    "group": g["group"],
                    "assay_index": g["assay_index"],
                    "e563_oof": g["e563_oof"],
                    "e621_oof": g["e621_oof"],
                    "top_prototypes": top_str,
                    "xopat_url": url,
                }
            )

        report_html = render_gallery_html(
            proto_rows, gallery_entries, run_id, experiment_id
        )
        report_path = output_dir / "panther_c24_xopat_report.html"
        report_path.write_text(report_html, encoding="utf-8")

        _record_stage(scratch, "mlflow_logging")
        mlflow.log_artifacts(
            str(overlays_root), artifact_path=f"{ARTIFACT_ROOT}/overlays"
        )
        mlflow.log_artifact(str(report_path), artifact_path=f"{ARTIFACT_ROOT}/report")
        mlflow.set_tag(
            "report.artifact", f"{ARTIFACT_ROOT}/report/panther_c24_xopat_report.html"
        )
        _record_stage(scratch, "done")

    summary = {
        "experiment": EXPERIMENT,
        "mlflow_experiment_id": experiment_id,
        "mlflow_run_id": run_id,
        "report_artifact": f"{ARTIFACT_ROOT}/report/panther_c24_xopat_report.html",
        "proto_c": PROTO_C,
        "gallery_slides": len(gallery_entries),
        "top_high_risk_prototypes": top_hr_protos,
        "top_low_risk_prototypes": top_lr_protos,
        "e563_replay_max_abs_diff": e563_diff,
        "e621_oof_auroc": e621_auroc,
        "e633_replay_max_abs_diff": e633_diff,
        "same_dictionary_as_e633": same_dictionary(e633_diff),
        "gallery_slides_shared_with_e633": len(shared_slides),
        "direction_definition": DIRECTION_DEFINITION,
        "direction_counts": {
            d: sum(r["direction"] == d for r in proto_rows)
            for d in ("high_risk", "low_risk", "no_clear_direction")
        },
        "bootstrap": {"draws": len(draws), "draw_sha256": draw_digest(draws)},
        "prototype_ranking": proto_rows,
        "test_inputs": [],
        "elapsed_seconds": round(perf_counter() - started, 2),
    }
    (output_dir / "prototype-attribution-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        try:
            summary = run(config, Path(args.scratch), Path(args.output))
        except Exception as error:
            # The Job hides stderr because messages can hold slide identifiers.
            frame = traceback.extract_tb(error.__traceback__)[-1]
            place = f"{Path(frame.filename).name}:{frame.lineno}"
            print(f"{type(error).__name__} at {place}", flush=True)
            raise
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
