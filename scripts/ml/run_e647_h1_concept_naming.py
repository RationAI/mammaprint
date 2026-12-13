"""Fit a train-only H-optimus-1 K16 dictionary and render a private naming HTML."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.run_e563_h1_residual90_ridge import (
    TOL,
    open_archives,
    refuse_unpublished,
)
from scripts.ml.run_e613_h1_concept_contributions import (
    ARM,
    development_roster,
    dictionary_slides,
    load_e563,
    partition_heads,
    replay,
    sample_rows,
    staged_reader,
    xy_order,
)
from scripts.ml.run_e613_h1_concept_review_packet import (
    CM5_SELECTION_DIGEST,
    WSI_ROOTS,
    FreshReader,
    download_selection,
    frozen_coordinates,
    render_tile,
)
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


K = 16
SEED = 42
EXAMPLES = 8
BATCH_ROWS = 25_600
NNLS_ITER = 200
STEP_SDS = 0.25


class SampleBatches:
    """Supply the pinned semi-NMF routine with seeded batches of the bounded sample."""

    def __init__(self, rows):
        self.rows = rows

    def select_columns(self, columns):
        if columns != ["embedding"]:
            raise ValueError("The fit sample contains only embeddings")
        return self

    def iter_batches(
        self, *, batch_size, batch_format, local_shuffle_seed, local_shuffle_buffer_size
    ):
        if batch_format != "numpy" or local_shuffle_buffer_size < len(self.rows):
            raise ValueError("Expected a complete seeded shuffle of the fit sample")
        order = np.random.default_rng(local_shuffle_seed).permutation(len(self.rows))
        for start in range(0, len(order), batch_size):
            yield {"embedding": self.rows[order[start : start + batch_size]]}


def fit_dictionary(protocol, read, train_ids):
    blocks = []
    sample_digest = hashlib.sha256()
    slides = dictionary_slides(train_ids)
    for slide in slides:
        xy, vectors, _ = read(slide)
        rows = sample_rows(slide, xy)
        sample_digest.update(f"{slide}:{len(rows)}\n".encode())
        sample_digest.update(xy[rows].astype("<i8").tobytes())
        blocks.append(vectors[rows])
    rows = np.concatenate(blocks)
    del blocks
    center = rows.mean(axis=0, dtype=np.float64).astype(np.float32)
    config = SimpleNamespace(
        n_components=K,
        nmf=SimpleNamespace(
            random_state=SEED,
            epochs=1,
            batch_size=BATCH_ROWS,
            shuffle_buffer_size=250_000,
            nnls_iter=NNLS_ITER,
        ),
        semi_nmf=SimpleNamespace(forget=0.95, ridge=1e-6),
    )
    atoms = protocol.gauge_fix_dictionary(
        protocol.fit_semi_nmf_online(
            SampleBatches(rows), config, center, np.ones_like(center)
        )
    )
    if not np.isfinite(atoms).all() or not np.allclose(
        np.linalg.norm(atoms, axis=1), 1
    ):
        raise ValueError("The fitted dictionary did not produce finite unit-row atoms")
    return protocol.ConceptAutoencoder(atoms, center, False, NNLS_ITER), {
        "fit_slides": len(slides),
        "fit_tiles": len(rows),
        "sample_keys_sha256": sample_digest.hexdigest(),
        "dictionary_id": hashlib.sha256(atoms.tobytes() + center.tobytes()).hexdigest(),
    }


def validation_codes(read, ids, val, pooled, head, dictionary, config):
    keys, codes, originals, reconstructions = [], [], [], []
    coords = hashlib.sha256()
    for pos in val:
        slide = str(ids[pos])
        xy, vectors, mean = read(slide)
        original = head.score(mean.astype(np.float32))
        if (
            len(xy) != pooled["counts"][pos]
            or not np.allclose(
                mean.astype(np.float32), pooled["features"][pos], rtol=1e-6, atol=1e-6
            )
            or abs(original - head.score(pooled["features"][pos])) > TOL
        ):
            raise ValueError("A validation bag did not reproduce its E563 score")
        order = xy_order(xy)
        coords.update(np.asarray((len(xy),), dtype="<i8").tobytes())
        coords.update(xy[order].astype("<i8", copy=False).tobytes())
        code = dictionary.encode(vectors)
        if not np.isfinite(code).all() or np.any(code < 0):
            raise ValueError("Validation codes must be finite and nonnegative")
        keys.append(
            pd.DataFrame({"slide_id": slide, "x": xy[order, 0], "y": xy[order, 1]})
        )
        codes.append(code[order])
        originals.append(original)
        # Affine head on the mean permits reconstructing the mean directly.
        reconstructions.append(
            head.score(dictionary.decode(code.mean(axis=0, dtype=np.float64)))
        )
    if (
        sum(map(len, codes)) != config["residual_tiles"]["val"]
        or coords.hexdigest() != config["residual_coordinates"]["val"]
    ):
        raise ValueError("Validation coordinates differ from the pinned witness")
    return (
        pd.concat(keys, ignore_index=True),
        codes,
        np.asarray(originals),
        np.asarray(reconstructions),
    )


def effects(protocol, codes, dictionary, head):
    shares = np.stack([protocol.code_share(code).mean(axis=0) for code in codes])
    spread = shares.std(axis=0, ddof=1)
    atom_effects = dictionary.dictionary.astype(np.float64) @ head.weights
    plus, minus = [], []
    for code in codes:
        step = STEP_SDS * code.sum(axis=1, dtype=np.float64)[:, None] * spread
        plus.append(step.mean(axis=0) * atom_effects)
        minus.append(-np.minimum(step, code).mean(axis=0) * atom_effects)
    return {
        "increase": np.mean(plus, axis=0).tolist(),
        "decrease": np.mean(minus, axis=0).tolist(),
    }


def jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def representative_images(selected, scratch):
    slides = set(selected.slide_id)
    manifest, archive = download_selection(scratch)
    geometry = {
        row["slide_id"]: row
        for row in manifest["slides"]
        if row["split"] == "val" and row["slide_id"] in slides
    }
    if set(geometry) != slides:
        raise ValueError("The frozen selection lacks a validation review slide")
    coords = frozen_coordinates(archive, slides)
    for slide, items in selected.groupby("slide_id", sort=True):
        info = geometry[slide]
        path = Path(info["path"])
        if ".." in path.parts or not any(
            path.is_relative_to(root) for root in WSI_ROOTS
        ):
            raise ValueError("A validation slide is outside the mounted WSI roots")
        if info["tile_extent_x"] != info["tile_extent_y"]:
            raise ValueError("Expected square validation tile footprints")
        if expected := info.get("source_stat"):
            stat = path.stat()
            if [stat.st_size, stat.st_mtime_ns] != expected:
                raise ValueError("A validation slide changed after tiling")
        with FreshReader(str(path)) as reader:
            for index, row in items.iterrows():
                x, y = int(row.x), int(row.y)
                if (x, y) not in coords[slide]:
                    raise ValueError(
                        "A representative tile is absent from the source selection"
                    )
                footprint, context, scale = render_tile(
                    reader, x, y, int(info["level"]), int(info["tile_extent_x"])
                )
                yield index, (jpeg(footprint), jpeg(context)), scale


def naming_html(protocol, selected, pictures, summary):
    report_id = {
        "dictionary_id": summary["dictionary_id"],
        "source_run_id": "E563",
        "split": "val",
        "n_components": K,
        "expected_question": "index_direction",
    }
    sections = []
    for k in range(K):
        examples = selected[selected.concept == k]
        tiles = []
        for rank, (i, _) in enumerate(examples.iterrows(), start=1):
            footprint, context = pictures[i]
            tiles.append(
                '<figure><img width="160" alt="Tile footprint" '
                f'src="data:image/jpeg;base64,{footprint}">'
                "<details><summary>Show surrounding tissue</summary>"
                f'<img width="384" alt="Outlined tile in surrounding tissue" '
                f'src="data:image/jpeg;base64,{context}"></details>'
                f"<figcaption>Example {rank}</figcaption></figure>"
            )
        count = len(examples)
        shortage = (
            f"<p>{count} of {EXAMPLES} eligible examples.</p>"
            if count < EXAMPLES
            else ""
        )
        sections.append(f"""
<section><h2>Concept {k}</h2><div class="tiles">{"".join(tiles)}</div>{shortage}
<label>Name <input id="name-{k}"></label>
<label><input type="checkbox" id="unclear-{k}">Unclear or mixed</label>
<label>Expected index direction <select class="expected" id="expected-{k}">
<option value="">Choose</option><option>increase index (toward A)</option>
<option>decrease index (toward B)</option><option>no effect</option><option>unsure</option>
</select></label>
<label>Same as concept <input id="same-{k}" type="number" min="0" max="{K - 1}"></label>
<label>Comment <textarea id="comment-{k}"></textarea></label>
<div class="model-info"><p>Mean index change when increasing concept
{summary["effects"]["increase"][k]:+.5f} or decreasing concept
{summary["effects"]["decrease"][k]:+.5f} in reconstructed embeddings.</p></div></section>""")
    fidelity = summary["fidelity"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>H-optimus-1 concept naming</title>
<style>body{{font:15px system-ui;margin:24px}}body.blind .model-info{{display:none}}
section{{border-top:1px solid #bbb;padding:16px 0}}.tiles{{display:flex;flex-wrap:wrap;gap:12px}}
figure{{margin:0}}img{{display:block;max-width:100%}}summary{{cursor:pointer}}
label{{display:inline-block;margin:8px}}#answers{{width:95%;height:220px}}</style></head>
<body class="blind"><h1>H-optimus-1 concept naming</h1>
<p>Name the pattern shown for each concept. Mark mixed or unclear examples and record
the expected MammaPrint-index direction before revealing model effects. Lower index
moves toward higher predicted risk.</p>
<p>Copy your answers before reloading or closing the page.</p>
<button id="reveal" onclick="revealResults()">Show model effects</button>
<button onclick="copyAnswers()">Copy your answers</button>
<span id="copy-status" role="status"></span><textarea id="answers" hidden readonly></textarea>
<div class="model-info"><h2>Reconstruction fidelity</h2>
<p>Validation index MAE between original and reconstructed scores {fidelity["index_mae"]:.4f}.
Agreement at zero {fidelity["sign_agreement"]:.1%}.</p>
<p>Effects are the change from the reconstructed E563 score, using a step of
{STEP_SDS} standard deviations of validation slide mean concept share. Decreases stop at zero.</p></div>
{"".join(sections)}
<script>const REPORT_ID={json.dumps(report_id)};{protocol.FORM_SCRIPT}</script></body></html>"""


def run(config, output, scratch):
    import e647_concept_protocol as protocol

    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Use a new output directory on the protected volume")
    refuse_unpublished({ARM: config["archive"]})
    roster, ids, _, folds, families, target, train, val = development_roster(config)
    e563, receipt = load_e563(config["e563"])
    pooled = e563["pooled"]
    if not np.array_equal(pooled["slide_ids"], ids):
        raise ValueError("The E563 pooled rows differ from the roster")
    heads, _, scores, _ = partition_heads(
        pooled["features"], target, families, folds, train, val
    )
    replayed, _ = replay(
        scores,
        e563["predictions"],
        ids,
        train,
        val,
        config["expected"],
        target,
        families,
    )
    print("Verified E563 heads and stored predictions.", flush=True)
    archives, inventories = open_archives(config["archive"], roster)
    if inventories != config["archive"]["inventory"]:
        raise ValueError("The H-optimus-1 inventory changed")
    read = staged_reader(archives, roster, scratch)
    dictionary, summary = fit_dictionary(
        protocol, read, ids[purged_indices(families, train, val)].tolist()
    )
    print("Fitted the training K16 dictionary.", flush=True)
    head = heads[-1]
    keys, codes, original, reconstructed = validation_codes(
        read, ids, val, pooled, head, dictionary, config
    )
    error = original - reconstructed
    summary.update(
        experiment="E647",
        protocol_sha=config["protocol_sha"],
        test_inputs=[],
        e563_inputs=receipt,
        replay=replayed,
        validation_slides=len(val),
        validation_tiles=len(keys),
        fidelity={
            "index_mae": float(np.abs(error).mean()),
            "index_rmse": float(np.sqrt(np.mean(error**2))),
            "sign_agreement": float(np.mean((original >= 0) == (reconstructed >= 0))),
            "p95_absolute_error": float(np.quantile(np.abs(error), 0.95)),
            "original_sign_auroc": roc_auc_score(target[val] >= 0, original),
            "reconstructed_sign_auroc": roc_auc_score(target[val] >= 0, reconstructed),
        },
        effects=effects(protocol, codes, dictionary, head),
    )
    all_codes = np.concatenate(codes)
    selected = protocol.select_tiles(all_codes, keys, n_tiles=EXAMPLES)
    selected = selected.loc[selected["share"] > 0].reset_index(drop=True)
    if selected.empty:
        raise ValueError("No validation tiles are eligible for the naming report")
    print("Encoded validation and selected the naming examples.", flush=True)
    pictures, scales = {}, {}
    for i, images, scale in representative_images(selected, scratch):
        pictures[i], scales[int(i)] = images, scale
    if set(pictures) != set(selected.index):
        raise ValueError("The naming report is missing representative images")
    summary["examples_per_concept"] = [
        int((selected.concept == k).sum()) for k in range(K)
    ]
    with TemporaryDirectory(prefix=".e647-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez(
            stage / "dictionary.npz", atoms=dictionary.dictionary, center=dictionary.mu
        )
        table = pa.Table.from_pandas(keys, preserve_index=False).append_column(
            "coefficients",
            pa.FixedSizeListArray.from_arrays(pa.array(all_codes.ravel()), K),
        )
        pq.write_table(table, stage / "validation-coefficients.private.parquet")
        selected.rename_axis("report_row").to_parquet(
            stage / "representative-tiles.private.parquet"
        )
        write_json(stage / "tile-scales.json", scales)
        write_json(stage / "aggregate.json", summary)
        (stage / "naming_k16.html").write_text(
            naming_html(protocol, selected, pictures, summary), encoding="utf-8"
        )
        write_json(
            stage / "manifest.json",
            {
                "experiment": "E647",
                "cm5_selection_digest": CM5_SELECTION_DIGEST,
                "dictionary_id": summary["dictionary_id"],
                "files": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        if output.exists() or output.is_symlink():
            raise ValueError("The protected naming output already exists")
        stage.rename(output)
    return {"manifest_sha256": file_digest(output / "manifest.json"), **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        summary = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
