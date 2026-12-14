"""Render a protected pathology naming page for the replayed E636 C24 model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.e595_ridge_core import open_archives, refuse_unpublished
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.run_e642_e636_test_inference import (
    ARM,
    C,
    mark,
    score_development,
    weighted_inputs,
)
from scripts.ml.run_e647_h1_concept_naming import representative_images


EXPERIMENT = "E648"
EXAMPLES = 8
C16_FROZEN_MODEL = "frozen-c16.private.npz"


def nearest_tiles(model, vectors, coordinates):
    """Find each component's closest dominantly assigned tile in this slide."""
    projected = model.pca.transform(vectors)
    posterior = model.gmm.predict_proba(projected)
    components = len(model.gmm.means_)
    if not np.isfinite(posterior).all() or posterior.shape != (
        len(vectors),
        components,
    ):
        raise ValueError("Invalid prototype responsibilities")
    dominant = posterior.argmax(axis=1)
    for component in np.unique(dominant):
        eligible = np.flatnonzero(dominant == component)
        offsets = projected[eligible] - model.gmm.means_[component]
        distance = np.sum(offsets**2 / model.gmm.covariances_[component], axis=1)
        best = int(distance.argmin())
        tile = int(eligible[best])
        x, y = coordinates[tile]
        yield (
            int(component),
            float(distance[best]),
            int(x),
            int(y),
            float(posterior[tile, component]),
        )


def select_examples(model, bags):
    """Rank exemplars by center distance, with at most one per family per prototype."""
    best = [{} for _ in model.gmm.means_]
    for slide, family, vectors, coordinates in bags:
        for component, distance, x, y, posterior in nearest_tiles(
            model, vectors, coordinates
        ):
            candidate = (distance, str(slide), x, y, posterior)
            previous = best[component].get(family)
            if previous is None or candidate < previous:
                best[component][family] = candidate
    rows = []
    for component, families in enumerate(best):
        for rank, (distance, slide, x, y, posterior) in enumerate(
            sorted(families.values())[:EXAMPLES], 1
        ):
            rows.append(
                {
                    "prototype": component,
                    "example": rank,
                    "slide_id": slide,
                    "x": x,
                    "y": y,
                    "squared_mahalanobis": distance,
                    "posterior": posterior,
                }
            )
    return pd.DataFrame.from_records(
        rows,
        columns=(
            "prototype",
            "example",
            "slide_id",
            "x",
            "y",
            "squared_mahalanobis",
            "posterior",
        ),
    )


def naming_html(selected, pictures, packet_id, *, components=C, experiment=EXPERIMENT):
    sections = []
    for component in range(components):
        exemplars = selected[selected.prototype == component]
        images = []
        for index, row in exemplars.iterrows():
            footprint, context = pictures[index]
            images.append(
                f'<figure><img width="160" alt="Example {row.example}" '
                f'src="data:image/jpeg;base64,{footprint}">'
                f"<figcaption>Example {row.example}</figcaption>"
                "<details><summary>Show surrounding tissue</summary>"
                '<img width="384" loading="lazy" alt="Outlined tile in surrounding tissue" '
                f'src="data:image/jpeg;base64,{context}"></details></figure>'
            )
        sections.append(f"""
<fieldset data-prototype="{component}"><legend>Prototype {component:02d}</legend>
<div class="tiles">{"".join(images)}</div>
<p>{len(exemplars)} examples from distinct accession families.</p>
<label>Suggested name <input name="label"></label>
<label>Consistency <select name="consistency"><option value="">Choose</option>
<option value="consistent">Consistent pattern</option><option value="mixed">Mixed patterns</option>
<option value="unclear">Unclear or ungradable</option></select></label>
<label>Notes <textarea name="notes" rows="2"></textarea></label>
</fieldset>""")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>E636 C{components} prototype review</title>
<style>
body{{font:16px system-ui;color:#172635;max-width:1600px;margin:24px auto;padding:0 20px}}
fieldset{{border:1px solid #bcc9d5;border-radius:6px;margin:22px 0;padding:16px}}legend{{font-weight:700}}
.tiles{{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}}figure{{margin:0}}
img{{display:block;max-width:100%;height:auto}}summary{{cursor:pointer}}label{{display:inline-flex;
flex-direction:column;vertical-align:top;margin:4px 12px 4px 0;gap:4px}}input,select,textarea,button{{font:inherit}}
.actions{{position:sticky;top:0;background:white;padding:10px 0;border-bottom:1px solid #bcc9d5;z-index:1}}
</style></head><body>
<h1>E636 C{components} prototype review</h1>
<p>Review the examples for each prototype. Suggest a short histological name when a pattern recurs.
Choose mixed or unclear if the examples vary or are difficult to interpret. Expand the surrounding tissue when context helps.</p>
<p>Download your labels before closing the page.</p>
<form id="review"><div class="actions"><button id="download" type="button">Download labels</button>
<span id="status" role="status"></span></div>{"".join(sections)}</form>
<script>
const packet = {json.dumps(packet_id)};
document.getElementById('review').addEventListener('submit', event => event.preventDefault());
document.getElementById('download').addEventListener('click', () => {{
  const labels = Array.from(document.querySelectorAll('fieldset[data-prototype]'), group => ({{
    prototype: Number(group.dataset.prototype),
    label: group.querySelector('[name=label]').value.trim(),
    consistency: group.querySelector('[name=consistency]').value,
    notes: group.querySelector('[name=notes]').value.trim(),
  }}));
  const file = new Blob([JSON.stringify({{packet_id: packet, labels}}, null, 2)], {{type: 'application/json'}});
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = '{experiment.lower()}-prototype-labels.json';
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  document.getElementById('status').textContent = 'Label export prepared.';
}});
</script></body></html>"""


def open_review_inputs(config: dict, output: Path, scratch: Path):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new protected output directory")
    if set(config["archive"]["uris"]) != {"train", "val"} or "test" in config:
        raise ValueError("The review requires development-only inputs")
    mark(scratch, "development-replay")
    cohort = load_dev_cohort(config)
    refuse_unpublished({"h1": config["archive"]})
    archives, inventories = open_archives(config["archive"], cohort.roster)
    if inventories != config["archive"]["inventory"]:
        raise ValueError("Development archive inventory changed")
    return cohort, archives


def run(config: dict, output: Path, scratch: Path):
    cohort, archives = open_review_inputs(config, output, scratch)
    _, replay, model, fit, _, _, _ = score_development(
        config, cohort, archives, scratch
    )
    if len(fit) != config["expected_fit_slides"]:
        raise ValueError("The fit roster differs from the E642 replay")
    return publish_review(
        model,
        cohort,
        archives,
        output,
        scratch,
        experiment=EXPERIMENT,
        arm=ARM,
        fit_slides=len(fit),
        replay=replay,
    )


def publish_review(
    model,
    cohort,
    archives,
    output,
    scratch,
    *,
    experiment,
    arm,
    fit_slides,
    replay,
    frozen_model=None,
):
    components = len(model.gmm.means_)
    dictionary = hashlib.sha256()
    for array in (
        model.pca.mean_,
        model.pca.components_,
        model.gmm.weights_,
        model.gmm.means_,
        model.gmm.covariances_,
    ):
        dictionary.update(np.ascontiguousarray(array, dtype="<f8").tobytes())

    def validation_bags():
        for index in cohort.val_idx:
            slide = str(cohort.ids[index])
            vectors, _, _, coordinates, _ = weighted_inputs(
                archives["val"], slide, scratch
            )
            yield slide, cohort.families[index], vectors, coordinates

    mark(scratch, "select-exemplars")
    selected = select_examples(model, validation_bags())
    if selected.empty:
        raise ValueError("No representative tiles found")
    private_key = selected.to_dict(orient="records")
    packet_id = hashlib.sha256(
        json.dumps(
            {"dictionary": dictionary.hexdigest(), "selection": private_key},
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    mark(scratch, "render-review-images")
    pictures, scales = {}, {}
    for index, pair, scale in representative_images(selected, scratch):
        pictures[index], scales[int(index)] = pair, scale
    if set(pictures) != set(selected.index):
        raise ValueError("Missing representative images")
    summary = {
        "experiment": experiment,
        "arm": arm,
        "dictionary_sha256": dictionary.hexdigest(),
        "packet_id": packet_id,
        "fit_slides": fit_slides,
        "review_split": "val",
        "review_slides": len(cohort.val_idx),
        "test_inputs": [],
        "replay": replay,
        "examples_per_prototype": [
            int((selected.prototype == component).sum())
            for component in range(components)
        ],
    }
    mark(scratch, "publish-review")
    with TemporaryDirectory(
        prefix=f".{experiment.lower()}-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        (stage / f"naming_c{components}.html").write_text(
            naming_html(
                selected,
                pictures,
                packet_id,
                components=components,
                experiment=experiment,
            ),
            encoding="utf-8",
        )
        write_json(
            stage / "representatives.private.json",
            {"rows": private_key, "tile_scales": scales},
        )
        if frozen_model is not None:
            np.savez_compressed(stage / C16_FROZEN_MODEL, **frozen_model)
        summary["artifacts"] = {p.name: file_digest(p) for p in sorted(stage.iterdir())}
        write_json(stage / "aggregate.json", summary)
        if output.exists() or output.is_symlink():
            raise FileExistsError("The protected review output already exists")
        stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        result = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
