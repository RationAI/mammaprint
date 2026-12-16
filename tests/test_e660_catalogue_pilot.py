import json
import re

import numpy as np
import pytest

from scripts.ml.render_e660_catalogue_pilot_job import render
from scripts.ml.run_e660_catalogue_pilot import (
    FIELDS,
    make_html,
    read_catalogue,
    sample_parts,
)


DRAFT = ",".join(FIELDS) + "\nFat,Fat cells,other tissue,tile,candidate,n/a\n"


def test_pilot_catalogue_is_required_for_rendering():
    with pytest.raises(ValueError, match="columns"):
        render("")
    with pytest.raises(ValueError, match="distinct"):
        read_catalogue(DRAFT + "Fat,Fat cells,other tissue,tile,candidate,n/a\n")
    job = render(DRAFT)
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    text = json.dumps(job)
    assert all(
        value not in text
        for value in ("activeDeadlineSeconds", "ephemeral-storage", "sizeLimit")
    )


def test_sample_is_deterministic_and_weights_slides_by_number_of_tiles():
    counts = {f"S{i:02d}": i + 1 for i in range(40)}
    draw = sample_parts(counts)
    assert draw == sample_parts(dict(reversed(list(counts.items()))))
    assert len({slide for slide, _ in draw}) == 30
    assert all(0 <= index < counts[slide] for slide, index in draw)
    outcomes = np.array(
        [
            sample_parts({"a": 1, "b": 3}, size=1, seed=seed)[0][0]
            for seed in range(1000)
        ]
    )
    assert 0.70 < np.mean(outcomes == "b") < 0.80


def test_reader_payload_contains_only_tile_images_and_catalogue_definitions():
    catalogue = read_catalogue(
        DRAFT + "Extent,Whole slide,tumour,whole_slide,reference,increases\n"
    )
    catalogue[0]["definition"] = "</script><p>literal markup"
    parts = [{"id": "T01", "tile": "tile-data", "context": "context-data"}]
    html = make_html(catalogue, parts, "pilot")
    body = re.search(r'id="packet">(.*?)</script>', html).group(1)
    assert "<" not in body
    packet = json.loads(body)
    assert packet["parts"] == parts
    assert packet["features"] == [
        {"id": "F001", "name": "Fat", "definition": "</script><p>literal markup"}
    ]
