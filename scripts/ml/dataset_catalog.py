#!/usr/bin/env python3
"""Build a dataset catalog from the YAML dataset cards and join it to the experiment register.

The cards under ``configs/data`` stay the single source of truth. This script only reads
them (from the working tree, from git refs named with ``--ref`` or from every branch
with ``--all-refs``), keeps every version of each card with one canonical version, derives a
summary per card, links each card to the experiment-register records that mention its
path, name or MLflow run IDs, and writes ``datasets.jsonl`` plus an offline ``index.html``.

    uv run python scripts/ml/dataset_catalog.py build --all-refs
    uv run python scripts/ml/dataset_catalog.py check --all-refs
    uv run python scripts/ml/dataset_catalog.py consolidate --all-refs --dry-run
"""

import argparse
import contextlib
import csv
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CARD_ROOT = "configs/data"
DATASET_DIRS = ("tiled", "embedded", "derived", "features")
DEFAULT_OUTPUT = ROOT / "outputs" / "dataset-overview"
DEFAULT_SWEEP = ROOT / "outputs" / "sweep-dashboard" / "2026-10-17" / "sweep-runs.csv"
SWEEP_MASKS = {
    "cm5": "cancer_mask_5",
    "cm9": "cancer_mask_9",
    "e025": "epithel",
    "ean5": "epithel_and_cancer_5",
    "eor5": "epithel_or_cancer_5",
    "tissue": "tissue_only",
}
DEFAULT_REGISTER = ROOT / "outputs" / "experiment-overview" / "experiments.jsonl"
TEMPLATE = Path(__file__).with_suffix(".html")
DATA_MARKER = "__DATASET_RECORDS_JSON__"
WORKTREE = "working tree"
SPLITS = ("train", "val", "test")
RUN_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
PACKAGE_LEVEL = re.compile(r"@package\s+dataset\.levels\.(\d+)")
DEFAULT_LEVEL = re.compile(r"/data/levels/l(\d+)")
TILE_CAP = re.compile(r"cap of ([0-9][0-9,]*) tiles", re.IGNORECASE)
ENCODERS = (
    (re.compile(r"h[_-]?optimus[_-]?1", re.IGNORECASE), "H-optimus-1"),
    (re.compile(r"h[_-]?optimus[_-]?0", re.IGNORECASE), "H-optimus-0"),
    (re.compile(r"midnight[_-]?12k[_-]?spectra", re.IGNORECASE), "Midnight-12k-SPECTRA"),
    (re.compile(r"midnight[_-]?12k", re.IGNORECASE), "Midnight-12k"),
    (re.compile(r"prov[_-]?gigapath", re.IGNORECASE), "Prov-GigaPath"),
)
# Family suffixes that name a non-Virchow2 encoder rather than a mask.
ENCODER_SUFFIX = re.compile(
    r"_(h_optimus_[01]|midnight_12k(_spectra)?|prov_gigapath(_slide_cls)?)$"
)
# Labels the register uses for mask families in prose (weak, label-level matches only).
MASK_LABELS = {
    "cancer_mask_5": [r"\bCM5\b"],
    "cancer_mask_9": [r"\bCM9\b"],
    "cancer_mask": [r"\bcancer[- ]mask\b"],
    "epithel": [r"\bepithel(ial|ium)[- ]only\b", r"\bepithel(ial|ium) mask\b"],
    "epithel_and_cancer_5": [r"\bEAN5\b", r"\bepithel\w* AND cancer\b"],
    "epithel_or_cancer_5": [r"\bepithel\w* OR\b", r"\bL\d OR\b", r"\bOR mask\b"],
    "tissue_only": [r"\btissue[- ]only\b", r"\ball[- ]tissue\b", r"\btissue bags?\b"],
    "cancer_mask_5_qc_uniform90": [r"\buniform90\b"],
    "cancer_mask_5_qc_residual90": [r"\bresidual90\b"],
    "tissue_only_qc_uniform90": [r"\buniform90\b"],
    "tissue_only_qc_residual90": [r"\bresidual90\b"],
}
PRODUCER_WORDS = re.compile(
    r"\b(generate|production|produce|publish|re-embed|embedding jobs?|tiling|"
    r"split publication|dataset)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- sources


def git(*args, check=True):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=check
    )


def is_dataset_card(path):
    parts = path.split("/")
    return (
        path.startswith(CARD_ROOT + "/")
        and path.endswith(".yaml")
        and len(parts) >= 4
        and parts[2] in DATASET_DIRS
        and not parts[-1].startswith("_")
    )


def worktree_cards(root):
    base = root / CARD_ROOT
    for path in sorted(base.rglob("*.yaml")):
        rel = path.relative_to(root).as_posix()
        if is_dataset_card(rel):
            yield rel, path.read_text(encoding="utf-8")


def ref_listing(ref):
    """Dataset-card paths and blob IDs on a git ref."""
    out = {}
    for line in git("ls-tree", "-r", ref, CARD_ROOT).stdout.splitlines():
        meta, _, rel = line.partition("\t")
        if is_dataset_card(rel):
            out[rel] = meta.split()[2]
    return out


def read_blobs(blob_ids):
    """Read many git blobs with one ``git cat-file --batch`` call."""
    blob_ids = sorted(set(blob_ids))
    if not blob_ids:
        return {}
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "--batch"],
        input=("\n".join(blob_ids) + "\n").encode(),
        capture_output=True,
        check=True,
    )
    data, texts, offset = proc.stdout, {}, 0
    for blob in blob_ids:
        header_end = data.index(b"\n", offset)
        size = int(data[offset:header_end].split()[2])
        start = header_end + 1
        texts[blob] = data[start : start + size].decode("utf-8", errors="replace")
        offset = start + size + 1
    return texts


def all_refs():
    refs = git(
        "for-each-ref", "--format=%(refname:short)", "refs/heads", "refs/remotes"
    ).stdout.split()
    return [r for r in refs if not r.endswith("/HEAD") and r != "origin"]


def other_worktree_cards():
    """Untracked or modified dataset cards in the repository's other worktrees."""
    found = []
    listing = git("worktree", "list", "--porcelain", check=False).stdout
    for line in listing.splitlines():
        if not line.startswith("worktree "):
            continue
        path = Path(line[len("worktree ") :])
        if path.resolve() == ROOT.resolve() or not (path / CARD_ROOT).is_dir():
            continue
        status = subprocess.run(
            [
                "git",
                "-C",
                str(path),
                "status",
                "--porcelain",
                "--untracked-files=all",
                CARD_ROOT,
            ],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        cards = {}
        for row in status.splitlines():
            rel = row[3:].strip()
            if is_dataset_card(rel) and (path / rel).is_file():
                cards[rel] = (path / rel).read_text(encoding="utf-8", errors="replace")
        if cards:
            found.append((f"uncommitted in worktree {path.name}", cards))
    return found


def last_change(ref, path):
    out = git("log", "-1", "--format=%ct", ref, "--", path, check=False).stdout.strip()
    return int(out) if out else 0


def tracked_in_head(paths):
    out = git("ls-files", "--", *paths, check=False).stdout.split() if paths else []
    return set(out)


def level_facts():
    """Physical facts from configs/data/levels/lN.yaml (working tree)."""
    facts = {}
    for path in sorted((ROOT / CARD_ROOT / "levels").glob("l*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            continue
        if isinstance(data, dict) and "level" in data:
            facts[int(data["level"])] = data
    return facts


# --------------------------------------------------------------------------- parsing


def comment_text(text):
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and "@package" not in stripped:
            lines.append(stripped.lstrip("#").strip())
    return " ".join(line for line in lines if line)


def split_status(uri):
    if not isinstance(uri, str) or not uri.strip():
        return "missing"
    if "<" in uri and ">" in uri:
        return "placeholder"
    if uri.startswith("mlflow-artifacts:"):
        return "placeholder" if "/example/" in uri else "mlflow"
    if uri.startswith("/"):
        return "cluster_path"
    return "other"


def uri_map(data):
    for key in ("uris", "raw_uris"):
        value = data.get(key)
        if isinstance(value, dict):
            return key, value
    embedding = data.get("embedding")
    if isinstance(embedding, dict) and isinstance(embedding.get("sources"), dict):
        flat = {}
        for split, sources in embedding["sources"].items():
            if isinstance(sources, dict):
                flat[split] = next(iter(sources.values()), None)
        return "embedding.sources", flat
    splits = data.get("splits")
    if isinstance(splits, list):
        return "splits", dict.fromkeys(splits, "mlflow-artifacts:/listed")
    return None, {}


def split_state(statuses):
    real = {s for s, v in statuses.items() if v in ("mlflow", "cluster_path", "other")}
    if set(SPLITS) <= real:
        return "train/val/test"
    if not real & set(SPLITS):
        return (
            "whole artifact only"
            if statuses.get("all") in ("mlflow", "other")
            else "none"
        )
    return "partial (" + ", ".join(s for s in SPLITS if s in real) + ")"


def parse_card(path, text, levels):
    parts = path.split("/")
    kind, family = parts[2], "/".join(parts[3:-1]) or "-"
    issues = []
    try:
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise yaml.YAMLError("card is not a mapping")
    except yaml.YAMLError as exc:
        data = {}
        issues.append(f"YAML does not parse: {str(exc).splitlines()[0]}")

    schema = "current"
    if "@package _global_" in text and isinstance(data.get("dataset"), dict):
        schema = "legacy"
        legacy = data["dataset"]
        data = dict(legacy)
        if not isinstance(data.get("uris"), dict):
            for key in ("embedding_uris", "raw_uris"):
                if isinstance(legacy.get(key), dict):
                    data["uris"] = legacy[key]
                    break
            else:
                if isinstance(legacy.get("path"), str):
                    data["uris"] = {"all": legacy["path"]}
        issues.append(
            "Legacy card format (@package _global_ with a dataset block); "
            "current training configs cannot load it as a level card."
        )
    level = None
    for pattern in (PACKAGE_LEVEL, DEFAULT_LEVEL):
        match = pattern.search(text)
        if match:
            level = int(match[1])
            break
    for container in (
        data,
        data.get("geometry") if isinstance(data.get("geometry"), dict) else {},
    ):
        if level is None and isinstance(container.get("level"), int):
            level = container["level"]
    phys = levels.get(level, {}) if level is not None else {}
    stride = data.get("stride", phys.get("stride"))

    encoder = None
    haystack = f"{path} {data.get('name', '')}"
    for pattern, label in ENCODERS:
        if pattern.search(haystack):
            encoder = label
            break
    if encoder is None and kind == "embedded":
        encoder = "Virchow2"
    mask = (
        ENCODER_SUFFIX.sub("", family.split("/")[0]) if family != "-" else "-"
    )

    uri_key, uris = uri_map(data)
    statuses = {split: split_status(uri) for split, uri in uris.items()}
    for split, uri in uris.items():
        if split not in (*SPLITS, "all") and split_status(uri) != "missing":
            statuses.setdefault(split, split_status(uri))
    state = (
        split_state(statuses)
        if uris
        else ("none" if kind != "features" else "train only")
    )
    notes = []
    if any(v == "placeholder" for v in statuses.values()):
        message = (
            "Split URIs are placeholders (<run_id>): the split was never published."
        )
        (notes if kind == "tiled" else issues).append(
            message
            + (
                " Tiled cards are usually consumed whole by the embedding step."
                if kind == "tiled"
                else ""
            )
        )
    if any(v == "cluster_path" for v in statuses.values()) or re.search(
        r"^\s*artifact_root:\s*/", text, re.M
    ):
        issues.append("Some artifacts live on the cluster filesystem, not in MLflow.")
    if state == "whole artifact only" and kind != "tiled":
        issues.append("Only the whole artifact is registered; no train/val/test split.")
    cap = TILE_CAP.search(text)
    description = comment_text(text)
    return {
        "id": path[len(CARD_ROOT) + 1 : -len(".yaml")],
        "path": path,
        "name": str(data.get("name") or Path(path).stem),
        "kind": kind,
        "family": family,
        "mask": mask,
        "encoder": encoder or "-",
        "level": level,
        "mpp": phys.get("mpp") or (data.get("geometry") or {}).get("target_mpp"),
        "tile_extent": phys.get("tile_extent"),
        "stride": stride,
        "tile_cap": int(cap[1].replace(",", "")) if cap else None,
        "uri_key": uri_key,
        "splits": statuses,
        "split_state": state,
        "run_ids": sorted(set(RUN_ID.findall(text))),
        "description": description,
        "issues": issues,
        "notes": notes,
        "schema": schema,
    }


# --------------------------------------------------------------------------- register join


def load_register(path):
    records = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def evaluated(record):
    return any(
        c.get("verdict") not in (None, "pending") for c in record.get("comparisons", [])
    ) or bool(record.get("scores"))


def join_register(cards, records):
    blobs = [(r, json.dumps(r, ensure_ascii=False)) for r in records]
    for card in cards:
        matches = []
        name_pattern = re.compile(
            r"(?<![A-Za-z0-9_])" + re.escape(card["name"]) + r"(?![A-Za-z0-9_])"
        )
        for record, blob in blobs:
            why = []
            if card["path"] in blob:
                why.append("card path")
            if len(card["name"]) >= 8 and name_pattern.search(blob):
                why.append("card name")
            runs = [run for run in card["run_ids"] if run in blob]
            if runs:
                why.append(f"{len(runs)} run ID" + ("s" if len(runs) > 1 else ""))
            if why:
                matches.append(
                    {
                        "id": record["id"],
                        "title": record["title"],
                        "date": record["date"],
                        "status": record["status"],
                        "evaluated": evaluated(record),
                        "producer": bool(PRODUCER_WORDS.search(record["title"])),
                        "match": ", ".join(why),
                    }
                )
        strong = {m["id"] for m in matches}
        weak = []
        labels = [
            re.compile(p) for p in MASK_LABELS.get(card["family"].split("/")[0], [])
        ]
        level_tag = (
            re.compile(rf"\bL{card['level']}\b") if card["level"] is not None else None
        )
        if labels and level_tag and card["kind"] == "embedded":
            needs_optimus = card["encoder"].startswith("H-optimus")
            needs_midnight = card["encoder"].startswith("Midnight")
            needs_spectra = card["encoder"].endswith("SPECTRA")
            needs_gigapath = card["encoder"] == "Prov-GigaPath"
            variant = re.sub(r"^l\d+_?", "", Path(card["path"]).stem)
            variant_words = [
                re.compile(rf"\b{re.escape(w)}", re.IGNORECASE)
                for w in variant.split("_")
                if w
            ]
            for record, _blob in blobs:
                if record["id"] in strong:
                    continue
                text = (
                    record["title"]
                    + " "
                    + json.dumps(record.get("data", {}))
                    + " "
                    + json.dumps(record.get("comparisons", []))
                )
                if not level_tag.search(text) or not any(
                    p.search(text) for p in labels
                ):
                    continue
                if variant_words and not all(w.search(text) for w in variant_words):
                    continue
                if needs_optimus != bool(re.search(r"H-optimus", text, re.IGNORECASE)):
                    continue
                if needs_midnight != bool(re.search(r"Midnight", text, re.IGNORECASE)):
                    continue
                if needs_midnight and needs_spectra != bool(
                    re.search(r"SPECTRA", text, re.IGNORECASE)
                ):
                    continue
                if needs_gigapath != bool(
                    re.search(r"GigaPath", text, re.IGNORECASE)
                ):
                    continue
                if (
                    card["encoder"] == "H-optimus-1"
                    and re.search(r"H-optimus-0", text)
                    and not re.search(r"H-optimus-1", text)
                ):
                    continue
                weak.append(
                    {
                        "id": record["id"],
                        "title": record["title"],
                        "date": record["date"],
                        "status": record["status"],
                        "evaluated": evaluated(record),
                    }
                )
        matches.sort(key=lambda m: (m["date"], m["id"]))
        weak.sort(key=lambda m: (m["date"], m["id"]))
        card["register"] = matches
        card["register_label_matches"] = weak
        card["evaluated_in_register"] = any(
            m["evaluated"] and not m["producer"] for m in matches
        )
        card["evaluated_by_label"] = any(m["evaluated"] for m in weak)
        if not matches and not weak:
            message = "No register record links this card by path, name or run ID, and none names its mask and level."
            if card["kind"] == "tiled":
                card["notes"].append(
                    message
                    + " Tiled cards are intermediates read by the embedding step."
                )
            else:
                card["issues"].append(message)
        elif not matches:
            card["notes"].append(
                f"Not linked by path, name or run ID; {len(weak)} register records name its mask and level (weak match)."
            )
        elif not card["evaluated_in_register"] and card["kind"] == "embedded":
            card["notes"].append(
                "Linked records exist, but none with a comparison result is linked by path, name or run ID."
            )
    return cards


def join_sweep(cards, sweep_csv):
    """Attach October-sweep evidence by mask family and level (not by exact card version)."""
    groups = {}
    if sweep_csv and Path(sweep_csv).exists():
        with open(sweep_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                family = SWEEP_MASKS.get(row.get("mask", ""))
                if not family or row.get("encoder", "").lower() != "virchow2":
                    continue
                key = (family, int(row["level"]))
                group = groups.setdefault(
                    key, {"runs": 0, "finished": 0, "test_auroc": []}
                )
                group["runs"] += 1
                if row.get("status") == "FINISHED":
                    group["finished"] += 1
                with contextlib.suppress(KeyError, ValueError):
                    group["test_auroc"].append(float(row["auroc"]))
    for card in cards:
        group = None
        if (
            card["kind"] == "embedded"
            and card["encoder"] == "Virchow2"
            and card["family"] in SWEEP_MASKS.values()
        ):
            group = groups.get((card["family"], card["level"]))
        if group:
            aurocs = sorted(group["test_auroc"])
            card["sweep"] = {
                "source": os.path.relpath(sweep_csv, ROOT),
                "runs": group["runs"],
                "finished": group["finished"],
                "best_test_auroc": round(aurocs[-1], 4) if aurocs else None,
                "median_test_auroc": round(aurocs[len(aurocs) // 2], 4)
                if aurocs
                else None,
            }
            card["issues"] = [
                i
                for i in card["issues"]
                if not i.startswith("No register record links")
            ]
            card["notes"].append(
                f"Trained in the October seeds 0-2 sweep by mask and level ({group['finished']} finished runs); "
                "the sweep predates later re-publication, so it is not a link to this exact card version."
            )
        else:
            card["sweep"] = None
    return cards


def orphan_producers(cards, records):
    """Register records that look like dataset production but match no card."""
    linked = {m["id"] for card in cards for m in card["register"]}
    out = []
    for record in records:
        if record["id"] in linked or record.get("kind") == "reference":
            continue
        title = record["title"]
        if re.search(
            r"\b(generate|re-embed|publish)\b|embedding production|embedding jobs?|tiling and",
            title,
            re.IGNORECASE,
        ):
            out.append(
                {
                    "id": record["id"],
                    "title": title,
                    "date": record["date"],
                    "status": record["status"],
                }
            )
    return sorted(out, key=lambda r: r["date"])


# --------------------------------------------------------------------------- catalog


CANONICAL_REF = "origin/feat/tiling-values"


def collect(refs, root=ROOT, worktrees=False):
    """Gather every version of every card and choose one canonical version per path.

    Canonical order: this checkout, then CANONICAL_REF, then the ref whose last change
    to the card is newest, then uncommitted copies in other worktrees.
    """
    sources = [(WORKTREE, dict(worktree_cards(root)))]
    listings = {}
    for ref in refs:
        if git("rev-parse", "--verify", "--quiet", ref, check=False).returncode:
            raise ValueError(f"unknown git ref {ref}")
        listings[ref] = ref_listing(ref)
    blobs = read_blobs(b for listing in listings.values() for b in listing.values())
    for ref in refs:
        sources.append((ref, {p: blobs[b] for p, b in listings[ref].items()}))
    extra = other_worktree_cards() if worktrees else []
    sources.extend(extra)
    extra_labels = {label for label, _ in extra}

    paths = sorted({p for _, cards in sources for p in cards})
    head = tracked_in_head([p for p in paths if p in sources[0][1]])
    levels = level_facts()
    catalog = []
    for path in paths:
        texts = {label: cards[path] for label, cards in sources if path in cards}
        present = list(texts)
        if WORKTREE in texts:
            canonical = WORKTREE
        elif CANONICAL_REF in texts:
            canonical = CANONICAL_REF
        else:
            committed = [label for label in present if label not in extra_labels]
            canonical = (
                max(committed, key=lambda ref: last_change(ref, path))
                if committed
                else present[0]
            )
        text = texts[canonical]
        card = parse_card(path, text, levels)
        canonical_runs = set(card["run_ids"])
        versions = {}
        for label, body in texts.items():
            versions.setdefault(body, []).append(label)
        card["versions"] = []
        for body, labels in versions.items():
            runs = sorted(set(RUN_ID.findall(body)))
            card["versions"].append(
                {
                    "canonical": canonical in labels,
                    "sources": labels,
                    "run_ids": runs,
                    "other_runs": sorted(set(runs) - canonical_runs),
                    "placeholders": "<run_id>" in body,
                }
            )
        card["versions"].sort(key=lambda v: (not v["canonical"], -len(v["sources"])))
        card["content"] = text
        card["canonical_source"] = canonical
        card["present_in"] = present
        in_tree = WORKTREE in texts
        card["git"] = (
            "tracked"
            if path in head
            else "untracked"
            if in_tree
            else "missing from working tree"
        )
        if card["git"] == "untracked":
            card["issues"].append(
                "Card exists only as an untracked file in this checkout."
            )
        if not in_tree:
            card["issues"].append(
                f"Card is not in this checkout; canonical version taken from {canonical}."
            )
        divergent = [
            v for v in card["versions"] if not v["canonical"] and v["other_runs"]
        ]
        for version in divergent:
            card["issues"].append(
                "Another version points at different MLflow runs ("
                + ", ".join(r[:8] for r in version["other_runs"])
                + ") on "
                + ", ".join(version["sources"][:4])
                + (" and others" if len(version["sources"]) > 4 else "")
                + "."
            )
        cosmetic = [
            v for v in card["versions"] if not v["canonical"] and not v["other_runs"]
        ]
        if cosmetic:
            card["notes"].append(
                f"{len(cosmetic)} other version(s) differ only in comments, placeholders or "
                "formatting, on "
                + ", ".join(sorted({s for v in cosmetic for s in v["sources"]}))[:300]
                + "."
            )
        catalog.append(card)
    return catalog


def consolidate(cards, root=ROOT, dry_run=False):
    """Write the canonical version of each current-format card missing from this checkout."""
    written, skipped = [], []
    for card in cards:
        if WORKTREE in card["present_in"]:
            continue
        if card["schema"] != "current":
            skipped.append((card["path"], "legacy format"))
            continue
        if card["canonical_source"].startswith("uncommitted in worktree"):
            skipped.append((card["path"], "only uncommitted in another worktree"))
            continue
        target = root / card["path"]
        if target.exists():
            skipped.append((card["path"], "file already exists"))
            continue
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(card["content"], encoding="utf-8")
        written.append((card["path"], card["canonical_source"]))
    return written, skipped


def build(refs, output, register, sweep=DEFAULT_SWEEP, worktrees=False):
    records = load_register(register)
    cards = join_sweep(
        join_register(collect(refs, worktrees=worktrees), records), sweep
    )
    meta = {
        "sources": [WORKTREE, *refs]
        + (["uncommitted cards in other worktrees"] if worktrees else []),
        "register": os.path.relpath(register, output),
        "orphan_producers": orphan_producers(cards, records),
        "head": git("rev-parse", "--short", "HEAD", check=False).stdout.strip(),
    }
    output.mkdir(parents=True, exist_ok=True)
    lines = "".join(
        json.dumps(card, ensure_ascii=False, separators=(",", ":")) + "\n"
        for card in cards
    )
    write_atomic(output / "datasets.jsonl", lines)
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(DATA_MARKER) != 1:
        raise ValueError(f"{TEMPLATE} must contain exactly one {DATA_MARKER}")
    payload = json.dumps({"cards": cards, "meta": meta}, ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    write_atomic(output / "index.html", template.replace(DATA_MARKER, payload))
    return cards, meta


def write_atomic(destination, content):
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False
    ) as handle:
        handle.write(content)
        temporary = Path(handle.name)
    temporary.replace(destination)


def summary(cards, meta):
    sources = meta["sources"]
    shown = (
        ", ".join(sources)
        if len(sources) <= 4
        else f"{len(sources) - 1} sources incl. {sources[1]}"
    )
    lines = [f"{len(cards)} dataset cards from {shown}"]

    def count(label, predicate):
        hits = [c["id"] for c in cards if predicate(c)]
        lines.append(f"  {label}: {len(hits)}")
        return hits

    count("not in this checkout", lambda c: WORKTREE not in c["present_in"])
    count("untracked in this checkout", lambda c: c["git"] == "untracked")
    count("legacy format", lambda c: c["schema"] == "legacy")
    count(
        "with another version pointing at different runs",
        lambda c: any(not v["canonical"] and v["other_runs"] for v in c["versions"]),
    )
    count(
        "without train/val/test split", lambda c: c["split_state"] != "train/val/test"
    )
    count("not linked by path, name or run ID", lambda c: not c["register"])
    count(
        "not linked at all (no label match either)",
        lambda c: not c["register"] and not c["register_label_matches"],
    )
    count(
        "embedded cards with no evaluation evidence (register or sweep)",
        lambda c: (
            c["kind"] == "embedded"
            and not c["evaluated_in_register"]
            and not c["evaluated_by_label"]
            and not c["sweep"]
        ),
    )
    lines.append(
        f"  production records without a card: {len(meta['orphan_producers'])}"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build", "check", "consolidate"))
    parser.add_argument(
        "--ref", action="append", default=[], help="git ref whose cards to include"
    )
    parser.add_argument(
        "--all-refs",
        action="store_true",
        help="include every local and remote branch, and uncommitted cards in other worktrees",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="consolidate: only list files"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument(
        "--sweep",
        type=Path,
        default=DEFAULT_SWEEP,
        help="October sweep runs CSV (evidence by mask and level)",
    )
    args = parser.parse_args()
    refs = list(dict.fromkeys([*args.ref, *(all_refs() if args.all_refs else [])]))
    try:
        if args.command == "build":
            cards, meta = build(
                refs,
                args.output.resolve(),
                args.register.resolve(),
                args.sweep,
                worktrees=args.all_refs,
            )
            print(summary(cards, meta))
            print(
                f"Wrote {args.output / 'datasets.jsonl'} and {args.output / 'index.html'}"
            )
        elif args.command == "consolidate":
            written, skipped = consolidate(
                collect(refs, worktrees=args.all_refs), dry_run=args.dry_run
            )
            verb = "Would write" if args.dry_run else "Wrote"
            for path, source in written:
                print(f"{verb} {path} (from {source})")
            for path, reason in skipped:
                print(f"Skipped {path}: {reason}")
            print(f"{len(written)} cards {verb.lower()}, {len(skipped)} skipped")
        else:
            records = load_register(args.register.resolve())
            cards = join_sweep(
                join_register(collect(refs, worktrees=args.all_refs), records),
                args.sweep,
            )
            meta = {
                "sources": [WORKTREE, *refs],
                "orphan_producers": orphan_producers(cards, records),
            }
            print(summary(cards, meta))
            for card in cards:
                for issue in card["issues"]:
                    print(f"{card['id']}: {issue}")
                for note in card["notes"]:
                    print(f"{card['id']}: note: {note}")
            for record in meta["orphan_producers"]:
                print(
                    f"{record['id']}: production record with no matching card ({record['title']})"
                )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"dataset catalog: {exc}\n")


if __name__ == "__main__":
    main()
