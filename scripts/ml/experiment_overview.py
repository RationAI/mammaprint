#!/usr/bin/env python3
"""Maintain the experiment register and build its offline HTML overview."""

import argparse
import fcntl
import json
import math
import os
import posixpath
import re
import sys
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIRECTORY = ROOT / "outputs" / "experiment-overview"
TEMPLATE = Path(__file__).with_suffix(".html")
DATA_MARKER = "__EXPERIMENT_RECORDS_JSON__"
STATUSES = {
    "completed",
    "in_progress",
    "prepared",
    "awaiting_approval",
    "blocked",
    "planned",
}
VERDICTS = {"improved", "no_clear_gain", "worse", "mixed", "descriptive", "pending"}
RECORD_KINDS = {"experiment", "reference"}
TRACKING_KINDS = {"mlflow_run", "mlflow_report", "cluster_report", "cluster_job"}
SCORE_COHORTS = {"archived_val_304", "record_grouped_oof_v1"}
FACTORS = {
    "mask",
    "magnification",
    "field of view",
    "training",
    "embedding",
    "data",
    "evaluation",
    "review",
    "quality control",
    "augmentation",
    "other",
}
LOCAL_LINK_ROOTS = {"outputs", "scripts", "configs", "docs", "ml", "preprocessing"}
RECORD_ID = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
EXPERIMENT_NUMBER = re.compile(r"E([0-9]+)", re.IGNORECASE)


def object_fields(value, context, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing:
        raise ValueError(f"{context} missing {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"{context} has unknown fields {', '.join(sorted(extra))}")
    return value


def nonempty_string(value, context):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a nonempty string")
    return value


def choice(value, context, choices):
    if nonempty_string(value, context) not in choices:
        raise ValueError(f"{context} must be one of {', '.join(sorted(choices))}")


def array(value, context, minimum=0):
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"{context} must be an array with at least {minimum} items")
    return value


def validate_id(value, context):
    if not RECORD_ID.fullmatch(nonempty_string(value, context)):
        raise ValueError(
            f"{context} must be alphanumeric, with optional internal hyphens"
        )


def validate_link(value, context):
    url = nonempty_string(value, context)
    if url != url.strip() or re.search(r"[\\\x00-\x1f\x7f]", url):
        raise ValueError(f"{context} has invalid whitespace, controls, or backslashes")
    parts = urlsplit(url)
    if parts.scheme == "https" and url.startswith("https://"):
        if parts.hostname and parts.username is None and parts.password is None:
            return
        raise ValueError(f"{context} must have an HTTPS host and no credentials")
    path = unquote(parts.path)
    if parts.scheme or parts.netloc or path.startswith("/") or "\\" in path:
        raise ValueError(f"{context} must be HTTPS or a relative project link")
    target = posixpath.normpath(posixpath.join("outputs/experiment-overview", path))
    if target.split("/", 1)[0] not in LOCAL_LINK_ROOTS:
        raise ValueError(f"{context} points outside the project artifact directories")
    if any(part.startswith(".") for part in target.split("/")):
        raise ValueError(f"{context} points to a hidden path")


def number(value, context, minimum, maximum=math.inf):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"{context} is too large to represent in the browser") from exc
    if not finite or not minimum <= value <= maximum:
        interval = (
            f"at least {minimum}"
            if maximum == math.inf
            else f"in [{minimum}, {maximum}]"
        )
        raise ValueError(f"{context} must be a finite number {interval}")


def validate_score(value, context):
    score = object_fields(
        value,
        context,
        ("label", "cohort", "source_url"),
        ("auroc", "index_mae", "delta_auroc", "baseline", "delta_auroc_ci"),
    )
    nonempty_string(score["label"], f"{context}.label")
    choice(score["cohort"], f"{context}.cohort", SCORE_COHORTS)
    validate_link(score["source_url"], f"{context}.source_url")
    if "auroc" not in score and "index_mae" not in score:
        raise ValueError(f"{context} must contain auroc or index_mae")
    if "auroc" in score:
        number(score["auroc"], f"{context}.auroc", 0, 1)
    if "index_mae" in score:
        number(score["index_mae"], f"{context}.index_mae", 0)
    if "baseline" in score:
        nonempty_string(score["baseline"], f"{context}.baseline")
    if "delta_auroc" in score:
        if "baseline" not in score:
            raise ValueError(f"{context}.delta_auroc requires baseline")
        number(score["delta_auroc"], f"{context}.delta_auroc", -1, 1)
    if "delta_auroc_ci" in score:
        if "delta_auroc" not in score:
            raise ValueError(f"{context}.delta_auroc_ci requires delta_auroc")
        ci_context = f"{context}.delta_auroc_ci"
        bounds = array(score["delta_auroc_ci"], ci_context)
        if len(bounds) != 2:
            raise ValueError(f"{ci_context} must contain two bounds")
        low, high = bounds
        number(low, f"{ci_context}[0]", -1, 1)
        number(high, f"{ci_context}[1]", -1, 1)
        if low > high:
            raise ValueError(f"{ci_context} bounds must be in ascending order")


def validate_record(value):
    record = object_fields(
        value,
        "record",
        (
            "id",
            "date",
            "title",
            "status",
            "description",
            "data",
            "comparisons",
            "links",
        ),
        ("outcome", "decision", "kind", "tracking", "scores"),
    )
    validate_id(record["id"], "id")
    entered_date = nonempty_string(record["date"], "date")
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", entered_date):
        raise ValueError("date must have the form YYYY-MM-DD")
    date.fromisoformat(entered_date)
    for field in ("title", "description", "outcome", "decision"):
        if field in record:
            nonempty_string(record[field], field)
    choice(record["status"], "status", STATUSES)
    if "kind" in record:
        choice(record["kind"], "kind", RECORD_KINDS)
    data = object_fields(record["data"], "data", ("source", "split"))
    for field in ("source", "split"):
        nonempty_string(data[field], f"data.{field}")

    for index, value in enumerate(array(record["comparisons"], "comparisons")):
        context = f"comparisons[{index}]"
        comparison = object_fields(
            value,
            context,
            ("baseline", "changes", "held_fixed", "verdict", "result"),
            ("baseline_id", "baseline_url"),
        )
        for field in ("baseline", "held_fixed", "result"):
            nonempty_string(comparison[field], f"{context}.{field}")
        choice(comparison["verdict"], f"{context}.verdict", VERDICTS)
        if "baseline_id" in comparison:
            validate_id(comparison["baseline_id"], f"{context}.baseline_id")
        if "baseline_url" in comparison:
            validate_link(comparison["baseline_url"], f"{context}.baseline_url")
        for offset, edit in enumerate(
            array(comparison["changes"], f"{context}.changes", 1)
        ):
            path = f"{context}.changes[{offset}]"
            change = object_fields(edit, path, ("factor", "from", "to"))
            choice(change["factor"], f"{path}.factor", FACTORS)
            for field in ("from", "to"):
                nonempty_string(change[field], f"{path}.{field}")
            if change["from"].strip() == change["to"].strip():
                raise ValueError(f"{path}.from and .to must describe a change")

    for index, value in enumerate(array(record["links"], "links", 1)):
        context = f"links[{index}]"
        link = object_fields(value, context, ("label", "url"))
        nonempty_string(link["label"], f"{context}.label")
        validate_link(link["url"], f"{context}.url")
    for index, value in enumerate(array(record.get("tracking", []), "tracking")):
        context = f"tracking[{index}]"
        link = object_fields(value, context, ("kind", "label", "url"))
        choice(link["kind"], f"{context}.kind", TRACKING_KINDS)
        nonempty_string(link["label"], f"{context}.label")
        validate_link(link["url"], f"{context}.url")
    for index, value in enumerate(array(record.get("scores", []), "scores")):
        validate_score(value, f"scores[{index}]")
    return record


def validate_baselines(rows, path):
    for key, (line, record) in rows.items():
        for index, comparison in enumerate(record["comparisons"]):
            if "baseline_id" not in comparison:
                continue
            baseline_id = comparison["baseline_id"]
            context = f"{path}:{line + 1}: comparisons[{index}].baseline_id"
            if baseline_id.casefold() == key:
                raise ValueError(f"{context} cannot refer to this record")
            if baseline_id.casefold() not in rows:
                raise ValueError(f"{context} refers to unknown record {baseline_id}")


def read_database(path, *, allow_missing=False):
    if allow_missing and not path.exists():
        return [], {}
    with path.open(encoding="utf-8") as handle:
        lines = list(handle)
    rows = {}
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = validate_record(json.loads(line))
            key = record["id"].casefold()
            if key in rows:
                raise ValueError(f"duplicate experiment ID {record['id']}")
            rows[key] = (index, record)
        except ValueError as exc:
            raise ValueError(f"{path}:{index + 1}: {exc}") from exc
    validate_baselines(rows, path)
    return lines, rows


def sort_key(record):
    number = EXPERIMENT_NUMBER.fullmatch(record["id"])
    return (bool(number), int(number[1]) if number else 0, record["date"])


def render(records):
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(DATA_MARKER) != 1:
        raise ValueError(f"{TEMPLATE} must contain exactly one {DATA_MARKER}")
    data = json.dumps(sorted(records, key=sort_key, reverse=True), ensure_ascii=False)
    # Prevent any record content from closing the HTML data script element.
    return template.replace(DATA_MARKER, data.replace("<", r"\u003c"))


@contextmanager
def locked_directory(path, *, exclusive):
    # Both files are replaced atomically. The directory's inode stays stable
    # across updates and can be locked without keeping a lock file around.
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(descriptor)


@contextmanager
def staged_write(destination, content):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        yield temporary
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def update_database(database, html, lines, rows, record, *, replace):
    key = record["id"].casefold()
    encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    if replace:
        if key not in rows:
            raise ValueError(f"experiment ID {record['id']} is missing. Use add first")
        index, old = rows[key]
        if old["id"] != record["id"]:
            raise ValueError(
                f"update must preserve the existing ID spelling {old['id']}"
            )
        lines[index] = encoded
    else:
        if key in rows:
            raise ValueError(f"experiment ID {record['id']} already exists. Use update")
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        index = len(lines)
        lines.append(encoded)
    rows[key] = (index, record)
    validate_baselines(rows, database)
    page = render(value for _, value in rows.values())
    with (
        staged_write(database, "".join(lines)) as staged_database,
        staged_write(html, page) as staged_html,
    ):
        staged_database.replace(database)
        try:
            staged_html.replace(html)
        except OSError as exc:
            raise OSError(
                "the record was saved; run build to refresh the page"
            ) from exc


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="regenerate index.html")
    commands.add_parser("validate", help="check the register")
    show = commands.add_parser("show", help="print one record as JSON")
    show.add_argument("id")
    for name in ("add", "update"):
        action = commands.add_parser(
            name, help=f"{name} one record and rebuild the page"
        )
        action.add_argument("record", help="path to a JSON record, or - for stdin")
    args = parser.parse_args()
    directory = args.directory.resolve()
    database = directory / "experiments.jsonl"
    html = directory / "index.html"
    mutating = args.command in {"add", "update"}

    try:
        if mutating:
            source = (
                sys.stdin.read()
                if args.record == "-"
                else Path(args.record).read_text(encoding="utf-8")
            )
            record = validate_record(json.loads(source))
        if args.command == "add":
            directory.mkdir(parents=True, exist_ok=True)
        with locked_directory(directory, exclusive=mutating or args.command == "build"):
            lines, rows = read_database(database, allow_missing=args.command == "add")
            if args.command == "show":
                key = args.id.casefold()
                if key not in rows:
                    raise ValueError(f"experiment ID {args.id} is missing")
                print(json.dumps(rows[key][1], indent=2, ensure_ascii=False))
            elif args.command == "validate":
                print(f"Validated {len(rows)} experiments in {database}")
            elif args.command == "build":
                with staged_write(
                    html, render(value for _, value in rows.values())
                ) as staged:
                    staged.replace(html)
                print(f"Built {html} with {len(rows)} experiments")
            else:
                update_database(
                    database,
                    html,
                    lines,
                    rows,
                    record,
                    replace=args.command == "update",
                )
                print(f"Saved {record['id']} and rebuilt {html}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"experiment overview: {exc}\n")


if __name__ == "__main__":
    cli()
