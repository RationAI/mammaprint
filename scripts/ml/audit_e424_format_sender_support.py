"""Reproduce E312 and audit exact sender-by-side overlap on 2025 training OOF."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import numpy as np


LOCK_SHA = "19d3ccde2be27cf2daeb6e2f547fed7d41ba19eda8cedf8344c2cb1a5596fe68"
ARMS = ("calibrated_l2", "l2_plus_l1_plus_l4", "conditional_l2_l1_l4")
SIDES = ("Recorded positive", "Recorded negative")
FORMATS = ("MRXS", "TIFF")
LINKS = ("Linked", "Missing source value", "No exact workbook record")
COHORTS = ("primary", "strict")


@dataclass(frozen=True)
class Slide:
    family: str
    side: str
    format: str
    sender: str
    link: str
    wrong: bool
    strict: bool

    @property
    def stratum(self):
        return (self.sender, self.side)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(path, digest, *, private=False):
    require(
        not path.is_symlink() and (not private or path.stat().st_mode & 0o077 == 0)
        and sha(path) == digest, f"Source pin or access mode disagrees for {path.name}",
    )
    return path


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, strict=True))


def load(args, pins):
    crosswalk_pin = pins["e141_crosswalk_and_independent_repeat"]
    oof_pin = pins["e102_prediction_and_independent_repeat"]
    for path in (args.crosswalk, args.crosswalk_repeat):
        pinned(path, crosswalk_pin, private=True)
    for path in (args.predictions, args.prediction_repeat):
        pinned(path, oof_pin, private=True)
    reference = read_csv(pinned(args.e36, pins["e36_original_oof"], private=True))
    docs = {}
    for key in ("e102_managed_manifest", "e312_marginals", "e143_sender_freeze",
                "e143_sender_aggregate", "e389_verification", "e389_sender_aggregate"):
        docs[key] = json.loads(pinned(getattr(args, key), pins[key], private=key.endswith("freeze")).read_text())
    manifest = docs["e102_managed_manifest"]
    require(
        manifest["artifacts"]["predictions.private.npz"] == oof_pin
        and manifest["e36_oof_reference_sha256"] == pins["e36_original_oof"]
        and manifest["archived_validation_evaluated"] is manifest["test_evaluated"] is False
        and manifest["scope"] == "sealed_e36_cm5_grouped_training_only",
        "Expected the original checksum-pinned training-only E102 manifest",
    )
    freeze = docs["e143_sender_freeze"]
    report = docs["e143_sender_aggregate"]
    verification = docs["e389_verification"]
    require(
        freeze["crosswalk_sha256"] == report["source_crosswalk_sha256"] == crosswalk_pin
        and report["protected_metadata_freeze_sha256"] == pins["e143_sender_freeze"]
        and verification["result_sha256"] == pins["e389_sender_aggregate"]
        and verification["e143_site_points_and_paired_intervals_exact"]
        and docs["e389_sender_aggregate"]["source_reports_sha256"]["E143"] == pins["e143_sender_aggregate"],
        "E143/E389 evidence does not bind the same sender cache",
    )
    linked = read_csv(args.crosswalk)
    by_id = {row["slide_id"]: row for row in linked}
    with np.load(args.predictions, allow_pickle=False) as oof:
        ids = oof["slides"].tolist()
        families = oof["families"].tolist()
        folds = oof["folds"].tolist()
        labels = oof["labels"]
        scores = {arm: oof[arm] for arm in ARMS}
    require(
        len(ids) == len(set(ids)) == len(linked) == len(by_id) == len(reference) == 1428
        and set(ids) == set(by_id) and ids == [row["slide_id"] for row in reference]
        and len(set(families)) == 1413 and set(folds) == {1, 2, 3, 4, 5}
        and folds == [int(by_id[slide]["fold"]) for slide in ids]
        and folds == [int(row["fold"]) for row in reference],
        "Original slide, normalized-family or fold membership mismatch",
    )
    require(
        np.array_equal(labels, [float(row["y"]) for row in reference])
        and all(np.array_equal(scores[arm], [float(row[arm]) for row in reference]) for arm in ARMS[:2])
        and all(np.isfinite(values).all() for values in (labels, *scores.values())),
        "Exact recorded continuous index or original E36 arm predictions disagree",
    )
    domains = [by_id[slide]["lab_id"] for slide in ids]
    states = [by_id[slide]["link_status"] for slide in ids]
    assignments = json.dumps(list(zip(ids, families, folds, domains, strict=True)), separators=(",", ":")).encode()
    require(
        hashlib.sha256(assignments).hexdigest() == freeze["private_ordered_group_assignments_sha256"]
        and len({domain for domain in domains if domain}) == freeze["confirmable_institutions"]
        and dict(Counter(states)) == freeze["link_status_counts"]
        and all(
            state in LINKS and (state == "Linked") == bool(sender)
            and (not sender or re.fullmatch(r"S[0-9]{3}", sender))
            for sender, state in zip(domains, states, strict=True)
        ),
        "E143 sender assignments or link-state rules disagree",
    )
    rows = []
    for i, slide in enumerate(ids):
        record = by_id[slide]
        year = int(record["record_year"])
        require(year == int(families[i].split("/", 1)[0]), "Accession family year disagrees")
        if year != 2025 or abs(labels[i]) < 0.30:
            continue
        positive = labels[i] >= 0
        wrong = tuple((scores[arm][i] >= 0) != positive for arm in ARMS)
        require(record["format"] in FORMATS, "Unrecognized format in frozen 2025 scope")
        rows.append(Slide(
            families[i], SIDES[0] if positive else SIDES[1], record["format"],
            domains[i], states[i], bool(wrong[0]), bool(all(wrong) or not any(wrong)),
        ))
    return rows, docs["e312_marginals"]


def measures(rows):
    wrong = Counter(row.family for row in rows if row.wrong)
    return {
        "slides": len(rows),
        "wrong": sum(wrong.values()),
        "families": len({row.family for row in rows}),
        "wrong_families": len(wrong),
        "correct_families": len({row.family for row in rows if not row.wrong}),
        "max_wrong_slides_in_one_family": max(wrong.values(), default=0),
    }


def by_side_format(rows):
    return {
        side: {fmt: measures([row for row in rows if row.side == side and row.format == fmt])
               for fmt in FORMATS}
        for side in SIDES
    }


def assess(rows, keys):
    kept = [row for row in rows if row.stratum in keys]
    format_cells = {
        key: {fmt: measures([row for row in kept if row.stratum == key and row.format == fmt])
              for fmt in FORMATS}
        for key in sorted(keys)
    }
    return {
        "sender_side_strata": len(keys),
        "senders": len({key[0] for key in keys}),
        "overall": measures(kept),
        "by_side_format": by_side_format(kept),
        "by_side": {
            side: {
                "sender_side_strata": sum(k[1] == side for k in keys),
                "overall": measures([row for row in kept if row.side == side]),
            }
            for side in SIDES
        },
        "format_cells_meeting_interval_floor": sum(
            cell["wrong_families"] >= 5 and cell["correct_families"] >= 10
            for entry in format_cells.values() for cell in entry.values()
        ),
        "format_cells": len(keys) * 2,
    }, format_cells


def pos_support(rows):
    groups = defaultdict(set)
    for row in rows:
        if row.sender:
            groups[row.stratum].add(row.format)
    return {key for key, formats in groups.items() if formats == set(FORMATS)}


def stratified_difference(format_cells, primary_cells, side):
    weights = {
        key: sum(cell["slides"] for cell in formats.values())
        for key, formats in primary_cells.items() if key[1] == side
    }
    if not weights:
        return None
    risks = {
        fmt: sum(weight * format_cells[key][fmt]["wrong"] / format_cells[key][fmt]["slides"]
                 for key, weight in weights.items()) / sum(weights.values())
        for fmt in FORMATS
    }
    return risks["MRXS"] - risks["TIFF"]


def sqlite_check(cohorts, keys, figures, cells, weights):
    """Reconstruct overlap and rational contrasts from a separate relational count."""
    with sqlite3.connect(":memory:") as db:
        db.execute("create table slides(arm text, family text, side text, fmt text, sender text, wrong integer)")
        db.executemany("insert into slides values (?, ?, ?, ?, ?, ?)", (
            (arm, row.family, row.side, row.format, row.sender, int(row.wrong))
            for arm, rows in cohorts.items() for row in rows
        ))
        relation = dict.fromkeys(COHORTS)
        for arm in COHORTS:
            overlap = set(db.execute(
                """select sender, side from slides where arm=? and sender!=''
                   group by sender, side having count(distinct fmt)=2""", (arm,),
            ))
            require(overlap == keys[arm], "SQLite independently found different sender overlap")
        db.execute(
            """create view common as
               select sender, m.side from (
                 select sender, side, arm from slides where sender!=''
                 group by sender, side, arm having count(distinct fmt)=2
               ) m group by sender, m.side having count(*)=2"""
        )
        for arm in COHORTS:
            count = db.execute(
                """select count(*), count(distinct family), sum(wrong),
                   count(distinct case when wrong then family end)
                   from slides s join common c using(sender, side) where arm=?""", (arm,),
            ).fetchone()
            require(
                [count[0], count[1], count[2] or 0, count[3]]
                == [figures[arm]["overall"][k] for k in ("slides", "families", "wrong", "wrong_families")],
                "SQLite common-support slide/family counts differ",
            )
            relation[arm] = {
                ((sender, side), fmt): (n, wrong, nf, nw, nc)
                for sender, side, fmt, n, wrong, nf, nw, nc in db.execute(
                    """select sender, side, fmt, count(*), sum(wrong), count(distinct family),
                              count(distinct case when wrong then family end),
                              count(distinct case when not wrong then family end)
                       from slides s join common c using(sender, side) where arm=?
                       group by sender, side, fmt""", (arm,),
                )
            }
            require(
                relation[arm] == {
                    (key, fmt): tuple(info[name] for name in (
                        "slides", "wrong", "families", "wrong_families", "correct_families",
                    )) for key, formats in cells[arm].items() for fmt, info in formats.items()
                },
                "Independent sender-side-format family support counts disagree",
            )
        independent = {}
        shared = list(db.execute("select sender, side from common order by sender, side"))
        for arm in COHORTS:
            side_results = {}
            for side in SIDES:
                running = Fraction(0)
                total = 0
                for key in (key for key in shared if key[1] == side):
                    weight = sum(relation["primary"][key, fmt][0] for fmt in FORMATS)
                    n0, w0, *_ = relation[arm][key, "MRXS"]
                    n1, w1, *_ = relation[arm][key, "TIFF"]
                    running += weight * (Fraction(w0, n0) - Fraction(w1, n1))
                    total += weight
                side_results[side] = running / total if total else None
            standardized = (
                sum(weights[side] * side_results[side] for side in SIDES)
                if all(value is not None for value in side_results.values()) else None
            )
            independent[arm] = (side_results, standardized)
        return independent


def analyze(rows, earlier):
    cohorts = {"primary": rows, "strict": [row for row in rows if row.strict]}
    keys, support, figures, cells = {}, {}, {}, {}
    for arm, selected in cohorts.items():
        E312 = {row["side"]: row["formats"] for row in earlier[arm]["strata"] if row["year"] == 2025}
        require(by_side_format(selected) == E312, "E312 2025 format/side marginals disagree")
        require(measures(selected)["slides"] == earlier[arm]["common_support_rows"]
                and measures(selected)["families"] == earlier[arm]["common_support_families"],
                "E312 2025 marginal cohort size disagrees")
        keys[arm] = pos_support(selected)
        confirmed = [row for row in selected if row.sender]
        own, _ = assess(selected, keys[arm])
        require(own["overall"]["wrong_families"] <= earlier[arm]["common_support_wrong"],
                "Retained errors exceed marginal errors")
        support[arm] = {
            "e312_2025": measures(selected),
            "sender_confirmed": measures(confirmed),
            "sender_unconfirmed": measures([row for row in selected if not row.sender]),
            "link_status_side_format": {
                state: by_side_format([row for row in selected if row.link == state]) for state in LINKS
            },
            "confirmed_distinct_senders": len({row.sender for row in confirmed}),
            "confirmed_sender_side_strata": len({row.stratum for row in confirmed}),
            "confirmable_single_format_strata_by_format": {
                fmt: len({row.stratum for row in confirmed if row.format == fmt} - keys[arm]) for fmt in FORMATS
            },
            "own_both_format_support": own,
        }
    shared = keys["primary"] & keys["strict"]
    for arm, selected in cohorts.items():
        figures[arm], cells[arm] = assess(selected, shared)
        support[arm]["shared_both_format_support"] = figures[arm]
    weights = dict(zip(SIDES, (Fraction(88, 194), Fraction(106, 194)), strict=True))
    require(
        all(abs(float(weights[row["side"]]) - row["weight"]) < 1e-14 and row["year"] == 2025
            for row in earlier["common_support_weights_primary_pool"]),
        "Prespecified E312 side weights changed",
    )
    independent = sqlite_check(cohorts, keys, figures, cells, weights)
    for arm in COHORTS:
        diffs = {side: stratified_difference(cells[arm], cells["primary"], side) for side in SIDES}
        standardized = (
            sum(float(weights[side]) * diffs[side] for side in SIDES)
            if all(value is not None for value in diffs.values()) else None
        )
        independent_sides, independent_combined = independent[arm]
        for actual, expected in (*zip(diffs.values(), independent_sides.values(), strict=True),
                                 (standardized, independent_combined)):
            require((actual is None and expected is None)
                    or (expected is not None and abs(actual - float(expected)) < 1e-14),
                    "Independent exact rational contrast disagrees")
        support[arm]["descriptive_mrxs_minus_tiff_pp"] = {
            "by_side": {side: None if value is None else 100 * value for side, value in diffs.items()},
            "sign_standardized": None if standardized is None else 100 * standardized,
        }
        require(
            not shared or figures[arm]["format_cells_meeting_interval_floor"] < figures[arm]["format_cells"],
            "Unexpected family support beyond the fixed E312 marginal error ceiling",
        )
    return {
        "experiment": "E424",
        "recorded_year": 2025,
        "e312_2025_format_side_marginals_exact": True,
        "ordered_e143_sender_assignment_exact": True,
        "original_e36_scalars_folds_and_scores_exact": True,
        "pinned_e102_all_three_prediction_arrays_exact": True,
        "sender_role_only_is_not_a_confirmed_identity": True,
        "both_format_strata_common_to_primary_and_strict": len(shared),
        "fixed_side_weights": {side: float(weight) for side, weight in weights.items()},
        "cohorts": support,
        "independent_sqlite_counts_and_rational_contrasts_agree": True,
        "family_interval": None,
        "family_interval_minimum_wrong_and_correct_families_each_cell": [5, 10],
        "unseen_archived_or_held_test_rows_opened": 0,
        "model_fits": 0,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock", "crosswalk", "crosswalk_repeat", "predictions", "prediction_repeat", "e36",
        "e102_managed_manifest", "e312_marginals", "e143_sender_freeze", "e143_sender_aggregate",
        "e389_verification", "e389_sender_aggregate", "output",
    ):
        cli.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = cli.parse_args()
    lock = json.loads(pinned(args.lock, LOCK_SHA).read_text())
    rows, prior = load(args, lock["inputs_sha256"])
    result = analyze(rows, prior)
    result["protocol_sha256"] = LOCK_SHA
    result["inputs_sha256"] = lock["inputs_sha256"]
    result["worker_sha256"] = sha(Path(__file__))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
