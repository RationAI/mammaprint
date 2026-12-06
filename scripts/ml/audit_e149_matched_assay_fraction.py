"""Match strong-index errors to controls before reading assay fraction values."""

import argparse
import ast
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest

from preprocessing.slide_statistics import file_digest


SOURCE_SHA = "cb4de519c581b151ea454c1cd6e3dcf84e0a641b8aa097416d62ae020822808a"
RECEIPT_SHA = "96fc439a84e4befd0c4e07fe35212af0978b9071091832840c0a3752a7251ad8"
PROTOCOL_SHA = "3deac2c6827ea85fc5ec3cb94d5eb81b9e35af2eb39cc97081f32882a9f0a7d8"
SIDES = ("Recorded positive", "Recorded negative")
FORMATS = ("MRXS", "TIFF")
CALIPERS = (0.08, 0.04)
PRECISION = 10**9


@dataclass(frozen=True)
class MatchRow:
    position: int
    key: str
    family: str
    side: str
    wrong: bool
    magnitude: float
    year: int
    format: str
    verified_year: bool
    fraction_available: bool

    @property
    def domain(self):
        return (self.year, self.format)


@dataclass(frozen=True)
class Edge:
    wrong: MatchRow
    correct: MatchRow
    distance: int


def sealed(path, sha):
    if path.is_symlink() or file_digest(path) != sha:
        raise ValueError(f"Changed sealed input {path.name}")
    return path


def source_projection(path, receipt_path):
    """Reuse the sealed E141 exact join without any rowwise writers."""
    raw = sealed(path, SOURCE_SHA).read_text()
    receipt = json.loads(sealed(receipt_path, RECEIPT_SHA).read_bytes())
    tree = ast.parse(raw, filename=str(path))
    nodes = tree.body
    begin = next(
        i
        for i, node in enumerate(nodes)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "REPORTS" for t in node.targets)
    )
    end = next(
        i
        for i, node in enumerate(nodes)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "sites" for t in node.targets)
    )
    imports = [n for n in nodes[:begin] if isinstance(n, (ast.Import, ast.ImportFrom))]
    # The SHA-pinned prefix stops after in-memory `linked` and before any outputs.
    scope = globals().copy()
    code = ast.Module(body=imports + nodes[begin:end], type_ignores=[])
    exec(compile(code, str(path), "exec"), scope)
    linked = scope["linked"]
    labels = scope["labels"]
    if (
        len(linked) != 1428
        or len(labels) != len(linked)
        or receipt["strong_threshold_absolute_recorded_index"] != 0.30
    ):
        raise ValueError("E141 development scope changed")
    return linked, labels


def match_projection(linked, labels):
    rows = [
        MatchRow(
            i,
            row["slide"],
            row["family"],
            row["side"],
            row["primary_wrong"],
            abs(float(labels[i])),
            row["record_year"],
            row["format"],
            row["sheet_year"] == row["record_year"],
            row["tumor_cell_fraction"] is not None,
        )
        for i, row in enumerate(linked)
        if row["strong"]
    ]
    actual = Counter((r.side, r.wrong) for r in rows)
    expected = dict(
        zip(
            ((s, w) for s in SIDES for w in (True, False)),
            (16, 171, 23, 223),
            strict=True,
        )
    )
    if actual != expected or any(r.magnitude < 0.30 for r in rows):
        raise ValueError("The known 433-row E141 cohort or wrong-sign counts changed")
    return rows


def eligible_rows(rows):
    labels = defaultdict(set)
    for row in rows:
        labels[row.family].add((row.side, row.wrong))
    conflicts = {key for key, roles in labels.items() if len(roles) > 1}
    filtered, audit = [], {}
    for side in SIDES:
        audit[side] = {}
        for wrong in (True, False):
            original = [row for row in rows if row.side == side and row.wrong == wrong]
            unambiguous = [row for row in original if row.family not in conflicts]
            known = [row for row in unambiguous if row.fraction_available]
            eligible = [r for r in known if r.verified_year and r.format in FORMATS]
            filtered.extend(eligible)
            audit[side]["wrong" if wrong else "correct"] = {
                "initial_rows": len(original),
                "initial_families": len({r.family for r in original}),
                "initial_missing_fraction_rows": sum(
                    not r.fraction_available for r in original
                ),
                "cross_role_or_sign_family_excluded_rows": len(original)
                - len(unambiguous),
                "missing_fraction_excluded_rows_after_family_check": len(unambiguous)
                - len(known),
                "unverified_year_or_unknown_format_excluded_rows_after_tcf_check": len(
                    known
                )
                - len(eligible),
                "eligible_rows": len(eligible),
                "eligible_families": len({r.family for r in eligible}),
            }
    return filtered, audit, len(conflicts)


def eligible_edges(rows, side, caliper):
    wrong = sorted((r for r in rows if r.side == side and r.wrong), key=lambda r: r.key)
    correct = sorted(
        (r for r in rows if r.side == side and not r.wrong), key=lambda r: r.key
    )
    edges = {}
    limit = round(caliper * PRECISION)
    for a in wrong:
        for b in correct:
            distance = round(abs(a.magnitude - b.magnitude) * PRECISION)
            key = (a.family, b.family)
            if (
                a.domain == b.domain
                and distance <= limit
                and (key not in edges or distance < edges[key].distance)
            ):
                edges[key] = Edge(a, b, distance)
    return sorted({r.family for r in wrong}), sorted({r.family for r in correct}), edges


def optimum(wrong, correct, costs, max_distance):
    n = len(wrong)
    if not n:
        return 0, 0
    penalty = n * max_distance + 1
    cost = np.full((n, len(correct) + n), np.inf)
    cost[:, len(correct) :] = penalty
    for i, a in enumerate(wrong):
        for j, b in enumerate(correct):
            if (a, b) in costs:
                cost[i, j] = costs[a, b].distance
    rows, cols = linear_sum_assignment(cost)
    real = cols < len(correct)
    return int(real.sum()), int(cost[rows[real], cols[real]].sum())


def match_side(rows, side, caliper):
    wrong, correct, edges = eligible_edges(rows, side, caliper)
    limit = round(caliper * PRECISION)
    target = optimum(wrong, correct, edges, limit)
    initial = target
    matched = []
    for i, a in enumerate(wrong):
        # Resolve global ties lexicographically while retaining the exact optimum.
        for b in [c for c in correct if (a, c) in edges] + [None]:
            remaining = [c for c in correct if c != b]
            edge = None if b is None else edges[a, b]
            matched_now = int(edge is not None)
            distance = edge.distance if edge else 0
            goal = (target[0] - matched_now, target[1] - distance)
            if optimum(wrong[i + 1 :], remaining, edges, limit) != goal:
                continue
            if edge:
                matched.append(edge)
            correct, target = remaining, goal
            break
        else:
            raise AssertionError(
                "No deterministic completion preserves matching optimum"
            )
    if (len(matched), sum(e.distance for e in matched)) != initial:
        raise AssertionError("Matching cardinality or cost does not equal optimum")
    return (
        matched,
        len(wrong),
        len(correct) + len(matched),
        len({key[0] for key in edges}),
    )


def compare(matches, linked, grade=False):
    if not matches:
        return {"pairs": 0}
    n = len(matches)
    values = np.array(
        [
            (
                linked[e.wrong.position]["tumor_cell_fraction"],
                linked[e.correct.position]["tumor_cell_fraction"],
            )
            for e in matches
        ]
    )
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Invalid upstream assay-material fraction")
    values *= 100
    difference = values[:, 0] - values[:, 1]
    sign = np.where(np.abs(difference) <= 1e-10, 0, np.sign(difference))
    wins = int((sign > 0).sum())
    losses = int((sign < 0).sum())
    distances = np.array([e.distance / PRECISION for e in matches])
    magnitudes = np.array([(e.wrong.magnitude, e.correct.magnitude) for e in matches])
    out = {
        "pairs": n,
        "paired_tcf_difference_median_percentage_points": float(np.median(difference)),
        "paired_tcf_difference_median_95_conditional_pct_ci": None,
        "matched_tcf_wrong_median_percent": float(np.median(values[:, 0])),
        "matched_tcf_correct_median_percent": float(np.median(values[:, 1])),
        "paired_tcf_difference_counts": {
            "higher": wins,
            "lower": losses,
            "tie": n - wins - losses,
        },
        "paired_exact_two_sided_sign_p": binomtest(wins, wins + losses).pvalue
        if wins + losses
        else None,
        "absolute_index_distance": {
            "median": float(np.median(distances)),
            "max": float(distances.max()),
            "sum": float(distances.sum()),
        },
        "abs_index_wrong_median": float(np.median(magnitudes[:, 0])),
        "abs_index_correct_median": float(np.median(magnitudes[:, 1])),
    }
    if n >= 8:
        draw = np.random.default_rng(149).integers(n, size=(10000, n))
        out["paired_tcf_difference_median_95_conditional_pct_ci"] = np.quantile(
            np.median(difference[draw], axis=1), [0.025, 0.975]
        ).tolist()
    if grade:
        available = [
            (linked[e.wrong.position]["grade"], linked[e.correct.position]["grade"])
            for e in matches
            if linked[e.wrong.position]["grade"] is not None
            and linked[e.correct.position]["grade"] is not None
        ]
        out["grade_paired_known"] = len(available)
        if len(available) >= 8:
            out["paired_ordinal_grade_direction"] = {
                "higher": sum(a > b for a, b in available),
                "lower": sum(a < b for a, b in available),
                "tie": sum(a == b for a, b in available),
            }
    return out


def run(args):
    sealed(args.protocol, PROTOCOL_SHA)
    linked, labels = source_projection(args.e141_worker, args.e141_receipt)
    rows = match_projection(linked, labels)
    filtered, coverage, conflicted_families = eligible_rows(rows)
    # Freeze all matching decisions before the outcome evaluator accesses values.
    sealed_pairs = {
        f"{caliper:.2f}": {side: match_side(filtered, side, caliper) for side in SIDES}
        for caliper in CALIPERS
    }
    results = {}
    for caliper, comparisons in sealed_pairs.items():
        used = []
        results[caliper] = {}
        for side, (pairs, num_wrong, num_correct, matchable) in comparisons.items():
            used.extend(r.family for edge in pairs for r in (edge.wrong, edge.correct))
            results[caliper][side] = {
                "eligible_error_families": num_wrong,
                "eligible_correct_families": num_correct,
                "error_families_with_any_caliper_edge": matchable,
                "unmatched_eligible_error_families": num_wrong - len(pairs),
                **compare(pairs, linked, grade=caliper == "0.08"),
            }
        if len(set(used)) != len(used):
            raise AssertionError("A normalized family is reused across matches")
    result = {
        "scope": "e141_strong_development_oof_matched_descriptive",
        "cohort_rows": len(rows),
        "conflicted_families": conflicted_families,
        "selection_coverage": coverage,
        "tight_caliper_preserved_exact_pairs": {
            side: sealed_pairs["0.08"][side][0] == sealed_pairs["0.04"][side][0]
            for side in SIDES
        },
        "results": results,
        "input_sha256": {
            "worker": file_digest(Path(__file__)),
            "e141_worker": SOURCE_SHA,
            "e141_receipt": RECEIPT_SHA,
            "protocol": PROTOCOL_SHA,
        },
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("e141-worker", "e141-receipt", "protocol", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    run(cli.parse_args())
