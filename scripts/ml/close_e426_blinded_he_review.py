"""Verify and seal the E426 blinded appearance forms and exact linkage."""

import argparse
import hashlib
import json
import os
import re
import stat
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path


LOCK_SHA = "8bc77c188ad433c8a9116109b9b3b277e351d9b7f91d4bdf68db6a53b2ea5e67"
PACKET_SEAL_SHA = "da59dae8d9303e233bea9c0fe6ed480c8ded0d0cb5992f7d5b3949bc95294c22"
FIRST_THREE = (
    "af59ad5ce16e0a08d393ad4b9ef1c32f9dc1bc0a2add2c23f31f4d89d2197b84",
    "f474fe5d45e7d0d9196dd1ad30e0ffddcddfd0132bb57b8ac0c3487c84c184dd",
    "0b40ce35e8cf200511edee48e76cf9f37071a2ff2874ccaa082d51e3c5e6f468",
)
CUT = Fraction(1, 4)
KNOWN = ("present", "absent")
GRADE_ELIGIBLE = ("gradable", "limited")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def owner(path, *, directory=False):
    meta = path.stat(follow_symlinks=False)
    type_check = stat.S_ISDIR if directory else stat.S_ISREG
    require(type_check(meta.st_mode) and meta.st_uid == os.getuid() and meta.st_mode & 0o077 == 0,
            "Expected an owner-only regular artifact or directory")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def pinned(path, expected, *, private=True):
    if private:
        owner(path)
    content = path.read_bytes()
    require(not path.is_symlink() and digest(content) == expected, f"Frozen digest changed: {path.name}")
    return content


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def write(path, blob):
    with path.open("xb") as stream:
        stream.write(blob)
    return digest(blob)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def field_key(field):
    return f"{field['packet_alias']}/{field['field_alias']}"


def check_review(form, template, geom, spec):
    alias = form["packet_alias"]
    require(
        re.fullmatch(r"R[0-9A-F]{10}", alias)
        and form.keys() == template.keys()
        and alias == template["packet_alias"] == geom["packet_alias"]
        and form["allowed_feature_states"] == template["allowed_feature_states"] == spec["feature_states"]
        and form["allowed_field_and_view_gradability"] == template["allowed_field_and_view_gradability"]
        == spec["gradability"] and text(form["slide_synthesis"]),
        "Completed reader form header or values differ from the frozen neutral template",
    )
    fields = []
    for row, blank, geometry in zip(form["fields"], template["fields"], geom["fields"], strict=True):
        require(
            row.keys() == blank.keys() and row["field_alias"] == blank["field_alias"] == geometry["field_alias"]
            and re.fullmatch(r"V\d{2}", row["field_alias"]) and row["field_gradability"] in spec["gradability"]
            and set(row["features"]) == set(blank["features"]) == set(spec["features"])
            and text(row["observations"]) and text(row["uncertainty"]),
            "Completed form field identities, features or gradability differ",
        )
        for value in row["features"].values():
            require(value.keys() == {"state", "observation"} and value["state"] in spec["feature_states"]
                    and text(value["observation"]), "Missing fixed feature state or evidence")
        for review, fixed, view in zip(
            row["view_dispositions"], blank["view_dispositions"], geometry["views"], strict=True
        ):
            require(
                review.keys() == fixed.keys() and review["view_alias"] == fixed["view_alias"] == view["view_alias"]
                and review["view_alias"] == row["field_alias"] + "-" + view["view"]
                and review["gradability"] in spec["gradability"] and text(review["reason"])
                and (review["gradability"] == "unavailable") == (view["availability"] == "unavailable"),
                "View alias, registered availability, or reason changed",
            )
        states = {name: row["features"][name]["state"] for name in spec["features"]}
        fields.append({
            "packet_alias": alias, "field_alias": row["field_alias"],
            "field_gradability": row["field_gradability"], "states": states,
            "view_gradability": {
                view["view"]: review["gradability"]
                for review, view in zip(row["view_dispositions"], geometry["views"], strict=True)
            },
            "known_features": sum(state in KNOWN for state in states.values()),
        })
    require(len({field_key(field) for field in fields}) == len(fields), "Duplicate blinded field alias")
    return fields


def read_alias_forms(args, lock, expected):
    # This frozen envelope contains packet hashes only. The original source routing is
    # a different artifact and is never read or traversed in this worker.
    seal = json.loads(pinned(args.packet_seal, PACKET_SEAL_SHA))
    require(seal["experiment"] == "E426" and seal["lock_sha256"] == LOCK_SHA
            and len(seal["packets"]) == 4, "Unexpected blinded packet identity")
    owner(args.readers, directory=True)
    owner(args.returns, directory=True)
    raw_forms, geometry_hashes, fields = {}, {}, []
    for index, frozen_digest in enumerate(expected, 1):
        name = f"reader-{index}.json"
        blob = pinned(args.returns / name, frozen_digest)
        form = json.loads(blob)
        alias = form["packet_alias"]
        require(alias in seal["packets"] and alias not in raw_forms, "Reader alias missing or duplicated")
        base = args.readers / alias
        owner(base, directory=True)
        packet = seal["packets"][alias]
        support = packet["supporting_files_sha256"]
        require(set(support) == {"view_geometry.json", "review_form.json", "reader_prompt.md"}
                and {p.name for p in base.iterdir()} == set(support) | set(packet["files"]),
                "Blinded packet membership changed")
        for path in base.iterdir():
            owner(path)
        geometry = json.loads(pinned(base / "view_geometry.json", support["view_geometry.json"]))
        template = json.loads(pinned(base / "review_form.json", support["review_form.json"]))
        pinned(base / "reader_prompt.md", support["reader_prompt.md"])
        for field in geometry["fields"]:
            for view in field["views"]:
                if view["availability"] == "available":
                    require(digest(encoded(view)) == packet["files"][view["filename"]]["view_geometry_sha256"],
                            "Detection of changed field-local view geometry")
        raw_forms[alias] = (name, blob, frozen_digest)
        geometry_hashes[alias] = support
        fields.extend(check_review(form, template, geometry, lock["review_form"]))
    if len(expected) == 4:
        require(set(raw_forms) == set(seal["packets"])
                and len(fields) == len({field_key(field) for field in fields}) == 12
                and sum(len(field["view_gradability"]) for field in fields) == 24,
                "Expected every sealed alias and display view exactly once")
    return raw_forms, geometry_hashes, sorted(fields, key=field_key)


def eligible(field):
    return field["field_gradability"] in GRADE_ELIGIBLE and field["known_features"] >= 4


def pair_key(a, b):
    return tuple(sorted((a, b)))


def distances(fields, vocabulary):
    checks, comparable = [], {}
    for left, right in combinations(fields, 2):
        pair = pair_key(field_key(left), field_key(right))
        shared = [name for name in vocabulary
                  if left["states"][name] in KNOWN and right["states"][name] in KNOWN]
        mismatches = [name for name in shared if left["states"][name] != right["states"][name]]
        qualifies = eligible(left) and eligible(right) and len(shared) >= 4
        value = Fraction(len(mismatches), len(shared)) if qualifies else None
        if qualifies:
            comparable[pair] = value
        checks.append({
            "fields": pair, "shared_known_count": len(shared), "shared_known_features": shared,
            "mismatch_count": len(mismatches), "mismatch_features": mismatches,
            "distance": str(value) if value is not None else None,
            "incomparable_reason": None if qualifies else (
                "field_ineligible" if not (eligible(left) and eligible(right)) else "fewer_than_four_shared_calls"
            ),
        })
    return checks, comparable


def trace_linkage(points, comparable):
    active = {(point,) for point in points}
    merges = []
    while True:
        choices = []
        for left, right in combinations(sorted(active), 2):
            scores = [comparable.get(pair_key(a, b)) for a, b in product(left, right)]
            if None not in scores:
                choices.append((sum(scores) / len(scores), left, right))
        if not choices:
            return merges, list(sorted(active))
        distance, left, right = min(choices)
        merged = tuple(sorted(left + right))
        merges.append((distance, left, right, merged))
        active.difference_update((left, right))
        active.add(merged)


def verify_independent(fields, vocabulary, checks, trace, forest):
    bit_rows = {}
    for field in fields:
        positive, observed = 0, 0
        for p, name in enumerate(vocabulary):
            value = field["states"][name]
            if value in KNOWN:
                observed |= 1 << p
            if value == "present":
                positive |= 1 << p
        bit_rows[field_key(field)] = (observed, positive,
                                      field["field_gradability"] in GRADE_ELIGIBLE and observed.bit_count() >= 4)
    active = {(key,) for key, (_, _, good) in bit_rows.items() if good}
    cross = {}
    for info in checks:
        a, b = info["fields"]
        a_use, a_present, a_good = bit_rows[a]
        b_use, b_present, b_good = bit_rows[b]
        shared = a_use & b_use
        denominator = shared.bit_count()
        numerator = ((a_present ^ b_present) & shared).bit_count()
        allowed = denominator >= 4 and a_good and b_good
        distance = Fraction(numerator, denominator) if allowed else None
        require(
            denominator == info["shared_known_count"] and numerator == info["mismatch_count"]
            and (str(distance) if allowed else None) == info["distance"],
            "Independent bitwise pair arithmetic differs",
        )
        if allowed:
            cross[((a,), (b,))] = distance
    for step in trace:
        height, left, right, merged = step
        expected = min((value, pair[0], pair[1]) for pair, value in cross.items())
        require(expected == (height, left, right) and merged == tuple(sorted(set(left) | set(right))),
                "Independent weighted recurrence disagrees with a merge or lexical tie")
        active.difference_update((left, right))
        next_cross = {pair: value for pair, value in cross.items()
                      if left not in pair and right not in pair}
        for other in active:
            one = cross.get(pair_key(left, other))
            two = cross.get(pair_key(right, other))
            if one is not None and two is not None:
                next_cross[pair_key(merged, other)] = (len(left) * one + len(right) * two) / len(merged)
        cross = next_cross
        active.add(merged)
    require(not cross and sorted(active) == forest, "Independent recurrence disagrees with the terminal forest")


def cut_tree(points, merges):
    require(all(a[0] <= b[0] for a, b in zip(merges, merges[1:])),
            "Linkage unexpectedly decreases with merge depth")
    active = {(point,) for point in points}
    for distance, left, right, merged in merges:
        if distance > CUT:
            break
        active.difference_update((left, right))
        active.add(merged)
    return sorted(active)


def counts(values):
    return dict(sorted(Counter(values).items()))


def profile(fields, vocabulary):
    return {
        "fields": len(fields), "packets": len({row["packet_alias"] for row in fields}),
        "field_gradability": counts(row["field_gradability"] for row in fields),
        "features": {name: counts(row["states"][name] for row in fields) for name in vocabulary},
    }


def freeze(args, lock, forms, geometry_hashes, fields):
    names = lock["review_form"]["features"]
    checks, comparable = distances(fields, names)
    points = sorted(field_key(field) for field in fields if eligible(field))
    merges, forest = trace_linkage(points, comparable)
    verify_independent(fields, names, checks, merges, forest)
    cut = cut_tree(points, merges)
    excluded = [field_key(row) for row in fields if not eligible(row)]
    index = {field_key(row): row for row in fields}
    require(len(checks) == 66 and sum(map(len, cut)) + len(excluded) == 12,
            "Incomplete frozen 12-field dissimilarity or cut")
    args.destination.mkdir(mode=0o700)
    copies = args.destination / "forms"
    copies.mkdir(mode=0o700)
    form_index = {}
    for alias, (name, blob, original_digest) in sorted(forms.items()):
        saved = write(copies / name, blob)
        require(saved == original_digest, "Sealed copy changed a reader's original bytes")
        form_index[alias] = {"file": "forms/" + name, "sha256": saved,
                             "alias_packet_supporting_hashes": geometry_hashes[alias]}
    artifacts = {
        "forms-index.private.json": form_index,
        "feature-matrix.private.json": {"feature_order": names, "fields": fields},
        "dissimilarities.private.json": checks,
        "merge-tree.private.json": {
            "eligible_initial_fields": points, "descriptive_only_fields": excluded,
            "merges": [{"distance": str(d), "left": a, "right": b, "merged": c}
                       for d, a, b, c in merges],
            "terminal_forest": forest,
        },
        "quarter-cut.private.json": {"cut_distance": str(CUT), "eligible_groups": cut,
                                     "descriptive_only_fields": excluded},
    }
    pins = {name: write(args.destination / name, encoded(content)) for name, content in artifacts.items()}
    receipt = {
        "experiment": "E426", "stage": "frozen_blinded_review_and_grouping",
        "lock_sha256": LOCK_SHA, "alias_packet_seal_sha256": PACKET_SEAL_SHA,
        "worker_sha256": digest(Path(__file__).read_bytes()),
        "sealed_artifacts_sha256": pins, "original_return_sha256": [forms[a][2] for a in sorted(forms)],
        "all_pair_distances_and_all_merges_independently_reproduced": True,
    }
    receipt_sha = write(args.destination / "blinded-closure-receipt.private.json", encoded(receipt))
    ranked = sorted(cut, key=lambda group: (-len(group), group))
    summary = {
        "experiment": "E426", "stage": receipt["stage"], "owner_only_closure_receipt_sha256": receipt_sha,
        "fields": profile(fields, names),
        "overview_gradability": counts(row["view_gradability"]["overview"] for row in fields),
        "detail_gradability": counts(row["view_gradability"]["detail"] for row in fields),
        "eligible_for_linkage": len(points), "descriptive_only_for_field_ineligibility": len(excluded),
        "all_field_pairs": len(checks), "comparable_pairs": len(comparable),
        "incomparable_reasons": counts(row["incomparable_reason"] for row in checks if row["distance"] is None),
        "disagreement_features_among_comparable_pairs": counts(
            name for row in checks if row["distance"] is not None for name in row["mismatch_features"]
        ),
        "known_comparisons_per_feature_among_comparable_pairs": counts(
            name for row in checks if row["distance"] is not None for name in row["shared_known_features"]
        ),
        "tree_merge_distances": [str(merge[0]) for merge in merges],
        "terminal_forest_cluster_sizes": sorted(map(len, forest), reverse=True),
        "fixed_cut_distance": str(CUT), "cut_group_sizes": sorted(map(len, cut), reverse=True),
        "cut_group_feature_counts": [profile([index[key] for key in group], names) for group in ranked],
        "all_pair_distances_and_all_merges_independently_reproduced": True,
        "private_source_routing_images_and_mask_outputs_accessed": False,
    }
    write(args.output, encoded(summary))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "packet_seal", "readers", "returns"):
        parser.add_argument("--" + arg.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--fourth-digest")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lock = json.loads(pinned(args.lock, LOCK_SHA, private=False))
    if args.fourth_digest is None:
        require(args.destination is None and args.output is None, "A fourth digest is required for closure")
        _, _, reviewed_fields = read_alias_forms(args, lock, FIRST_THREE)
        print(f"Verified the first three sealed forms and {len(reviewed_fields)} neutral fields. Closure is gated.")
        return
    require(re.fullmatch(r"[a-f0-9]{64}", args.fourth_digest)
            and args.destination is not None and args.output is not None,
            "Closure requires the explicit fourth digest and distinct owner-only destinations")
    owner(args.destination.parent, directory=True)
    forms, geometry, fields = read_alias_forms(args, lock, (*FIRST_THREE, args.fourth_digest))
    freeze(args, lock, forms, geometry, fields)


if __name__ == "__main__":
    main()
