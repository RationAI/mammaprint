"""Verify and seal E430 ordinal tile review forms before revealing pairing."""

import argparse
import hashlib
import json
import os
import re
import stat
from collections import Counter
from pathlib import Path


LOCK_SHA = "2786e0aeb6b1309c16c32fef9934a44823d9e5a2e26b84e852c39dac3f9fa3b6"
BLIND_SHA = "a55ba9f021663cbca69650071ccc549d80bdee27796e29eff34d00ad31d8848b"
READER_SHA = (
    "c065baec077c11aa61d5fd3d2ba9a9a262654a70dfd5bdda8415672f2898f994",
    "10b4835bb3ba1e9d42f3ec37f41fb9cf585a431889fe2c7050b6165ec31b651d",
    "cd52b48473e9dc84f3201e966fe1a8dc836183b61992146fd84f19146edcec80",
    "3349efc102537846d26d96060540dc9cf4d0023bcd70a825e4d9a8fa55f3ecc1",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def owner(path, *, directory=False):
    mode = path.stat(follow_symlinks=False)
    type_check = stat.S_ISDIR if directory else stat.S_ISREG
    require(type_check(mode.st_mode) and mode.st_uid == os.getuid() and mode.st_mode & 0o077 == 0,
            "Expected an owner-only artifact")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def pinned(path, expected, *, private=True):
    if private:
        owner(path)
    require(not path.is_symlink(), "Pinned path cannot be a symbolic link")
    blob = path.read_bytes()
    require(digest(blob) == expected, f"Sealed input digest changed: {path.name}")
    return blob


def write(path, blob):
    with path.open("xb") as stream:
        stream.write(blob)
    owner(path)
    return digest(blob)


def encode(body):
    return (json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def validate(packet_code, form, packet, template, geom, policy):
    names = packet["tile_aliases_in_reader_order"]
    require(
        re.fullmatch(r"R[A-F0-9]{10}", packet_code)
        and form.keys() == template.keys()
        and form["packet_alias"] == template["packet_alias"] == geom["packet_alias"] == packet_code
        and form["allowed_gradability"] == template["allowed_gradability"] == policy["gradability"]
        and form["feature_order"] == template["feature_order"] == policy["feature_order"]
        and form["prevalence_codes"] == template["prevalence_codes"] == policy["prevalence_states"]
        and names == [row["tile_alias"] for row in form["tiles"]]
        and names == [row["tile_alias"] for row in template["tiles"]]
        and len(set(names)) == len(names)
        and geom["tile_order"] == [alias + ".png" for alias in names]
        and set(packet["png_files"]) == set(geom["tile_order"])
        and geom["view_wh_px"] == [896, 896] and geom["display_pitch_um_per_px"] == 0.242797397769517,
        "Exact tile aliases, neutral order, native geometry or ordinal schema differ",
    )
    features = set(policy["feature_order"])
    states = [state["code"] for state in policy["prevalence_states"]]
    require(len(features) == len(states) == 6 and states[-1] == "uncertain",
            "Expected five ordered area bins and one unranked uncertainty code")
    ranks = {state: rank for rank, state in enumerate(states[:-1])}
    out = []
    for row, blank in zip(form["tiles"], template["tiles"], strict=True):
        require(
            row.keys() == blank.keys() and re.fullmatch(r"T[A-F0-9]{10}", row["tile_alias"])
            and row["gradability"] in policy["gradability"]
            and isinstance(row["uncertainty_note"], str) and row["uncertainty_note"].strip()
            and set(row["prevalence"]) == set(blank["prevalence"]) == features
            and all(value in states for value in row["prevalence"].values()),
            "A reader tile is missing gradability, six exact prevalence calls or its uncertainty note",
        )
        out.append({
            "packet_alias": packet_code, **row,
            "ordinals": {key: ranks.get(value) for key, value in row["prevalence"].items()},
        })
    return out


def read_forms(args, protocol):
    seal = json.loads(pinned(args.blind_lock, BLIND_SHA))
    require(
        set(seal) == {"experiment", "packets", "protocol_sha256", "review_form"}
        and seal["experiment"] == "E430" and seal["protocol_sha256"] == LOCK_SHA
        and seal["review_form"] == protocol["review_form"] and len(seal["packets"]) == 4,
        "E430 blind seal or ordinal protocol differs",
    )
    owner(args.readers, directory=True)
    owner(args.returns, directory=True)
    docs, hashes, matrix = {}, {}, []
    for number, expected in enumerate(READER_SHA, 1):
        name = f"reader-{number}.json"
        blob = pinned(args.returns / name, expected)
        form = json.loads(blob)
        alias = form["packet_alias"]
        require(alias in seal["packets"] and alias not in docs, "Missing or duplicate reader packet")
        packet = seal["packets"][alias]
        support = packet["supporting_files_sha256"]
        directory = args.readers / alias
        owner(directory, directory=True)
        require(
            set(packet) == {"png_files", "tile_aliases_in_reader_order", "supporting_files_sha256"}
            and set(support) == {"review_form.json", "reader_prompt.md", "tile_geometry.json"}
            and {entry.name for entry in directory.iterdir()} == set(support) | set(packet["png_files"]),
            "Blinded packet contains unexpected files or metadata",
        )
        for path in directory.iterdir():
            owner(path)
        template = json.loads(pinned(directory / "review_form.json", support["review_form.json"]))
        geometry = json.loads(pinned(directory / "tile_geometry.json", support["tile_geometry.json"]))
        pinned(directory / "reader_prompt.md", support["reader_prompt.md"])
        matrix.extend(validate(alias, form, packet, template, geometry, protocol["review_form"]))
        docs[alias] = (name, blob, expected)
        hashes[alias] = support
    require(
        set(docs) == set(seal["packets"]) and len(matrix) == len({row["tile_alias"] for row in matrix}) == 24,
        "All four packet aliases and 24 tiles must be present exactly once",
    )
    return docs, hashes, sorted(matrix, key=lambda row: (row["packet_alias"], row["tile_alias"]))


def close(args, protocol, docs, hashes, matrix):
    owner(args.destination.parent, directory=True)
    args.destination.mkdir(mode=0o700)
    forms = args.destination / "forms"
    forms.mkdir(mode=0o700)
    form_index = {}
    for alias, (name, blob, expected) in sorted(docs.items()):
        saved = write(forms / name, blob)
        require(saved == expected, "Writing the original sealed reader return changed its bytes")
        form_index[alias] = {
            "relative_original_form": "forms/" + name, "sha256": saved,
            "neutral_packet_support_hashes": hashes[alias],
        }
    features = protocol["review_form"]["feature_order"]
    files = {
        "forms-index.private.json": form_index,
        "ordinal-matrix.private.json": {"feature_order": features, "tiles": matrix},
    }
    pins = {name: write(args.destination / name, encode(value)) for name, value in files.items()}
    receipt = write(args.destination / "blinded-closure-receipt.private.json", encode({
        "experiment": "E430", "stage": "alias_only_reader_closure",
        "protocol_sha256": LOCK_SHA, "blind_lock_sha256": BLIND_SHA,
        "worker_sha256": digest(Path(__file__).read_bytes()),
        "reader_return_sha256_in_exact_supplied_order": READER_SHA,
        "blinded_artifact_sha256": pins,
        "packets": 4, "tiles": 24, "features_per_tile": len(features),
        "original_forms_aliases_ordinals_notes_and_packet_modes_verified": True,
        "pair_routing_or_model_output_opened": False,
    }))
    grade = Counter(row["gradability"] for row in matrix)
    coverage = {
        feature: {
            "known_in_eligible_tiles": sum(row["gradability"] != "ungradable" and row["ordinals"][feature] is not None
                                          for row in matrix),
            "uncertain_call": sum(row["ordinals"][feature] is None for row in matrix),
            "excluded_ungradable_with_ranked_call": sum(row["gradability"] == "ungradable"
                                                        and row["ordinals"][feature] is not None for row in matrix),
        }
        for feature in features
    }
    require(all(sum(row.values()) == 24 for row in coverage.values()), "Ordinal call coverage did not close")
    write(args.output, encode({
        "experiment": "E430", "stage": "alias_only_reader_closure",
        "owner_only_closure_receipt_sha256": receipt,
        "complete_reader_packets": 4, "complete_tiles": 24, "frozen_feature_slots": 24 * len(features),
        "tile_gradability": {key: grade[key] for key in protocol["review_form"]["gradability"]},
        "feature_call_coverage": coverage,
        "pair_routing_or_model_output_opened": False,
    }))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "blind_lock", "readers", "returns", "destination", "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(pinned(args.lock, LOCK_SHA, private=False))
    inputs = read_forms(args, protocol)
    close(args, protocol, *inputs)


if __name__ == "__main__":
    main()
