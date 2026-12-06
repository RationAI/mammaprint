"""Verify and seal the four returned H&E forms without reading pair custody."""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from scripts.ml import close_e430_blinded_cm5_tile_review as seal


BLIND_SHA = "bfa883939b1aef93d5e4986809268ff0ece45587409b513c431eb079a5edec62"
RANK = {
    code: rank
    for rank, code in enumerate(
        ("absent", "above_0_to_10", "above_10_to_30", "above_30_to_60", "above_60")
    )
}
require = seal.require


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def read_packet(folder, alias, receipt, form, protocol):
    seal.owner(folder, directory=True)
    metadata, pngs = receipt["metadata_sha256"], receipt["pngs"]
    require(
        set(metadata) == {"review_form.json", "reader_prompt.md", "view_geometry.json"}
        and {path.name for path in folder.iterdir()} == set(metadata) | set(pngs),
        "Neutral packet file inventory changed",
    )
    documents = {
        name: seal.pinned(folder / name, digest) for name, digest in metadata.items()
    }
    for name, record in pngs.items():
        require(
            len(seal.pinned(folder / name, record["sha256"])) == record["bytes"],
            "Neutral PNG size or hash changed",
        )
    template = json.loads(documents["review_form.json"])
    geometry = json.loads(documents["view_geometry.json"])
    aliases = receipt["members_in_review_order"]
    features = set(protocol["feature_names"])
    require(
        form.keys() == template.keys()
        and form["packet_alias"]
        == template["packet_alias"]
        == geometry["packet_alias"]
        == alias
        and form["allowed_gradability"]
        == template["allowed_gradability"]
        == protocol["allowed_gradability"]
        and form["prevalence_codes"]
        == template["prevalence_codes"]
        == protocol["prevalence_codes"]
        and set(form["prevalence_codes"]) == {*RANK, "uncertain"}
        and all(
            [row["member_alias"] for row in rows] == aliases
            for rows in (
                form["members"],
                template["members"],
                geometry["members_in_review_order"],
            )
        )
        and has_text(form["slide_synthesis"])
        and sum(member in form["slide_synthesis"] for member in aliases) >= 2
        and has_text(form["primary_uncertainty"]),
        "Reader order, blinding protocol or slide-level evidence changed",
    )
    matrix = []
    for row, empty, view in zip(
        form["members"],
        template["members"],
        geometry["members_in_review_order"],
        strict=True,
    ):
        valid_views = {item["view_alias"] for item in view["views"]}
        grade = row["gradability"]
        require(
            row.keys() == empty.keys()
            and grade in protocol["allowed_gradability"]
            and has_text(row["uncertainty_note"])
            and set(row["evidence"]) == set(empty["evidence"]) == features,
            "Member gradability or appearance coverage is incomplete",
        )
        ranks = {}
        for feature, evidence in row["evidence"].items():
            prevalence = evidence["prevalence"]
            require(
                evidence.keys() == empty["evidence"][feature].keys()
                and prevalence in form["prevalence_codes"]
                and (grade != "ungradable" or prevalence == "uncertain")
                and evidence["view_alias"] in valid_views
                and has_text(evidence["approximate_location"])
                and has_text(evidence["observation"]),
                "Each feature requires an ordinal or uncertain call and localized evidence",
            )
            ranks[feature] = RANK.get(prevalence)
        matrix.append({"packet_alias": alias, **row, "ordinals": ranks})
    return matrix


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("blind-seal", "readers", "returns", "return-hashes", "destination"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(seal.pinned(args.blind_seal, BLIND_SHA))
    for directory in (args.readers, args.returns, args.destination.parent):
        seal.owner(directory, directory=True)
    seal.owner(args.return_hashes)
    hashes = json.loads(args.return_hashes.read_bytes())
    packets = protocol["packets"]
    require(
        len(packets) == 4
        and set(hashes) == set(packets)
        and {path.name for path in args.returns.iterdir()}
        == {alias + ".json" for alias in packets}
        and not args.destination.exists()
        and not args.destination.is_symlink(),
        "Expected four exact independent returns and a new private destination",
    )
    copies, matrix = {}, []
    for alias in sorted(packets):
        filename = alias + ".json"
        blob = seal.pinned(args.returns / filename, hashes[alias])
        matrix.extend(
            read_packet(
                args.readers / alias, alias, packets[alias], json.loads(blob), protocol
            )
        )
        copies[filename] = blob
    require(
        len(matrix) == len({row["member_alias"] for row in matrix}) == 10,
        "Unexpected sealed member count",
    )

    staged = Path(
        tempfile.mkdtemp(prefix=".e453-closure-", dir=args.destination.parent)
    )
    try:
        (staged / "forms").mkdir(mode=0o700)
        for filename, blob in copies.items():
            seal.write(staged / "forms" / filename, blob)
        matrix_sha = seal.write(staged / "matrix.private.json", seal.encode(matrix))
        private_receipt = {
            "blind_packet_seal_sha256": BLIND_SHA,
            "reader_form_sha256": hashes,
            "matrix_sha256": matrix_sha,
        }
        receipt_sha = seal.write(
            staged / "closure.private.json", seal.encode(private_receipt)
        )
        os.rename(staged, args.destination)
    except BaseException:
        shutil.rmtree(staged)
        raise
    aggregate = {
        "experiment": "E453",
        "sealed_forms": len(copies),
        "members": len(matrix),
        "gradability": dict(Counter(row["gradability"] for row in matrix)),
        "feature_calls": sum(len(row["ordinals"]) for row in matrix),
        "uncertain_by_feature": dict(
            Counter(
                feature
                for row in matrix
                for feature, rank in row["ordinals"].items()
                if rank is None
            )
        ),
        "closure_receipt_sha256": receipt_sha,
    }
    print(seal.encode(aggregate).decode(), end="")


if __name__ == "__main__":
    main()
