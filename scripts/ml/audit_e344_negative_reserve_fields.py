"""Reproduce the original E337 choices and freeze its sole eligible reserve."""

import argparse
import os
import stat
from pathlib import Path

from scripts.ml import audit_e331_negative_pair_mask_fields as e331
from scripts.ml import audit_e337_negative_panel_exact_fields as e337


REPORT = e337.REPORT
LOCK = REPORT / "e344-negative-reserve-lock.json"
LOCK_SHA = "dcbc7c2aa794f7672f548f73f5f8ec132849d57ab549934d6da8cf237222204b"
check = e337.check


def repeat_original(args, pins):
    e331.pin(Path(e337.__file__), pins["e337_worker_sha256"])
    original_lock = e331.read(
        REPORT / "e337-negative-panel-exact-field-lock.json", pins["e337_lock_sha256"]
    )
    check(
        pins["e337_lock_sha256"] == e337.LOCK_SHA, "Expected the original E337 worker"
    )
    first = e331.read(args.e337_first_request, pins["e337_first_request_sha256"], True)
    previous = e331.read(
        REPORT / "e337-negative-panel-exact-field.json", pins["e337_result_sha256"]
    )
    check(
        first["selection_sha256"] == pins["e337_selection_sha256"]
        and previous["conditional_request_sha256"] == pins["e337_first_request_sha256"],
        "Original E337 request lineage changed",
    )
    binder, remaining, assets, ready = e337.input_scope(args, original_lock["pins"])
    support, choices = e337.evaluate(
        binder,
        remaining,
        assets,
        ready,
        original_lock["pins"]["e324_pre_embedding_geometry"],
    )
    check(
        support == previous["pair_support"],
        "Original E337 eligibility or rank did not replay",
    )
    eligible = [
        row["remaining_pair_order"] for row in support if row["jointly_eligible"]
    ]
    check(
        eligible == [1, 3] and previous["selected_pair_order"] == eligible[0],
        "Expected exactly the original first choice and sole frozen reserve",
    )
    original_request = e337.staged_request(
        binder, original_lock["pins"], choices[eligible[0] - 1], eligible[0]
    )
    check(
        {**original_request, "selection_sha256": pins["e337_selection_sha256"]}
        == first,
        "Original first request did not replay",
    )
    return binder, original_lock, support, choices[eligible[1] - 1], eligible[1], first


def source_keys(plan):
    return {
        row["original_geometry"]["private_original_wsi_locator"]
        for row in plan["slides"]
    }


def run(args):
    info = args.output.lstat()
    check(
        stat.S_ISDIR(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o700
        and info.st_uid == os.getuid()
        and not any(args.output.iterdir()),
        "Use a fresh owner-private directory",
    )
    pins = e331.read(LOCK, LOCK_SHA)["pins"]
    binder, original_lock, support, choices, slot, first = repeat_original(args, pins)
    reserve = e337.staged_request(binder, original_lock["pins"], choices, slot)
    check(
        len(source_keys(reserve)) == 2
        and source_keys(reserve).isdisjoint(source_keys(first)),
        "Reserve and reviewed sources must be disjoint",
    )
    row = support[slot - 1]
    check(
        [row["slides"][r]["match_quality"]["tile_count_each"] for r in e337.ROLES]
        == [182, 287],
        "Expected the original first-ranked reserve doses",
    )
    selection = {
        "experiment": "E344",
        "lock_sha256": LOCK_SHA,
        "reproduced_original_e337_all_pair_support": True,
        "reproduced_original_e337_first_request": True,
        "original_selected_pair_excluded": True,
        "selected_e337_remaining_pair_order": slot,
        "original_remaining_pair_count": len(support),
        "joint_eligibility_in_original_order": [p["jointly_eligible"] for p in support],
        "selection": row,
        "images_embeddings_outcomes_opened": False,
        "network_requests": 0,
    }
    select_path = args.output / "selection.json"
    e331.write(select_path, selection)
    request_path = args.output / "conditional-request.private.json"
    e331.write(
        request_path,
        {
            **reserve,
            "experiment": "E344",
            "lock_sha256": LOCK_SHA,
            "selection_sha256": e331.sha(select_path),
        },
    )
    e331.write(
        args.output / "result.json",
        {
            **selection,
            "selection_sha256": e331.sha(select_path),
            "conditional_request_sha256": e331.sha(request_path),
            "metadata_request_count": 2,
            "metadata_cap_bytes": 32_000,
            "l2_region_request_count": 4,
            "l0_anchor_request_count": 4,
            "pixel_cap_bytes": 60_000_000,
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binder", "readiness", "e337-first-request", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
