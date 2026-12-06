"""Run the E339 acquisition stages with the separately pinned E344 reserve."""

from pathlib import Path
from unittest.mock import patch

from scripts.ml import acquire_e339_negative_pair_registered_fields as e339
from scripts.ml import audit_e331_negative_pair_mask_fields as e331
from scripts.ml import audit_e344_negative_reserve_fields as reserve


REQUEST_SHA = "e4dd52427c3bdb957f8176ee2f47a94e150d1e9078dca92b8b2cd8d56da72485"
SELECTION_SHA = "ac7cffbcf8bfa004c9db7bcdaa4f05c29aaa55f0250173ab1a8867de74a00bd0"
prior = e339.prior
check = e339.check
original_qualify = e339.qualify


def scope(path):
    pins = e331.read(reserve.LOCK, reserve.LOCK_SHA)["pins"]
    e331.pin(Path(e339.__file__), pins["e339_worker_sha256"])
    e331.pin(Path(prior.__file__), e339.e334.E301_WORKER_SHA)
    e331.pin(Path(e339.e334.__file__), e339.E334_WORKER_SHA)
    plan = e339.e334.private_json(path, REQUEST_SHA)
    slides = plan["slides"]
    check(
        plan["experiment"] == "E344"
        and plan["lock_sha256"] == reserve.LOCK_SHA
        and plan["selection_sha256"] == SELECTION_SHA
        and plan["eligible_pair_order"] == 3
        and plan["secure_origin"] == prior.BASE
        and plan["registration_gate"]
        == {"minimum_correlation": 0.90, "maximum_shift_l2_pixels": 2}
        and len(slides) == 2
        and [row["original_geometry"]["panel_role"] for row in slides]
        == ["miss", "control"]
        and len(reserve.source_keys(plan)) == 2,
        "Expected the exact two-slide E344 reserve",
    )
    for row in slides:
        geometry = row["original_geometry"]
        locator = geometry["private_original_wsi_locator"]
        operations = row["conditional_pixel_routes"]
        check(
            locator.startswith("/mnt/")
            and len(geometry["fields"]) == 2
            and row["metadata"]
            == {
                "route": "/files/info",
                "query": {"paths": locator.removeprefix("/mnt/")},
                "body_cap": prior.METADATA_CAP,
            }
            and [op["kind"] for op in operations] == ["L2_crop", "L0_anchor"] * 2
            and [op["body_cap"] for op in operations]
            == [prior.CROP_CAP, prior.ANCHOR_CAP] * 2
            and [op["expected_png_dimensions"] for op in operations]
            == [[2060, 2060], [512, 512]] * 2
            and all(
                op["query"]
                == {"slide_id": locator.removeprefix("/mnt/"), "image_format": "png"}
                for op in operations
            ),
            "Original source or exact route shape differs",
        )
    return slides


def qualify(slides, original_metadata):
    return {
        **original_qualify(slides, original_metadata),
        "experiment": "E344",
        "request_sha256": REQUEST_SHA,
    }


def main():
    # Scope the reused CLI to the reserve while leaving the audited E339 source intact.
    with patch.multiple(e339, REQUEST_SHA=REQUEST_SHA, scope=scope, qualify=qualify):
        return e339.main()


if __name__ == "__main__":
    raise SystemExit(main())
