"""Join sealed E245 overlap to the unchanged archived continuous-index ridge."""

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.stats import rankdata


JOINT = "tumor_and_hoibo_benign"
ROLES = ("core_opposing", "core_supporting", "core_typical")
TOL = 1e-10


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pinned(item):
    path = Path(item["path"])
    need(sha(path) == item["sha256"], "Source digest differs from the E249 lock")
    return path


def read(path):
    return json.loads(path.read_bytes())


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact_feature_rows(path, wanted):
    # Read identity/split metadata, then materialize only the selected CM5 mean vectors.
    with np.load(path, allow_pickle=False) as archive:
        slide_ids = archive["slide_ids"].astype(str)
        splits = archive["splits"].astype(str)
        (policy,) = np.flatnonzero(archive["policy_ids"].astype(str) == "cm5")
    positions = {sid: i for i, sid in enumerate(slide_ids) if sid in wanted}
    need(
        set(positions) == wanted
        and len(set(slide_ids)) == len(slide_ids)
        and all(splits[i] == "val" for i in positions.values()),
        "Cached features fail the exact archive split join",
    )
    with ZipFile(path) as archive, archive.open("features.npy") as member:
        need(np.lib.format.read_magic(member) == (1, 0), "Unsupported feature header")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
        need(
            len(shape) == 3
            and shape[1:] == (len(slide_ids), 2560)
            and not fortran
            and dtype == np.dtype("<f4"),
            "Unexpected original CM5 feature layout",
        )
        stride = shape[2] * dtype.itemsize
        base = member.tell() + policy * len(slide_ids) * stride
        rows = {}
        for sid, i in sorted(positions.items(), key=lambda pair: pair[1]):
            member.seek(base + i * stride)
            row = np.frombuffer(member.read(stride), dtype=dtype).astype("float64")
            need(row.shape == (2560,) and np.isfinite(row).all(), "Invalid cache row")
            rows[sid] = row
    return rows


def locked_archive_predictions(path, wanted):
    out = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["scope"] != "archived_val" or row["slide_id"] not in wanted:
                continue
            sid = row["slide_id"]
            need(sid not in out and row["fold"] == "0", "Ridge ledger split mismatch")
            value = (float(row["target"]), float(row["l2_cm5"]))
            need(np.isfinite(value).all(), "Nonfinite target or reference score")
            out[sid] = value
    need(set(out) == wanted, "Ridge prediction ledger is missing a locked slide")
    return out


def archive_associations(pairs, seed, draws):
    def rho(x, y):
        if len(set(x)) < 2 or len(set(y)) < 2:
            return None
        return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])

    controls = {
        "primary": ("joint_pair_change", "absolute_residual_pair_change"),
        "toward_recorded_sign_subtraction": (
            "joint_pair_change",
            "signed_shortfall_pair_change",
        ),
        "joint_minus_marginal_product": (
            "marginal_adjusted_joint_pair_change",
            "absolute_residual_pair_change",
        ),
    }
    labels = np.asarray([p["side"] for p in pairs])
    rng = np.random.default_rng(seed)
    sides = [np.flatnonzero(labels == side) for side in ("0", "1")]
    shared = np.concatenate(
        [rng.choice(part, size=(draws, len(part)), replace=True) for part in sides],
        axis=1,
    )
    result = {}
    for name, (feature, endpoint) in controls.items():
        x = np.asarray([p[feature] for p in pairs])
        y = np.asarray([p[endpoint] for p in pairs])
        boot = [v for i in shared if (v := rho(x[i], y[i])) is not None]
        loo = [
            v
            for i in range(len(pairs))
            if (v := rho(np.delete(x, i), np.delete(y, i))) is not None
        ]
        result[name] = {
            "spearman": rho(x, y),
            "stratified_pair_bootstrap_95": np.quantile(boot, (0.025, 0.975)).tolist(),
            "defined_bootstrap_draws": len(boot),
            "leave_one_pair_out_range": [min(loo), max(loo)],
            "by_original_index_side": {
                label: {"pairs": len(i), "spearman": rho(x[i], y[i])}
                for label, i in zip(("low", "high"), sides, strict=True)
            },
        }
    return result


def field_projection(row, mu, ho, xy, spacing, e245, codes):
    rect = np.asarray(row["target_um"], dtype="float64")
    area = np.prod(rect[1] - rect[0])
    lo, hi = xy * spacing, (xy + 224) * spacing
    near = np.flatnonzero(((lo < rect[1]) & (hi > rect[0])).all(axis=1))
    g, local = np.zeros(len(xy)), np.zeros(len(xy))
    origins = tuple(
        np.asarray(row[key])
        for key in (
            "mutils_origin_um",
            "mutils_spacing_um",
            "hoibo_origin_um",
            "hoibo_spacing_um",
        )
    )
    whole, discrepancy = e245.project_measures(mu, ho, rect, *origins, *codes)
    need(
        abs(whole[JOINT] - row["metrics"][JOINT]) <= TOL,
        "Sealed whole-field parity failed",
    )
    tile_area = np.prod(224 * spacing)
    for i in near:
        hit = np.stack((np.maximum(lo[i], rect[0]), np.minimum(hi[i], rect[1])))
        fraction = np.prod(hit[1] - hit[0]) / tile_area
        measures, _ = e245.project_measures(mu, ho, hit, *origins, *codes, verify=False)
        local[i] = fraction
        g[i] = fraction * measures[JOINT]
    need(
        np.all((g >= 0) & (g <= local + TOL)) and np.all(local <= 1 + TOL),
        "Invalid fractional tile support",
    )
    control = local * (g.sum() / local.sum()) if local.sum() else local
    need(abs(control.sum() - g.sum()) <= TOL, "Control changes the total weight dose")

    # Tile footprints can overlap. Report unique L3 field support separately from doses.
    clipped_lo, clipped_hi = (
        np.maximum(lo[near], rect[0]),
        np.minimum(hi[near], rect[1]),
    )
    boundary = [
        np.unique(np.r_[rect[:, d], clipped_lo[:, d], clipped_hi[:, d]]) for d in (0, 1)
    ]
    middle = [(b[1:] + b[:-1]) / 2 for b in boundary]
    covered = np.zeros((len(middle[0]), len(middle[1])), dtype=bool)
    for a, b in zip(clipped_lo, clipped_hi, strict=True):
        covered |= np.outer(
            (a[0] <= middle[0]) & (middle[0] < b[0]),
            (a[1] <= middle[1]) & (middle[1] < b[1]),
        )
    support = (np.outer(*[np.diff(b) for b in boundary]) * covered).sum() / area
    need(0 <= support <= 1 + TOL, "Invalid unique tissue coverage fraction")
    return g, control, len(near), float(support), float(discrepancy)


def fixed_delta(embedding, weight, intercept, g):
    mean = embedding.mean(axis=0)
    value = float(mean @ weight + intercept)
    delta = -float(g @ ((embedding - mean) @ weight)) / float(len(g) - g.sum())
    direct = (
        float(np.average(embedding, axis=0, weights=1 - g) @ weight + intercept) - value
    )
    need(
        abs(delta - direct) <= TOL,
        "Per-tile and direct weighted-head arithmetic disagree",
    )
    return delta, abs(delta - direct)


def inspect_fields(
    cfg, sources, e245, fields, by_id, target, weights, intercept, baseline, feature
):
    case_rows = read(sources["e37_cases"])
    known = {row["slide_id"]: row for row in case_rows}
    acquired = read(sources["e37_acquisition"])
    specs = {row["tag"]: row for row in acquired["records"] if int(row["level"]) == 2}
    bag_reader = load_module(sources["e81_reader"], "e249_e81_archived_bag")
    mu_codes = read(sources["mutils_run"])["region_codes"]
    ho_codes = {
        label: i for i, label in enumerate(read(sources["hoibo_run"])["classes"])
    }
    rows = []
    for sid in sorted(known.keys() & by_id.keys()):
        case = known[sid]
        tag = case["local_id"]
        spec = specs[tag]
        xy, array = bag_reader.load_bag(Path(spec["path"]), spec["sha256"])
        embedding = array.astype("float64")
        need(
            np.array_equal(
                array.mean(axis=0, dtype=np.float64).astype("float32"),
                feature[sid].astype("float32"),
            )
            and abs(float(feature[sid] @ weights + intercept) - baseline[sid]) <= TOL,
            "Complete bag does not reproduce the original pooled archive feature and score",
        )
        native_pin = acquired["native_metadata_sha256"][tag]
        (native,) = read(
            pinned(
                {
                    "path": str(
                        sources["e37_acquisition"].parent / f"{tag}-wsi.private.json"
                    ),
                    "sha256": native_pin,
                }
            )
        )
        base = np.array([float(native["pixel_size_nm"][d]) / 1000 for d in ("x", "y")])
        level2 = native["levels"][2]
        level3_factor = float(native["levels"][3]["downsample_factor"])
        spacing = base * float(level2["downsample_factor"])
        extent = np.array([level2["extent"][d] for d in ("x", "y")])
        need(
            np.all(xy >= 0) and np.all(xy + 224 <= extent),
            "L2 tiles leave the native extent",
        )
        for field in sorted(by_id[sid]):
            row = fields[field]
            physical = pinned(
                {
                    "path": str(Path(cfg["mutils_geometry_dir"]) / f"{field}.json"),
                    "sha256": row["mutils_geometry_sha256"],
                }
            )
            geometry = read(physical)
            need(
                Path(case["source_wsi_path"]).parts[-2:]
                == Path(geometry["source_path"]).parts[-2:]
                and np.allclose(
                    np.array(geometry["manifest"]["native_mpp"])
                    / geometry["native_factor"],
                    base,
                    atol=1e-12,
                    rtol=0,
                )
                and np.allclose(
                    np.asarray(geometry["source_field_xyxy_l3"]).reshape(2, 2)
                    * level3_factor
                    * base,
                    row["target_um"],
                    atol=1e-8,
                    rtol=0,
                ),
                "Exact source WSI or cross-level footprint registration differs",
            )
            mu_path = pinned(
                {
                    "path": str(Path(cfg["mutils_masks_dir"]) / f"{field}-mask.png"),
                    "sha256": row["mutils_mask_sha256"],
                }
            )
            ho_path = pinned(
                {
                    "path": str(Path(cfg["hoibo_masks_dir"]) / f"{field}.png"),
                    "sha256": row["hoibo_mask_sha256"],
                }
            )
            with Image.open(mu_path) as m, Image.open(ho_path) as h:
                mu, ho = np.asarray(m)[..., 0], np.asarray(h)
            g, control, tile_count, support, discrepancy = field_projection(
                row, mu, ho, xy, spacing, e245, (mu_codes, ho_codes)
            )
            observed, error = fixed_delta(embedding, weights, intercept, g)
            sham, error_sham = fixed_delta(embedding, weights, intercept, control)
            rows.append(
                {
                    "field": field,
                    "touched_tiles": tile_count,
                    "unique_l2_footprint_coverage": support,
                    "role": row["reason"],
                    "equivalent_tile_weight_removed": float(g.sum()),
                    "joint_delta": observed,
                    "control_delta": sham,
                    "excess_delta_toward_recorded_sign": (observed - sham)
                    * (1 if target[sid] >= 0 else -1),
                    "maximum_parity_error": max(error, error_sham, discrepancy),
                }
            )
    return rows


def analyze(cfg):
    sources = {key: pinned(spec) for key, spec in cfg["files"].items()}
    geometry = read(sources["e245_geometry"])
    metrics = read(sources["e245_metrics"])
    fields = metrics["fields"]
    e245 = load_module(sources["e245_worker"], "e249_e245_physical_projection")
    by_id, aliases = defaultdict(list), {}
    for name, row in geometry.items():
        path = pinned(
            {
                "path": str(Path(cfg["mutils_geometry_dir"]) / f"{name}.json"),
                "sha256": row["mutils_geometry_sha256"],
            }
        )
        sid = Path(read(path)["source_path"]).stem
        need(aliases.setdefault(row["slide"], sid) == sid, "Inconsistent field owner")
        need(
            all(
                fields[name][k] == row[k]
                for k in (
                    "slide",
                    "target_um",
                    "mutils_mask_sha256",
                    "hoibo_mask_sha256",
                )
            )
            and row["complete"],
            "Field result and geometry locks differ",
        )
        by_id[sid].append(name)
    panels = read(sources["e247_boxes"])
    e247 = {aliases[row["neutral_e04_slide"]] for row in panels.values()}
    e247_boxes = sum(len(f["boxes"]) for row in panels.values() for f in row["fields"])
    need(
        len(by_id) == len(aliases) == 28
        and len(fields) == 112
        and len(e247) == 4
        and e247_boxes == 42,
        "Original E245 or E247 panel size changed",
    )
    with sources["roster_seed"].open(newline="") as handle:
        roster = {
            row["slide_id"]: (float(row["target"]), row["normalized_family"])
            for row in csv.DictReader(handle)
            if row["split"] == "val"
        }
    need(
        set(by_id) <= roster.keys() and len(roster) == 304,
        "Case set leaves the E248 lock",
    )
    families = {sid: roster[sid][1] for sid in by_id}
    need(len(set(families.values())) == 28, "Matched pairs share normalized families")
    reference = locked_archive_predictions(sources["e09_predictions"], set(by_id))
    means = exact_feature_rows(sources["l2_pool"], set(by_id))
    with np.load(sources["head"], allow_pickle=False) as head:
        (i,) = np.flatnonzero(head["model_ids"].astype(str) == "l2/cm5")
        w, b = head["weights"][i], float(head["intercepts"][i])
    target, baseline = {}, {}
    pairs = defaultdict(dict)
    largest = 0.0
    for neutral, sid in aliases.items():
        y, archived = reference[sid]
        value = float(means[sid] @ w + b)
        largest = max(largest, abs(value - archived))
        need(
            y == roster[sid][0] and abs(value - archived) <= TOL,
            "Recorded target or historical ridge score differs",
        )
        target[sid], baseline[sid] = y, archived
        row = metrics["slides"][neutral]
        side = str(int(y >= 0))
        need(
            side == row["label"] and row["role"] not in pairs[row["pair"]],
            "Original matched role or class differs",
        )
        pairs[row["pair"]][row["role"]] = (
            side,
            row["diff"][JOINT],
            row["diff"]["joint_minus_marginal_product"],
            abs(y - archived),
            (y - archived) * (1 if y >= 0 else -1),
        )
    changes = []
    for _, row in sorted(pairs.items()):
        error, control = row["error"], row["control"]
        need(error[0] == control[0], "E245 pair crosses original index side")
        changes.append(
            dict(
                zip(
                    (
                        "side",
                        "joint_pair_change",
                        "marginal_adjusted_joint_pair_change",
                        "absolute_residual_pair_change",
                        "signed_shortfall_pair_change",
                    ),
                    (
                        error[0],
                        *[a - c for a, c in zip(error[1:], control[1:], strict=True)],
                    ),
                    strict=True,
                )
            )
        )
    need(
        [sum(x["side"] == side for x in changes) for side in ("0", "1")] == [8, 6],
        "Original pair counts differ",
    )
    direct = inspect_fields(
        cfg, sources, e245, fields, by_id, target, w, b, baseline, means
    )
    original_bag_keys = {row["slide_id"] for row in read(sources["e37_cases"])}
    need(
        len(direct) == 12 and len(original_bag_keys & e247) == 0,
        "Direct exact coordinate intersection differs from preregistration",
    )
    effects = np.asarray([row["excess_delta_toward_recorded_sign"] for row in direct])
    exposed = [row for row in direct if row["equivalent_tile_weight_removed"] > TOL]
    overview = {
        "archived_slide_residuals": len(by_id),
        "archived_matched_pairs": len(changes),
        "e247_selected_slides_with_parent_ridge_residual": len(e247),
        "e247_boxes_with_parent_ridge_residual_only": e247_boxes,
        "e247_selected_slides_with_local_original_l2_bag": len(
            e247 & original_bag_keys
        ),
        "same_slide_exact_l2_bags_available": len(set(by_id) & original_bag_keys),
        "e09_max_absolute_fixed_head_replay_error": largest,
        "pair_associations": archive_associations(
            changes, cfg["bootstrap_seed"], cfg["bootstrap_draws"]
        ),
        "direct_region_replay": {
            "slides": len(set(by_id) & original_bag_keys),
            "exact_fields": len(direct),
            "fields_with_intersecting_original_l2_tiles": sum(
                row["touched_tiles"] > 0 for row in direct
            ),
            "fields_with_positive_joint_weight_dose": len(exposed),
            "field_coverage_min_max": [
                min(r["unique_l2_footprint_coverage"] for r in direct),
                max(r["unique_l2_footprint_coverage"] for r in direct),
            ],
            "field_maximum_joint_removed_tile_weight": max(
                r["equivalent_tile_weight_removed"] for r in direct
            ),
            "maximum_absolute_observed_index_shift": max(
                abs(r["joint_delta"]) for r in direct
            ),
            "maximum_absolute_same_dose_control_adjusted_shift": float(
                np.max(np.abs(effects))
            ),
            "positive_dose_exact_local_effects_toward_away_or_tie": [
                int((effects > TOL).sum()),
                int((effects < -TOL).sum()),
                sum(
                    abs(row["excess_delta_toward_recorded_sign"]) <= TOL
                    for row in exposed
                ),
            ],
            "maximum_affine_or_area_parity_residual": max(
                r["maximum_parity_error"] for r in direct
            ),
            "descriptive_role_counts": {
                role: sum(row["role"] == role for row in direct) for role in ROLES
            },
        },
        "new_model_fits": 0,
        "held_test_rows": 0,
        "training_outcomes_opened": 0,
    }
    return overview, {"pair_rows": changes, "registered_field_rows": direct}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-config", type=Path, required=True)
    parser.add_argument("--sealed-config-sha256", required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(
        pinned({"path": str(args.sealed_config), "sha256": args.sealed_config_sha256})
    )
    summary, private = analyze(cfg)
    payloads = {
        name: json.dumps(data, indent=2, allow_nan=False) + "\n"
        for name, data in (
            ("aggregate.json", summary),
            ("joined.private.json", private),
        )
    }
    args.private_output.mkdir(mode=0o700, exist_ok=False)
    for name, data in payloads.items():
        with (args.private_output / name).open("x") as handle:
            handle.write(data)
    print(
        json.dumps(
            {
                "archive_join_rows": summary["archived_slide_residuals"],
                "exact_direct_fields": summary["direct_region_replay"]["exact_fields"],
            }
        )
    )


if __name__ == "__main__":
    import os

    os.umask(0o077)
    main()
