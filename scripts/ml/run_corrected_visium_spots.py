"""Re-read archived Visium spot experiments at corrected spot centres.

The original worker runs unchanged, including its quality gate and exact replay
checks. Each readout is repeated with the spots moved by the correction from
visium_spot_offset. Crops, model inputs, disks and blur doses stay the same.
Usage: run_corrected_visium_spots.py E348-1 <original worker arguments>
"""

import argparse
import importlib
import json
import sys
from contextlib import ExitStack
from unittest.mock import patch

from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring
from scripts.ml.visium_spot_offset import moved_spots


RULES = ("nominal_55um", "author_native_px_disk")
BEETLE_DOSES = "audit_e375_p13_focus_and_epithelial_channels"
HOIBO_DOSES = "audit_e381_hoibo_m2_p13_focus"
READOUTS = {
    "beetle_scales": "score_frozen",
    "beetle": "score_dose",
    "hoibo": "evaluate",
}
# Worker, archived result, and the module behind each repeated readout.
RERUNS = {
    "E348-1": (
        "audit_e348_lyon_m2_spot_scores",
        "e348-lyon-m2-spot-scorer-results.json",
        {"beetle_scales": "audit_e348_lyon_m2_spot_scores"},
    ),
    "E375-1": (
        BEETLE_DOSES,
        "e375-p13-focus-and-epithelial-channels.json",
        {"beetle": BEETLE_DOSES},
    ),
    "E376-1": (
        "audit_e376_lyon_m2_epithelial_channels",
        "e376-lyon-m2-epithelial-channel.json",
        {"beetle": "audit_e376_lyon_m2_epithelial_channels"},
    ),
    "E381-1": (HOIBO_DOSES, "e381-hoibo-m2-p13-focus.json", {"hoibo": HOIBO_DOSES}),
    "E401-1": (
        "audit_e401_p22_model_grid_blur",
        "e401-p22-model-grid-blur.json",
        {"beetle": BEETLE_DOSES, "hoibo": HOIBO_DOSES},
    ),
}


class Spots(dict):
    """Archived spot positions that also carry the corrected ones."""


class Readouts:
    """Collect archived and corrected scores from the same worker calls."""

    def __init__(self):
        self.shifts, self.rows = {}, []
        self.validate = scoring.validate_geometry

    def geometry(self, geometry, lock, **scope):
        centers, spots, hypotheses, display = self.validate(geometry, lock, **scope)
        spots = Spots(spots)
        spots.plan = geometry["experiment"]
        spots.moved, self.shifts[spots.plan] = moved_spots(
            geometry, spots, hypotheses, lock
        )
        return centers, spots, hypotheses, display

    def add(self, model, plan, scale, dose, archived, corrected):
        self.rows.append(
            {
                "model": model,
                "context_plan": plan,
                "scale": scale,
                "sigma_nominal_um": dose,
                "archived": archived,
                "corrected": corrected,
            }
        )

    def beetle_scales(self, original):
        def corrected_geometry(*args, **scope):
            centers, spots, hypotheses, display = self.geometry(*args, **scope)
            return centers, spots.moved, hypotheses, display

        def score_frozen(args, lock, **scope):
            archived = original(args, lock, **scope)
            scoring.check(
                archived["status"] == "scored_fixed_nominal_spots",
                "The original quality gate declined the capture",
            )
            with patch.object(scoring, "validate_geometry", corrected_geometry):
                corrected = original(args, lock, **scope)
            for scale in scoring.SCALES:
                pair = [
                    {"total": {rule: run["per_scale"][scale][rule] for rule in RULES}}
                    for run in (archived, corrected)
                ]
                self.add("beetle", scope["geometry_experiment"], scale, 0.0, *pair)
            return archived

        return score_frozen

    def beetle(self, original):
        def channels(result):
            return result["by_channel"] if isinstance(result, dict) else result[0]

        def score_dose(model, grids, spots, mpp, radii, dose):
            archived = original(model, grids, spots, mpp, radii, dose)
            corrected = original(model, grids, spots.moved, mpp, radii, dose)
            pair = channels(archived), channels(corrected)
            self.add("beetle", spots.plan, "base", dose, *pair)
            return archived

        return score_dose

    def hoibo(self, original):
        def channels(result):
            rules = {
                rule: row["hoibo_spot_means"]
                for rule, row in result[0]["disk_rules"].items()
            }
            names = next(iter(rules[RULES[0]].values()))
            return {
                name: {
                    rule: scoring.compared({k: v[name] for k, v in means.items()})
                    for rule, means in rules.items()
                }
                for name in names
            }

        def evaluate(capture, model, dose):
            images, spots, *rest = capture
            archived = original(capture, model, dose)
            corrected = original((images, spots.moved, *rest), model, dose)
            pair = channels(archived), channels(corrected)
            self.add("hoibo", spots.plan, "base", dose, *pair)
            return archived

        return evaluate

    def sign_changes(self):
        """Check every spot mean against its bound and list reversed contrasts."""
        changes = []
        for row in self.rows:
            bound = self.shifts[row["context_plan"]][
                "maximum_possible_spot_mean_change"
            ]
            for channel, rules in row["corrected"].items():
                for rule, new in rules.items():
                    old = row["archived"][channel][rule]
                    scoring.check(
                        all(
                            abs(value - old["spot_means"][spot]) <= bound + 1e-6
                            for spot, value in new["spot_means"].items()
                        ),
                        "A spot mean changed more than its disk exchange allows",
                    )
                    changes += [
                        {
                            key: row[key]
                            for key in (
                                "model",
                                "context_plan",
                                "scale",
                                "sigma_nominal_um",
                            )
                        }
                        | {
                            "channel": channel,
                            "disk_rule": rule,
                            "pair": pair,
                            "archived": before,
                            "corrected": new["tumor_minus_fibrous"][pair],
                        }
                        for pair, before in old["tumor_minus_fibrous"].items()
                        if (before > 0) != (new["tumor_minus_fibrous"][pair] > 0)
                    ]
        return changes


def run(experiment, arguments):
    worker, result, modules = RERUNS[experiment]
    archive = scoring.REPORT / result
    if not archive.is_file():
        raise SystemExit(f"Missing archived result needed for the replay: {archive}")
    archived = json.loads(archive.read_bytes())
    worker = importlib.import_module(f"scripts.ml.{worker}")
    readouts, write = Readouts(), scoring.write

    def finish(path, replay):
        replay = json.loads(json.dumps(replay))
        scoring.check(
            all(archived.get(key) == value for key, value in replay.items()),
            "The original result did not replay exactly",
        )
        write(
            path,
            {
                "experiment": experiment,
                "original_experiment": replay["experiment"],
                "original_result_replayed_exactly": True,
                "spot_shift_by_context_plan": readouts.shifts,
                "contrast_sign_changes": readouts.sign_changes(),
                "readouts": readouts.rows,
            },
        )

    patches = [
        patch.object(scoring, "validate_geometry", readouts.geometry),
        patch.object(scoring, "write", finish),
        patch.object(sys, "argv", [worker.__file__, *arguments]),
    ]
    for kind, name in modules.items():
        module = importlib.import_module(f"scripts.ml.{name}")
        repeat = getattr(readouts, kind)
        readout = READOUTS[kind]
        patches.append(patch.object(module, readout, repeat(getattr(module, readout))))
    with ExitStack() as stack:
        for item in patches:
            stack.enter_context(item)
        worker.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=RERUNS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    run(args.experiment, args.arguments)


if __name__ == "__main__":
    main()
