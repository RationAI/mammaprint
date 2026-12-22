"""Measure abstention on the corrected E642-1 test predictions (E643-1).

E643 accepts only an E642 receipt and writes E636 into its report and figure. This
worker runs the E643 source with those names changed and nothing else.
"""

from pathlib import Path
from types import ModuleType

from scripts.ml import run_e643_e636_abstention as e643


NAMES = {
    'EXPERIMENT = "E643"': 'EXPERIMENT = "E643-1"',
    'receipt["experiment"] != "E642"': 'receipt["experiment"] != "E642-1"',
    '"# E636 abstention study"': '"# E636-1 abstention study"',
    'title="E636 risk-coverage"': 'title="E636-1 risk-coverage"',
}


def renamed_worker():
    source = Path(e643.__file__).read_text(encoding="utf-8")
    for old, new in NAMES.items():
        if source.count(old) != 1:
            raise ValueError(f"Expected {old!r} exactly once in the E643 worker")
        source = source.replace(old, new)
    worker = ModuleType("e643_1")
    exec(compile(source, e643.__file__, "exec"), worker.__dict__)
    return worker


if __name__ == "__main__":
    renamed_worker().main()
