"""E644-1: run the E644 worker on corrected epithelium scores.

E644 seeds its random-removal control with the worker's ``EXPERIMENT``. The
corrected-epithelium entry point renames the worker that it runs, which would
draw a different control. This module takes the new name instead, so the control
keeps the E644 draw and only the result is labelled E644-1.
"""

from scripts.ml import run_e644_h1_e597_opening_panther_fcos as e644


EXPERIMENT = "E644-1"


def main():
    run = e644.run

    def labelled(*args, **kwargs):
        return run(*args, **kwargs) | {"experiment": EXPERIMENT}

    e644.run = labelled
    e644.main()
