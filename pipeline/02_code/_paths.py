"""Shared path resolution for the pipeline (manuscript) reproduction bundle.

Every script in 02_code/ imports this instead of carrying the original
Windows absolute paths (C:/Users/... / OneDrive) that the analysis was
first run under. Nothing else about the analysis logic is changed.

Layout assumed:
    pipeline/
      01_data/      transitions.pkl, test_predictions.csv, ...
      02_code/      this file + the scripts
      03_results/   the frozen result files reported in the manuscript
      04_figures/   the figures as submitted + their source renders
      _rerun/       everything a re-run writes (never overwrites 03_results)
"""
import os

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE   = os.path.dirname(CODE_DIR)

DATA_DIR    = os.path.join(BUNDLE, "01_data")
RESULTS_DIR = os.path.join(BUNDLE, "03_results")
FIG_DIR     = os.path.join(BUNDLE, "04_figures")

# A re-run must never clobber the frozen manuscript outputs, so everything
# a script writes goes here instead.
RERUN_DIR   = os.path.join(BUNDLE, "_rerun")
RERUN_FIGS  = os.path.join(RERUN_DIR, "figs")
os.makedirs(RERUN_FIGS, exist_ok=True)

TRANSITIONS_PKL  = os.path.join(DATA_DIR, "transitions.pkl")
TEST_PREDICTIONS = os.path.join(DATA_DIR, "test_predictions.csv")
THRESHOLDS_JSON  = os.path.join(RESULTS_DIR, "thresholds.json")
BEST_PARAMS_JSON = os.path.join(RESULTS_DIR, "best_hyperparameters.json")
TRANSITION_PERF  = os.path.join(RESULTS_DIR, "transition_performance.csv")


def load_transitions():
    """Read transitions.pkl, tolerating the pandas StringDtype pickle change.

    transitions.pkl was written by an older pandas; pandas >= 2.1 changed the
    StringDtype/StringArray pickle contract. These two shims make the old
    pickle loadable without touching the data.
    """
    import numpy as np
    import pandas as pd
    from pandas.core.arrays.string_ import StringDtype, StringArray

    _orig_init = StringDtype.__init__

    def _patched_init(self, storage=None, *a, **k):
        _orig_init(self, storage)

    def _patched_setstate(self, state):
        if isinstance(state, tuple) and len(state) == 2 and not isinstance(state[0], np.ndarray):
            arr = state[1]
        elif isinstance(state, tuple):
            arr = state[0]
        else:
            arr = state
        self.__init__(np.asarray(arr, dtype=object), copy=False)

    StringDtype.__init__ = _patched_init
    StringArray.__setstate__ = _patched_setstate
    return pd.read_pickle(TRANSITIONS_PKL).reset_index(drop=True)
