"""Constant 35 s baseline: always predict 35 seconds to the first N2 epoch.

35 s is the constant that minimises the competition's W-bMAE on the public Muse
recordings (SO-005; the organizers' reference constant is the same value and
scores 60.7 on the warm-up test set). It needs no weights and no training, and
uses only what the worker image already carries.
"""

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.baselines import MedianRegressor


class Solver(CompetSolver):

    name = "Constant-35s"

    def load_model(self, meta):
        return MedianRegressor(value=35.0)
