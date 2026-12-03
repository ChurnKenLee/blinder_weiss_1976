"""Compare fully validated local solutions to the deterministic lifecycle problem."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .diagnostics import PathDiagnostics, diagnose_path
from .model import ModelParams, benchmark_params
from .solver import CollocationResult, SolverConfig, solve_lifecycle
from .transcription import make_initial_guess


@dataclass(frozen=True)
class PathCandidate:
    start: str
    path: CollocationResult
    diagnostics: PathDiagnostics


@dataclass(frozen=True)
class MultistartResult:
    candidates: tuple[PathCandidate, ...]

    @property
    def best_accepted(self) -> PathCandidate | None:
        """Highest lifetime utility among fully accepted candidates, or None."""
        return max(
            (c for c in self.candidates if c.diagnostics.accepted_success),
            key=lambda c: c.path.lifetime_utility,
            default=None,
        )


def solve_lifecycle_multistart(
    params: ModelParams | None = None,
    config: SolverConfig | None = None,
    *,
    starts: Mapping[str, np.ndarray] | None = None,
) -> MultistartResult:
    """Solve from each start and run full diagnostics before ranking by utility.

    The default guesses devote 0% and 80% of working time to training.
    Supply named decision vectors to continue alternative paths on this mesh.
    """
    params = benchmark_params() if params is None else params
    config = SolverConfig(intervals=48, scale_slsqp_variables=True) if config is None else config
    if starts is None:
        starts = {
            name: make_initial_guess(params, config.intervals, investment_share=share)
            for name, share in (("low_training", 0.0), ("high_training", 0.8))
        }
    if not starts:
        raise ValueError("At least one starting path is required")
    candidates = []
    for name, decision in starts.items():
        path = solve_lifecycle(params, config, initial_decision=decision)
        candidates.append(PathCandidate(name, path, diagnose_path(path)))
    return MultistartResult(tuple(candidates))
