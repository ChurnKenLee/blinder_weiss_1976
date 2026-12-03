"""Checked model counterpart for the Plan 2 ASEC measurement specification."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .diagnostics import late_mean_hours, pilot_moments
from .model import ModelParams, benchmark_params
from .multistart import MultistartResult, PathCandidate, solve_lifecycle_multistart
from .solver import CollocationResult, SolverConfig
from .transcription import interpolate_decision

SPEC_ID = "bw-asec-entry1983-v1"
# Joint-search rectangle supported by the 48/96-interval identification study.
SEARCH_BOUNDS = {
    "human_capital_productivity": (0.22 * np.exp(-0.02), 0.22 * np.exp(0.02)),
    "leisure_weight": (np.exp(-0.02), np.exp(0.02)),
}
FIT_UNITS = {"earnings_growth": "log_points", "mean_hours": "time_share"}
HOLDOUT_UNITS = {"late_mean_hours": "time_share"}
# Maximum node difference in either hours or training time, on the same mesh.
DISTINCT_PATH_TOLERANCE = 0.001


@dataclass(frozen=True)
class CandidateMoments:
    """Gap is selected minus candidate utility. Moment differences use the opposite sign."""

    candidate: PathCandidate
    fit: dict[str, float]
    failure: str | None
    control_distance: float | None
    utility_gap: float | None
    fit_minus_selected: dict[str, float]


@dataclass(frozen=True)
class PilotPrediction:
    """A failure makes the evaluation ineligible. All solver diagnostics survive."""

    spec_id: str
    units: dict[str, str]
    fit: dict[str, float]
    holdout: dict[str, float]
    failure: str | None
    selected: PathCandidate | None
    candidates: tuple[CandidateMoments, ...]
    distinct_utility_gap: float | None


def _control_distance(left: CollocationResult, right: CollocationResult) -> float:
    return float(
        max(
            np.max(abs(left.hours - right.hours)),
            np.max(abs(left.training_time - right.training_time)),
        )
    )


def _measure(trial: MultistartResult, include_holdout: bool) -> PilotPrediction:
    selected = trial.best_accepted
    fitted = {}
    errors = {}
    for candidate in trial.candidates:
        try:
            fitted[candidate.start] = pilot_moments(candidate.path, market_work=True)
        except ValueError as error:
            errors[candidate.start] = str(error)
    fit = {} if selected is None else fitted.get(selected.start, {})
    failure = "No accepted path" if selected is None else errors.get(selected.start)
    holdout = {}
    if include_holdout and selected is not None and failure is None:
        try:
            holdout["late_mean_hours"] = late_mean_hours(selected.path)
        except ValueError as error:
            failure = str(error)

    rows = []
    distinct_gaps = []
    for candidate in trial.candidates:
        distance = None
        gap = None
        moments = fitted.get(candidate.start, {})
        if selected is not None:
            distance = _control_distance(candidate.path, selected.path)
            gap = selected.path.lifetime_utility - candidate.path.lifetime_utility
            if candidate.diagnostics.accepted_success and distance > DISTINCT_PATH_TOLERANCE:
                distinct_gaps.append(gap)
        rows.append(
            CandidateMoments(
                candidate,
                moments,
                errors.get(candidate.start),
                distance,
                gap,
                {key: moments[key] - fit[key] for key in fit if key in moments},
            )
        )
    units = FIT_UNITS | (HOLDOUT_UNITS if include_holdout else {})
    return PilotPrediction(
        SPEC_ID,
        units,
        fit,
        holdout,
        failure,
        selected,
        tuple(rows),
        min(distinct_gaps, default=None),
    )


@lru_cache(maxsize=1)
def _reference_trial() -> MultistartResult:
    # This fixed pair exposes both known optima from the two standard starts.
    return solve_lifecycle_multistart(benchmark_params(human_capital_productivity=0.209))


def _solve_with_continuation(
    params: ModelParams,
    intervals: int,
    seeds: tuple[PathCandidate, ...],
    prefix: str,
) -> MultistartResult:
    config = SolverConfig(intervals=intervals, scale_slsqp_variables=True)
    standard = solve_lifecycle_multistart(params, config)
    starts = {}
    representatives: list[PathCandidate] = []
    # Carry each distinct coarse solution, even one rejected on its original
    # mesh. A guess has to pass the full checks anew at the destination.
    for seed in seeds:
        path = seed.path
        if not np.isfinite(path.decision).all() or any(
            _control_distance(path, other.path) <= DISTINCT_PATH_TOLERANCE
            for other in representatives
        ):
            continue
        representatives.append(seed)
        starts[f"{prefix}/{seed.start}"] = (
            path.decision
            if path.config.intervals == intervals
            else interpolate_decision(
                path.decision, path.config.intervals, intervals, params.horizon
            )
        )
    if not starts:
        return standard
    warm = solve_lifecycle_multistart(params, config, starts=starts)
    return MultistartResult(standard.candidates + warm.candidates)


def refine_pilot_prediction(
    prediction: PilotPrediction,
    *,
    intervals: int = 96,
    include_holdout: bool = False,
) -> PilotPrediction:
    """Interpolate distinct candidates and keep both cold starts at the new mesh."""
    seeds = tuple(row.candidate for row in prediction.candidates)
    trial = _solve_with_continuation(seeds[0].path.params, intervals, seeds, "refine")
    return _measure(trial, include_holdout)


def predict_pilot_moments(
    human_capital_productivity: float,
    leisure_weight: float,
    *,
    intervals: int = 48,
    include_holdout: bool = False,
    human_capital_depreciation: float = ModelParams().human_capital_depreciation,
    training_pay_adjustment: float = 0.0,
    leisure_power: float = ModelParams().leisure_power,
) -> PilotPrediction:
    """Predict fitted moments using fixed starts, full checks and utility selection.

    Optional held-out hours are measured only after selection. Inspect
    `failure` before using any prediction. The fixed continuation guesses do
    not depend on which other parameter pairs the caller has evaluated.
    """
    if not all(np.isfinite(x) and x > 0 for x in (human_capital_productivity, leisure_weight)):
        raise ValueError("Productivity and leisure weight must be finite and positive")
    if not np.isfinite(human_capital_depreciation) or human_capital_depreciation < 0:
        raise ValueError("Human capital depreciation must be finite and nonnegative")
    if not np.isfinite(leisure_power) or leisure_power >= 1 or leisure_power == 0:
        raise ValueError("Leisure power must be finite, below one, and nonzero")
    params = benchmark_params(
        human_capital_productivity=human_capital_productivity,
        leisure_weight=leisure_weight,
        leisure_power=leisure_power,
        human_capital_depreciation=human_capital_depreciation,
        training_pay_adjustment=training_pay_adjustment,
        consumption_weight=1.0,
    )
    reference = _reference_trial()
    trial = (
        reference
        if params == reference.candidates[0].path.params
        else _solve_with_continuation(params, 48, reference.candidates, "reference")
    )
    prediction = _measure(trial, include_holdout and intervals == 48)
    if intervals == 48:
        return prediction
    return refine_pilot_prediction(prediction, intervals=intervals, include_holdout=include_holdout)
