"""Bounded minimum distance for the frozen Plan 2 moments and Plan 3 domain."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .identification import (
    FIT_UNITS,
    HOLDOUT_UNITS,
    SEARCH_BOUNDS,
    SPEC_ID,
    PilotPrediction,
    predict_pilot_moments,
    refine_pilot_prediction,
)
from .model import benchmark_params

PARAMETERS = tuple(SEARCH_BOUNDS)
UNITS = FIT_UNITS | HOLDOUT_UNITS
SPEC_PATH = Path(__file__).resolve().parents[2] / "r" / "measurement_spec.json"
SYNTHETIC_ID = SPEC_ID + "-synthetic"
# Fixed before recovery, based on Plan 3's same-family repeatability and scaled SVD.
MOMENT_TOLERANCES = {"earnings_growth": 1e-4, "mean_hours": 2e-5}
LOG_PARAMETER_TOLERANCE = 5e-4
DISTINCT_LOG_DISTANCE = 2 * LOG_PARAMETER_TOLERANCE
TARGET_COLUMNS = ("spec_id", "moment_id", "role", "value", "se", "unit", "n")
OUTER_OPTIONS = {
    "initial_tr_radius": 0.5,
    "final_tr_radius": 2e-4,
    "f_target": math.log1p(1e-6),
}


@dataclass(frozen=True)
class Target:
    value: float
    se: float | None
    scale: float | None
    scale_source: str | None
    n: int

    def standardize(self, residual: float) -> float:
        if self.scale is None:
            raise ValueError("Missing scale for a standardized residual")
        return residual / self.scale


def read_spec(path: Path) -> dict:
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict):
        raise ValueError("Expected a measurement specification object")
    kind = spec.get("data_kind")
    if (kind, spec.get("spec_id")) not in (("empirical", SPEC_ID), ("synthetic", SYNTHETIC_ID)):
        raise ValueError("Expected the frozen empirical or model-generated synthetic specification")
    if kind == "synthetic":
        generation = spec.get("generation", {})
        truth = generation.get("parameters") if isinstance(generation, dict) else None
        if (
            not isinstance(truth, dict)
            or generation.get("intervals") not in (48, 96)
            or not all(
                isinstance(truth.get(k), (int, float)) and math.isfinite(truth[k]) and truth[k] > 0
                for k in PARAMETERS
            )
        ):
            raise ValueError("Synthetic specification requires generating parameters and mesh")
    # A reused ID must still denote the exact observation rules the evaluator implements.
    reference = json.loads(SPEC_PATH.read_text())
    for key, value in reference.items():
        if key not in ("data_kind", "spec_id") and spec.get(key) != value:
            raise ValueError(f"Measurement specification differs from Plan 2 at {key}")
    return spec


def read_bounds(path: Path | None) -> dict:
    if path is None:
        return dict(SEARCH_BOUNDS)
    config = json.loads(path.read_text())
    expected = benchmark_params()._asdict()
    # Earlier Plan 3 manifests predate the optional change to the job frontier.
    legacy = {k: v for k, v in expected.items() if k != "training_pay_adjustment"}
    if (
        not isinstance(config, dict)
        or config.get("spec_id") != SPEC_ID
        or config.get("benchmark") not in (expected, legacy)
    ):
        raise ValueError("Identification specification or fixed benchmark differs from Plan 3")
    bounds = config.get("recommended_bounds", {})
    if not isinstance(bounds, dict) or set(bounds) != set(PARAMETERS):
        raise ValueError("Expected the Plan 3 two-parameter identification bounds")
    for key, (low, high) in SEARCH_BOUNDS.items():
        limits = bounds[key]
        if not (
            isinstance(limits, list)
            and len(limits) == 2
            and all(isinstance(x, (int, float)) for x in limits)
            and low <= limits[0] < limits[1] <= high
        ):
            raise ValueError(f"Bounds for {key} must lie inside the identified rectangle")
    return {key: tuple(bounds[key]) for key in PARAMETERS}


def read_targets(path: Path, spec: dict, scales: dict[str, float]) -> dict[str, Target]:
    for key, scale in scales.items():
        if key not in UNITS or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Unknown moment or invalid explicit scale for {key}")
    targets = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(TARGET_COLUMNS):
            raise ValueError(f"Expected target columns {TARGET_COLUMNS}")
        for row in reader:
            key = row["moment_id"]
            if None in row or None in row.values() or row["spec_id"] != spec["spec_id"]:
                raise ValueError(f"Malformed target row or wrong spec_id for {key}")
            if key not in UNITS or key in targets:
                raise ValueError(f"Unknown or duplicate moment_id {key}")
            role = "fit" if key in FIT_UNITS else "holdout"
            if row["role"] != role or row["unit"] != UNITS[key]:
                raise ValueError(f"Wrong role or unit for {key}")
            value, n = float(row["value"]), int(row["n"])
            if not math.isfinite(value) or n <= 0:
                raise ValueError(f"Expected a finite target and positive count for {key}")
            se = None if row["se"].strip().upper() in ("", "NA", "NAN") else float(row["se"])
            if se is not None and (not math.isfinite(se) or se < 0):
                raise ValueError(f"Invalid SE for {key}")
            scale, source = (se, "target SE") if se else (None, None)
            if key in scales:
                scale, source = scales[key], "explicit"
            if role == "fit" and scale is None:
                raise ValueError(f"No positive SE for {key}. Supply --scale {key}=VALUE")
            targets[key] = Target(value, se, scale, source, n)
    if missing := UNITS.keys() - targets.keys():
        raise ValueError(f"Missing target rows {sorted(missing)}")
    return targets


def score(prediction, fitted: dict[str, Target]) -> tuple[float | None, str | None]:
    if prediction.failure or prediction.selected is None:
        return None, prediction.failure or "No accepted path"
    if prediction.spec_id != SPEC_ID or any(
        prediction.units.get(k) != u for k, u in FIT_UNITS.items()
    ):
        raise ValueError("Model returned an incompatible measurement specification")
    distance = 0.0
    for key in FIT_UNITS:
        value = prediction.fit.get(key)
        if value is None or not math.isfinite(value):
            return None, f"Undefined fitted moment {key}"
        target = fitted[key]
        residual = target.standardize(value - target.value)
        distance += residual * residual
    if not math.isfinite(distance):
        return None, "Nonfinite minimum-distance objective"
    return distance, None


@dataclass
class Evaluation:
    pair: tuple[float, float]
    intervals: int
    objective: float | None
    failure: str | None
    prediction: PilotPrediction | None

    @property
    def distance(self) -> float:
        return math.sqrt(self.objective) if self.objective is not None else math.inf

    def summary(self) -> dict:
        p = self.prediction
        selected = p.selected if p else None
        return {
            **dict(zip(PARAMETERS, self.pair, strict=True)),
            "intervals": self.intervals,
            "objective": self.objective,
            "failure": self.failure,
            "fit": p.fit if p else {},
            "selected_start": selected.start if selected else None,
            "utility": selected.path.lifetime_utility if selected else None,
            "regime_sequence": selected.diagnostics.regime_sequence if selected else None,
            "distinct_utility_gap": p.distinct_utility_gap if p else None,
            "candidates": [
                {
                    "start": c.candidate.start,
                    "status": c.candidate.path.status,
                    "message": c.candidate.path.message,
                    "accepted": c.candidate.diagnostics.accepted_success,
                    "failed_checks": c.candidate.diagnostics.failed_checks,
                    "utility": c.candidate.path.lifetime_utility,
                    "moment_failure": c.failure,
                    "fit": c.fit,
                }
                for c in (p.candidates if p else ())
            ],
        }


def evaluate_pair(pair, mesh, fitted, *, predictor=predict_pilot_moments, refine_from=None):
    """Score the utility-selected path, retaining all candidates and numerical failures."""
    prediction = None
    try:
        if refine_from is None:
            prediction = predictor(*pair, intervals=mesh)
        else:
            prediction = refine_pilot_prediction(refine_from, intervals=mesh)
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        value, failure = None, f"{type(exc).__name__}: {exc}"
    else:
        value, failure = score(prediction, fitted)
    return Evaluation(pair, mesh, value, failure, prediction)


class Search:
    """One run owns its fitted targets, predictor, cache and evaluation log."""

    def __init__(self, targets, bounds, intervals, record, predictor=predict_pilot_moments):
        self.fitted = {key: targets[key] for key in FIT_UNITS}
        self.bounds = np.asarray([bounds[k] for k in PARAMETERS], dtype=float)
        self.intervals = intervals
        self.record = record
        self.predictor = predictor
        self.cache = {}
        self.cache_hits = 0

    def evaluate(self, pair, stage, *, intervals=None, fresh=False, refine_from=None) -> Evaluation:
        mesh = self.intervals if intervals is None else intervals
        pair = (float(pair[0]), float(pair[1]))
        key = (pair, mesh)
        # Refinement is tied to the actual coarse candidates and always bypasses the cache.
        fresh = fresh or refine_from is not None
        if not fresh and key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        ev = evaluate_pair(
            pair, mesh, self.fitted, predictor=self.predictor, refine_from=refine_from
        )
        self.record({"stage": stage, **ev.summary()})
        if not fresh:
            self.cache[key] = ev
        return ev

    def run(self, max_evals: int, *, initial_pairs=()) -> tuple[list[Evaluation], list[dict]]:
        """Search [-1,1]^2 in log parameters. A fresh checked solve qualifies each finalist."""
        log_bounds = np.log(self.bounds)
        center, radius = log_bounds.mean(axis=1), np.diff(log_bounds, axis=1).ravel() / 2

        def decode(x):
            return np.clip(np.exp(center + radius * np.asarray(x)), *self.bounds.T)

        grid = [(x, self.evaluate(decode(x), "grid")) for x in product((-1, 0, 1), repeat=2)]
        for pair in initial_pairs:
            if not np.all((self.bounds[:, 0] <= pair) & (pair <= self.bounds[:, 1])):
                raise ValueError(f"Initial pair outside search bounds: {pair}")
            x = tuple((np.log(pair) - center) / radius)
            if not any(np.allclose(x, old, rtol=0, atol=1e-12) for old, _ in grid):
                grid.append((x, self.evaluate(pair, "initial_pair")))
        valid = sorted((e.objective, x) for x, e in grid if e.objective is not None)
        if not valid:
            raise ValueError(
                "All grid evaluations failed. See evaluations.jsonl for inner diagnostics"
            )
        # Keep three distinct starts even when some grid points failed.
        starts = ([x for _, x in valid] + [x for x, e in grid if e.failure])[:3]
        outcomes = []
        verified = {}
        for index, x in enumerate(starts):
            stage = f"outer_{index + 1}"

            def objective(z, stage=stage):
                ev = self.evaluate(decode(z), stage)
                # log1p preserves ranking. Even the largest finite double maps below 710.
                return math.log1p(ev.objective) if ev.objective is not None else 1e6

            # COBYQA interpolates the scalar objective without economic or solver derivatives.
            result = minimize(
                objective,
                x,
                method="COBYQA",
                bounds=[(-1, 1)] * 2,
                options={**OUTER_OPTIONS, "maxfev": max_evals},
            )
            candidate = self.evaluate(decode(result.x), stage + "_verify", fresh=True)
            outcomes.append(
                {
                    "start": list(decode(x)),
                    "returned": candidate.pair,
                    "success": bool(result.success),
                    "status": int(result.status),
                    "message": str(result.message),
                    "nfev": int(result.nfev),
                    "verified_objective": candidate.objective,
                    "failure": candidate.failure,
                }
            )
            if candidate.objective is not None:
                verified[candidate.pair] = candidate
        # Preserve a better feasible grid/trial point if a penalized optimizer returned elsewhere.
        best_seen = sorted(
            (e for e in self.cache.values() if e.objective is not None), key=lambda e: e.objective
        )
        for trial in best_seen:
            if verified and trial.distance >= min(e.distance for e in verified.values()):
                break
            if trial.pair in verified:
                continue
            check = self.evaluate(trial.pair, "best_seen_verify", fresh=True)
            if check.objective is not None:
                verified[check.pair] = check
        if not verified:
            raise ValueError("No feasible optimum passed a fresh solve. See evaluations.jsonl")
        return sorted(verified.values(), key=lambda e: e.objective), outcomes
