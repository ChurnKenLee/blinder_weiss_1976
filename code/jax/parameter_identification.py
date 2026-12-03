"""Reproduce the model-side two-parameter identification study from the project root."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from blinder_weiss.diagnostics import late_mean_hours
from blinder_weiss.identification import (
    DISTINCT_PATH_TOLERANCE,
    FIT_UNITS,
    HOLDOUT_UNITS,
    SEARCH_BOUNDS,
    SPEC_ID,
    PilotPrediction,
    predict_pilot_moments,
    refine_pilot_prediction,
)
from blinder_weiss.model import benchmark_params
from blinder_weiss.solver import SolverConfig

FIT = tuple(FIT_UNITS)
PARAMETERS = ("human_capital_productivity", "leisure_weight")
MESH_TOLERANCES = {"earnings_growth": 0.01, "mean_hours": 0.005}
STEPS = (0.01, 0.02)
CENTER = (0.22, 1.0)


def study_points() -> dict[str, tuple[float, float]]:
    points = {"center": CENTER}
    for i, axis in enumerate(("a", "w")):
        for sign, factor in (("lo", 0.95), ("hi", 1.05)):
            pair = list(CENTER)
            pair[i] = round(pair[i] * factor, 6)
            points[f"{axis}_{sign}"] = (pair[0], pair[1])
        for step in STEPS:
            for sign in (-1, 1):
                pair = list(CENTER)
                pair[i] *= math.exp(sign * step)
                points[f"{axis}{sign * round(step * 100):+}"] = (pair[0], pair[1])
    for a_sign, a in (("lo", 0.209), ("hi", 0.231)):
        for w_sign, w in (("lo", 0.95), ("hi", 1.05)):
            points[f"outer_{a_sign}_{w_sign}"] = (a, w)
    for a_sign in (-1, 1):
        for w_sign in (-1, 1):
            points[f"inner_{a_sign:+}_{w_sign:+}"] = (
                CENTER[0] * math.exp(a_sign * 0.02),
                math.exp(w_sign * 0.02),
            )
    # Resolve the utility crossing between the low-productivity axis and center.
    for a in (0.210, 0.211, 0.212):
        points[f"a_{a:.3f}"] = (a, 1.0)
    # Midway between the two mesh-specific crossings estimated from utility
    # gaps at 0.209, 0.210 and 0.211. Only utilities entered this choice.
    points["near_tie"] = (0.210468, 1.0)
    return points


def describe(prediction: PilotPrediction) -> dict:
    rows = []
    for measured in prediction.candidates:
        c = measured.candidate
        rows.append(
            {
                "start": c.start,
                "diagnostics": c.diagnostics.as_dict(),
                "optimizer_status": c.path.status,
                "optimizer_message": c.path.message,
                "iterations": c.path.iterations,
                "fit": measured.fit,
                "failure": measured.failure,
                "max_control_distance_from_selected": measured.control_distance,
                "utility_gap": measured.utility_gap,
                "fit_minus_selected": measured.fit_minus_selected,
                "time": c.path.time.tolist(),
                "hours": c.path.hours.tolist(),
                "training_time": c.path.training_time.tolist(),
            }
        )
    selected = prediction.selected
    return {
        "intervals": prediction.candidates[0].candidate.path.config.intervals,
        "selected_start": selected.start if selected is not None else None,
        "utility": selected.path.lifetime_utility if selected is not None else None,
        "fit": prediction.fit,
        "failure": prediction.failure,
        "distinct_utility_gap": prediction.distinct_utility_gap,
        "candidates": rows,
    }


def solve_point(item: tuple[str, tuple[float, float]]) -> tuple[str, dict, list]:
    name, (a, w) = item
    coarse = predict_pilot_moments(a, w)
    fine = refine_pilot_prediction(coarse)
    runs = [describe(coarse), describe(fine)]
    held_out = []
    for prediction, run in zip((coarse, fine), runs, strict=True):
        moment = None
        error = prediction.failure
        if prediction.selected is not None:
            try:
                moment = late_mean_hours(prediction.selected.path)
                error = None
            except ValueError as exc:
                error = str(exc)
        held_out.append(
            {
                "point": name,
                "intervals": run["intervals"],
                "late_mean_hours": moment,
                "failure": error,
            }
        )
    print(f"Finished {name} ({a:.6f}, {w:.6f})", flush=True)
    return name, dict(zip(PARAMETERS, (a, w), strict=True)) | {"runs": runs}, held_out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    # Integration failures can leave NaNs in rejected candidates' diagnostics.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(json_safe(data), indent=2, allow_nan=False) + "\n")


def control_profile(candidate: dict) -> np.ndarray:
    grid = np.linspace(0, 70, 281)
    return np.array(
        [np.interp(grid, candidate["time"], candidate[key]) for key in ("hours", "training_time")]
    )


def classify_paths(data: dict) -> None:
    # Use solved profiles at the known coexistence point as references across
    # parameters and meshes. The ordering gives the two families their names.
    anchor = data["a_lo"]["runs"][0]
    profiles = sorted(
        (control_profile(c) for c in anchor["candidates"] if c["diagnostics"]["accepted_success"]),
        key=lambda profile: np.mean(profile[0]),
    )
    if len(profiles) != 2 or np.max(abs(profiles[0] - profiles[1])) <= DISTINCT_PATH_TOLERANCE:
        raise ValueError("Two distinct accepted reference profiles are required at (0.209, 1)")
    for point in data.values():
        for run in point["runs"]:
            run["family"] = None
            for candidate in run["candidates"]:
                profile = control_profile(candidate)
                distances = {
                    name: float(np.sqrt(np.mean((profile - ref) ** 2)))
                    for name, ref in zip(("short", "long"), profiles, strict=True)
                }
                candidate["reference_rms_distance"] = distances
                family = min(distances, key=lambda name: distances[name])
                candidate["family"] = family
                if candidate["start"] == run["selected_start"]:
                    run["family"] = family


def fit_vector(row: dict) -> np.ndarray:
    return np.array([row["fit"][moment] for moment in FIT])


def row_scales(targets: Path | None) -> tuple[dict[str, float], dict[str, str]]:
    scales = MESH_TOLERANCES.copy()
    sources = dict.fromkeys(FIT, "provisional mesh tolerance")
    if targets is None:
        return scales, sources

    seen = set()
    with targets.open(newline="") as stream:
        for row in csv.DictReader(stream):
            moment = row["moment_id"]
            if row["spec_id"] != SPEC_ID or moment not in FIT:
                continue
            if moment in seen or row["role"] != "fit" or row["unit"] != FIT_UNITS[moment]:
                raise ValueError(f"Duplicate or incompatible fitted row for {moment}")
            seen.add(moment)
            if row["se"].strip().upper() in ("", "NA", "NAN"):
                continue
            se = float(row["se"])
            if not math.isfinite(se) or se < 0:
                raise ValueError(f"Invalid standard error for {moment}")
            if se > 0:
                scales[moment] = se
                sources[moment] = f"empirical SE from {targets}"
    if seen != set(FIT):
        raise ValueError(f"Expected both empirical fitted rows for {SPEC_ID} in {targets}")
    return scales, sources


def summarize(data: dict, output: Path, scales: dict, sources: dict) -> None:
    try:
        classify_paths(data)
    finally:
        write_json(output / "candidates.json", data)
    point_rows = []
    for name, point in data.items():
        coarse, fine = point["runs"]
        delta = (
            fit_vector(fine) - fit_vector(coarse)
            if not (coarse["failure"] or fine["failure"])
            else (None, None)
        )
        for run in point["runs"]:
            point_rows.append(
                {
                    "point": name,
                    **{key: point[key] for key in PARAMETERS},
                    "intervals": run["intervals"],
                    "family": run["family"],
                    "selected_start": run["selected_start"],
                    "utility": run["utility"],
                    **{key: run["fit"].get(key) for key in FIT},
                    "accepted": sum(
                        c["diagnostics"]["accepted_success"] for c in run["candidates"]
                    ),
                    "attempted": len(run["candidates"]),
                    "distinct_utility_gap": run["distinct_utility_gap"],
                    "mesh_delta_growth": delta[0],
                    "mesh_delta_hours": delta[1],
                    "failure": run["failure"],
                }
            )
    write_csv(output / "points.csv", point_rows)
    write_json(output / "sensitivity.json", sensitivity(data, scales))
    write_csv(output / "one_sided.csv", side_responses(data))
    write_json(
        output / "specification.json",
        {
            "spec_id": SPEC_ID,
            "final_observation_rules": True,
            "measurement_spec": "code/r/measurement_spec.json",
            "recommended_bounds": SEARCH_BOUNDS,
            "benchmark": benchmark_params()._asdict(),
            "parameter_order": PARAMETERS,
            "outer_bounds": [[0.209, 0.231], [0.95, 1.05]],
            "solver": asdict(SolverConfig(intervals=48, scale_slsqp_variables=True)),
            "refinement_intervals": 96,
            "log_steps": STEPS,
            "moment_order": FIT,
            "units": FIT_UNITS | HOLDOUT_UNITS,
            "row_scales": scales,
            "scales_source": sources,
            "clock": "ASEC outcome year = interview year - 1; t = interview age - 1 - 16",
            "cohort": "1965 birth-year proxy, high-school men, potential entry 1983 at age 18",
            "population": "unconditional representative path, including zeros for nonworkers",
            "aggregation": "linear node outputs integrated within years, equal weight per year",
            "market_work": "h at paid jobs including training; zero when x >= 1 - 1e-6",
            "hours_denominator": "one model time endowment equals 5840 waking hours per year",
            "earnings_growth": "log(mean earnings [20,25)) - log(mean earnings [10,15))",
            "mean_hours": "mean market-work share [20,40)",
            "holdout": "mean market-work share [40,45); separate file",
            "path_distance_tolerance": DISTINCT_PATH_TOLERANCE,
        },
    )


def sensitivity(data: dict, scales: dict[str, float]) -> list[dict]:
    scale = np.array([scales[key] for key in FIT])
    rows = []
    for mesh_index, intervals in enumerate((48, 96)):
        for step in STEPS:
            idx = round(step * 100)
            endpoints = [f"{axis}{sign * idx:+}" for axis in ("a", "w") for sign in (-1, 1)]
            runs = [data[key]["runs"][mesh_index] for key in endpoints]
            row = {
                "intervals": intervals,
                "log_step": step,
                "parameters": PARAMETERS,
                "moments": FIT,
                "scales": scale.tolist(),
                "endpoints": endpoints,
                "families": [r["family"] for r in runs],
            }
            if any(r["failure"] for r in runs):
                rows.append(row | {"failure": "Missing selected endpoint"})
                continue
            a_lo, a_hi, w_lo, w_hi = map(fit_vector, runs)
            matrix = np.column_stack((a_hi - a_lo, w_hi - w_lo)) / (2 * step)
            scaled = matrix / scale[:, None]
            _, values, vh = np.linalg.svd(scaled)
            weak = vh[-1] if vh[-1, 1] >= 0 else -vh[-1]
            rows.append(
                row
                | {
                    "raw": matrix.tolist(),
                    "scaled": scaled.tolist(),
                    "singular_values": values.tolist(),
                    "condition_number": float(values[0] / values[1]) if values[1] else None,
                    "weak_log_parameter_direction": weak.tolist(),
                }
            )
    return rows


def family_result(run: dict, family: str) -> dict | None:
    if family == "selected":
        best = run
    else:
        accepted = (
            c
            for c in run["candidates"]
            if c["family"] == family and c["diagnostics"]["accepted_success"]
        )
        best = max(accepted, key=lambda c: c["diagnostics"]["lifetime_utility"], default=None)
    return best if best and not best["failure"] else None


def side_responses(data: dict) -> list[dict]:
    rows = []
    for i, parameter in enumerate(PARAMETERS):
        fixed = PARAMETERS[1 - i]
        axes: dict[float, list[str]] = {}
        for name, point in data.items():
            axes.setdefault(point[fixed], []).append(name)
        for fixed_value, axis in axes.items():
            axis.sort(key=lambda name: data[name][parameter])
            for left, right in pairwise(axis):
                log_step = math.log(data[right][parameter] / data[left][parameter])
                for low, high in zip(data[left]["runs"], data[right]["runs"], strict=True):
                    for family in ("selected", "short", "long"):
                        lo, hi = family_result(low, family), family_result(high, family)
                        slope = (None, None)
                        if lo and hi:
                            slope = (fit_vector(hi) - fit_vector(lo)) / log_step
                        rows.append(
                            {
                                "parameter": parameter,
                                "fixed_value": fixed_value,
                                "left": left,
                                "right": right,
                                "log_step": log_step,
                                "intervals": low["intervals"],
                                "family": family,
                                "left_family": lo["family"] if lo else None,
                                "right_family": hi["family"] if hi else None,
                                "d_growth": slope[0],
                                "d_hours": slope[1],
                            }
                        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/parameter_identification"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--targets", type=Path, help="Plan 2 empirical targets.csv for fitted SEs")
    args = parser.parse_args()
    scales, sources = row_scales(args.targets)
    points = study_points()
    if args.workers == 1:
        results = list(map(solve_point, points.items()))
    else:
        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as p:
            results = list(p.map(solve_point, points.items()))
    args.output.mkdir(parents=True, exist_ok=True)
    data = {name: point for name, point, _ in results}
    write_csv(
        args.output / "holdout_predictions.csv", [row for _, _, rows in results for row in rows]
    )
    summarize(data, args.output, scales, sources)


if __name__ == "__main__":
    main()
