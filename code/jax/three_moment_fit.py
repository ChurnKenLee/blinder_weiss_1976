"""Fit earnings growth, midlife paid hours, and their midlife age contrast at zero depreciation."""

import argparse
import csv
import fcntl
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import partial
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from blinder_weiss.calibration import Target, evaluate_pair, read_spec, read_targets
from blinder_weiss.diagnostics import _market_hours, _window_mean, late_mean_hours
from blinder_weiss.identification import FIT_UNITS, SPEC_ID, predict_pilot_moments
from calibrate import mesh_comparison
from calibration_grid import retry_failed_refinement
from parameter_identification import json_safe, write_csv, write_json
from scipy.optimize import least_squares
from scipy.stats import qmc
from training_pay_search import BOUNDS

CONTRAST = "midlife_hours_change"
MOMENTS = (*FIT_UNITS, CONTRAST)
PARAMETERS = ("human_capital_productivity", "leisure_weight", "training_pay_adjustment")
BASE_CURVATURE = (math.sqrt(1.25) - 0.5) ** 2
# The endpoint slopes must be negative and the job frontier strictly concave.
LOW = np.r_[np.log(BOUNDS[:, 0]), 1e-8 - BASE_CURVATURE]
HIGH = np.r_[np.log(BOUNDS[:, 1]), 1 - 1e-8 - BASE_CURVATURE]


def encode(params):
    return np.r_[np.log(params[:2]), params[2]]


def decode(x):
    return (float(np.exp(x[0])), float(np.exp(x[1])), float(x[2]))


def midlife_change(path):
    hours = _market_hours(path)
    # Model ages start at 16. Each mean integrates ten full years of paid work.
    return _window_mean(path.time, hours, 30, 40) - _window_mean(path.time, hours, 20, 30)


def measure(ev, targets):
    row = ev.summary()
    if ev.objective is not None:
        fit = {**ev.prediction.fit, CONTRAST: midlife_change(ev.prediction.selected.path)}
        errors = [targets[k].standardize(fit[k] - targets[k].value) for k in MOMENTS]
        row.update(fit=fit, errors=errors, objective=sum(e**2 for e in errors))
    return row


def evaluate(params, *, intervals, targets, holdout=False, leisure_power=-1.0):
    a, w, shift = params
    predict = partial(
        predict_pilot_moments,
        human_capital_depreciation=0,
        training_pay_adjustment=shift,
        leisure_power=leisure_power,
    )
    coarse = evaluate_pair((a, w), 48, targets, predictor=predict)
    row = measure(coarse, targets)
    if intervals == 96:
        if coarse.objective is None:
            return {
                "params": params,
                "intervals": 96,
                "objective": None,
                "failure": "Coarse solve unavailable for refinement",
                "coarse": row,
            }
        fine = retry_failed_refinement(
            evaluate_pair((a, w), 96, targets, refine_from=coarse.prediction), targets
        )
        checked = measure(fine, targets)
        checked["coarse"] = row
        if fine.objective is not None:
            checked["rms_control_change"] = mesh_comparison(coarse, fine)["control_rms_change"]
            if holdout:
                checked["late_mean_hours"] = late_mean_hours(fine.prediction.selected.path)
        row = checked
    return {**row, "params": params}


def screen_points():
    unit = qmc.Sobol(3, scramble=True, seed=1976).random_base2(5)
    points = [decode(x) for x in qmc.scale(unit, LOW, HIGH)]
    # Warm starts from earlier two-moment work plus the near-linear and most concave frontiers.
    points += [
        (0.1429164003426687, 1.9064557872180237, 0.55),
        (0.14751724315239387, 1.7792288974358075, 0.25),
        (0.2913852367217682, 1.9678919763954554, 0.0),
        (0.14, 1.93, HIGH[2]),
        (0.148, 1.72, 0.15),
        (0.29, 2.10, LOW[2]),
    ]
    return points


def search_starts(screen):
    valid = sorted((r for r in screen if r["objective"] is not None), key=lambda r: r["objective"])
    starts = []
    for row in valid:
        x = encode(row["params"])
        if all(np.linalg.norm(x - encode(s["params"])) > 0.15 for s in starts):
            starts.append(row)
            if len(starts) == 5:
                break
    if not starts:
        raise RuntimeError("No accepted lifecycle in the initial screen")
    # Check the opposite side of the earnings target as well. The best seeds
    # can all lie close to the two previously matched training-pay curves.
    extras = 0
    for row in valid:
        if row["errors"][0] >= -1:
            continue
        x = encode(row["params"])
        if all(np.linalg.norm(x - encode(s["params"])) > 0.45 for s in starts):
            starts.append(row)
            extras += 1
            if extras == 2:
                break
    return starts


def local_fit(
    seed,
    intervals,
    targets,
    output,
    label,
    batch_map=map,
    *,
    predictor=None,
    bounds=(LOW, HIGH),
    max_nfev=30,
    match_tolerance=None,
):
    """Bounded least squares using actual accepted lifecycle paths for all three residuals."""
    low, high = bounds
    solve = partial(
        evaluate if predictor is None else predictor, intervals=intervals, targets=targets
    )
    cache = {}
    with (output / f"{label}.jsonl").open("w", buffering=1) as stream:

        def sample(xs):
            keys = [decode(np.clip(x, low, high)) for x in xs]
            missing = list(dict.fromkeys(k for k in keys if k not in cache))
            for key, row in zip(missing, batch_map(solve, missing), strict=True):
                cache[key] = row
                stream.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
            return [cache[k] for k in keys]

        def residual(x):
            (row,) = sample([x])
            return np.array(row["errors"]) if row["objective"] is not None else np.full(3, 1e5)

        def jacobian(x):
            base = residual(x)
            step = np.array([0.0003, 0.0003, 0.0005])
            step = np.where(x + step <= high, step, -step)
            probes = sample(x + np.diag(step))
            columns = []
            for j, row in enumerate(probes):
                if row["objective"] is not None:
                    columns.append((np.array(row["errors"]) - base) / step[j])
                else:
                    other = x.copy()
                    other[j] = np.clip(x[j] - step[j], low[j], high[j])
                    if other[j] == x[j]:
                        columns.append(np.zeros(3))
                    else:
                        columns.append((residual(other) - base) / (other[j] - x[j]))
            return np.column_stack(columns)

        def stop_on_match(x):
            if np.max(np.abs(residual(x))) <= match_tolerance:
                raise StopIteration

        opt = least_squares(
            residual,
            encode(seed),
            jac=jacobian,
            bounds=(low, high),
            x_scale="jac",
            max_nfev=max_nfev,
            callback=stop_on_match if match_tolerance is not None else None,
            ftol=1e-6,
            xtol=2e-6,
            gtol=1e-4,
        )
    valid = [r for r in cache.values() if r["objective"] is not None]
    winner = min(valid, key=lambda r: r["objective"], default=None)
    return {
        "start": seed,
        "params": winner["params"] if winner else None,
        "objective": winner["objective"] if winner else None,
        "returned_params": decode(opt.x),
        "returned_objective": float(2 * opt.cost),
        "converged": bool(opt.success or (match_tolerance is not None and opt.status == -2)),
        "message": opt.message,
        "evaluations": len(cache),
    }


def read_inputs(extract, output):
    with extract.open("rb") as stream:
        fingerprint = file_digest(stream, "md5").hexdigest()
    bundle = Path("output/empirical-targets/empirical") / SPEC_ID / fingerprint
    spec_path = bundle / "measurement_spec.json"
    spec = read_spec(spec_path)
    if spec["data_kind"] != "empirical" or spec["design"]["model_origin_age"] != 16:
        raise ValueError("Expected the frozen empirical ASEC specification")
    targets_path = bundle / "targets.csv"
    targets = read_targets(targets_path, spec, {})
    contrast_path = output / "midlife_hours_change.csv"
    subprocess.run(
        [
            "Rscript",
            Path(__file__).resolve().parents[1] / "r/midlife_hours_change.R",
            extract,
            bundle,
            contrast_path,
        ],
        check=True,
    )
    with contrast_path.open() as stream:
        (contrast,) = csv.DictReader(stream)
    value, se = (float(contrast[k]) for k in ("value", "se"))
    if (
        contrast["spec_id"] != SPEC_ID
        or contrast["moment_id"] != CONTRAST
        or contrast["unit"] != "time_share"
        or not math.isfinite(value)
        or not math.isfinite(se)
        or se <= 0
    ):
        raise ValueError("Invalid midlife hours contrast")
    targets[CONTRAST] = Target(value, se, se, "target SE", int(contrast["n"]))
    hashes = {}
    for path in (spec_path, targets_path, bundle / "cells.csv", contrast_path):
        with path.open("rb") as stream:
            hashes[str(path)] = file_digest(stream, "sha256").hexdigest()
    return targets, spec["design"]["annual_endowment_hours"], fingerprint, hashes


def run(args):
    output = args.output
    for pattern in (
        "result.json",
        "moments.csv",
        "screen.json",
        "coarse_runs.json",
        "fine_checks.json",
        "coarse_[0-9]*.jsonl",
        "fine_[0-9]*.jsonl",
    ):
        for old in output.glob(pattern):
            old.unlink()
    targets, annual, fingerprint, hashes = read_inputs(args.extract, output)
    fitted = {k: targets[k] for k in MOMENTS}
    write_json(
        output / "settings.json",
        {
            "extract_md5": fingerprint,
            "input_sha256": hashes,
            "fitted": {k: asdict(t) for k, t in fitted.items()},
            "parameters": PARAMETERS,
            "bounds": (decode(LOW), decode(HIGH)),
            "depreciation": 0.0,
            "criterion": "sum of squared residuals divided by their respective survey variances",
            "initial_points": screen_points(),
        },
    )
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(partial(evaluate, intervals=48, targets=fitted), screen_points()))
        write_json(output / "screen.json", rows)
        starts = search_starts(rows)
        print(
            "Coarse search starts",
            [(r["params"], round(r["objective"], 3)) for r in starts],
            flush=True,
        )
        jobs = [
            pool.submit(local_fit, r["params"], 48, fitted, output, f"coarse_{i}")
            for i, r in enumerate(starts)
        ]
        coarse = []
        for job in as_completed(jobs):
            outcome = job.result()
            coarse.append(outcome)
            print("Coarse local fit", outcome, flush=True)
        write_json(output / "coarse_runs.json", coarse)
        candidates = [r["params"] for r in coarse if r["objective"] is not None]
        candidates.extend(r["params"] for r in starts)
        fine = list(
            pool.map(
                partial(evaluate, intervals=96, targets=fitted),
                list(dict.fromkeys(tuple(p) for p in candidates)),
            )
        )
        write_json(output / "fine_checks.json", fine)
        eligible = sorted(
            (r for r in fine if r["objective"] is not None), key=lambda r: r["objective"]
        )
        if not eligible:
            raise RuntimeError("No feasible 96-interval finalist")
        print(
            "Best initial fine score", eligible[0]["objective"], eligible[0]["params"], flush=True
        )
        # Refit on the fine mesh. Include materially distinct competitors within one distance unit.
        fine_seeds = []
        for r in eligible:
            if math.sqrt(r["objective"]) > math.sqrt(eligible[0]["objective"]) + 1:
                break
            if all(np.linalg.norm(encode(r["params"]) - encode(s)) > 0.025 for s in fine_seeds):
                fine_seeds.append(r["params"])
        refined = [
            local_fit(s, 96, fitted, output, f"fine_{i}", batch_map=pool.map)
            for i, s in enumerate(fine_seeds)
        ]
        best = min(
            [r for r in [*eligible, *refined] if r["objective"] is not None],
            key=lambda r: r["objective"],
        )
    # Only this fresh solve measures the held-out ages. The holdout never selects a candidate.
    final = evaluate(best["params"], intervals=96, targets=fitted, holdout=True)
    if final["objective"] is None or not math.isclose(
        final["objective"], best["objective"], abs_tol=1e-5, rel_tol=1e-4
    ):
        raise RuntimeError("Fine finalist failed independent reproduction")
    publish(output, targets, annual, final, refined, coarse)


def publish(output, targets, annual, final, refined, coarse):
    params = dict(zip(PARAMETERS, final["params"], strict=True))
    mesh_shifts = {
        k: (final["fit"][k] - final["coarse"]["fit"][k]) / targets[k].se for k in MOMENTS
    }
    report = {
        "parameters": params,
        "pay_share_at_half_training": 0.5
        + 0.25 * (BASE_CURVATURE + params["training_pay_adjustment"]),
        "mesh_change_in_survey_se": mesh_shifts,
        "winner": final,
        "fine_runs": refined,
        "coarse_runs": coarse,
    }
    rows = []
    for k in (*MOMENTS, "late_mean_hours"):
        target = targets[k]
        pred = final["late_mean_hours"] if k == "late_mean_hours" else final["fit"][k]
        factor = 1 if k == "earnings_growth" else annual
        rows.append(
            {
                "moment": k,
                "role": "holdout" if k == "late_mean_hours" else "fit",
                "unit": "log points" if k == "earnings_growth" else "annual hours",
                "observed": target.value * factor,
                "model": pred * factor,
                "survey_se": target.se * factor,
                "residual_se": (pred - target.value) / target.se,
            }
        )
    write_csv(output / "moments.tmp", rows)
    write_json(output / "result.tmp", report)
    (output / "moments.tmp").replace(output / "moments.csv")
    (output / "result.tmp").replace(output / "result.json")
    print("Verified parameters", final["params"], "objective", final["objective"], flush=True)
    for r in rows:
        print(r["moment"], r["model"], "residual (SE)", r["residual_se"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, default=Path("data/cps_asec_1992_2026.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("output/calibration/three-moment-fit"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = os.open(args.output, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()
