"""Profile the two ASEC fit moments across five job-training pay frontiers."""

import argparse
import fcntl
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from blinder_weiss.calibration import PARAMETERS, evaluate_pair, read_spec, read_targets
from blinder_weiss.diagnostics import late_mean_hours
from blinder_weiss.identification import FIT_UNITS, SPEC_ID, predict_pilot_moments
from calibrate import mesh_comparison
from calibration_grid import retry_failed_refinement
from parameter_identification import json_safe, write_csv, write_json
from scipy.spatial import Delaunay
from scipy.stats import qmc

ADJUSTMENTS = (-0.35, -0.25, 0.0, 0.25, 0.55)
BOUNDS = np.array([[0.06, 0.8], [0.45, 5.0]])
BASE_PAIR = (0.2913852367217682, 1.9678919763954554)


def screen_pairs():
    # Scatter points across the expanded log rectangle. Add starts through the
    # low-productivity region where the previous search crossed the growth target.
    unit = qmc.Sobol(2, scramble=True, seed=1976).random_base2(3)
    broad = np.exp(qmc.scale(unit, *np.log(BOUNDS).T))
    return [
        *map(tuple, broad),
        BASE_PAIR,
        *((a, w) for a in (0.145, 0.165, 0.185) for w in (1.1, 1.45)),
        (0.22, 1.75),
        (0.34, 2.2),
    ]


def evaluate(point, *, fitted, report_holdout=False):
    adjustment, a, w, intervals = point
    predict = partial(
        predict_pilot_moments, training_pay_adjustment=adjustment, human_capital_depreciation=0.0
    )
    coarse = evaluate_pair((a, w), 48, fitted, predictor=predict)
    ev = coarse
    check = None
    if intervals == 96 and coarse.objective is not None:
        ev = retry_failed_refinement(
            evaluate_pair((a, w), 96, fitted, refine_from=coarse.prediction), fitted
        )
        check = mesh_comparison(coarse, ev)
    result = ev.summary()
    if intervals == 96 and coarse.objective is None:
        result["failure"] = f"Coarse solve failed before refinement: {coarse.failure}"
        result["candidates"] = []
        check = {"search": coarse.summary(), "material": True}
    result["residual_se"] = (
        [fitted[k].standardize(result["fit"][k] - fitted[k].value) for k in FIT_UNITS]
        if result["objective"] is not None
        else None
    )
    if report_holdout and ev.objective is not None:
        result["late_mean_hours"] = late_mean_hours(ev.prediction.selected.path)
    return {"adjustment": adjustment, **result, "intervals": intervals, "mesh_check": check}


def refine_moments(seed, fitted, pool, *, intervals=96):
    """Use checked finite differences to correct both moments at a fixed pay curve."""
    shift = seed["adjustment"]
    solve = partial(evaluate, fitted=fitted)
    lo, hi = np.log(BOUNDS).T
    history = []

    def sample(log_pairs):
        points = [(shift, *np.exp(np.clip(pair, lo, hi)), intervals) for pair in log_pairs]
        results = list(pool.map(solve, points))
        history.extend(results)
        return results

    center = np.log([seed[k] for k in PARAMETERS])
    (best,) = sample([center])
    for _ in range(4):
        if best["objective"] is None or max(map(abs, best["residual_se"])) < 0.01:
            break
        # An inward difference also works at a search bound.
        h = np.where(center + 0.0015 > hi, -0.0015, 0.0015)
        probes = sample(center + np.diag(h))
        if any(r["objective"] is None for r in probes):
            break
        errors = np.array(best["residual_se"])
        jac = ((np.array([r["residual_se"] for r in probes]) - errors) / h[:, None]).T
        try:
            correction = np.linalg.solve(jac, -errors)
        except np.linalg.LinAlgError:
            break
        correction /= max(1.0, np.max(np.abs(correction)) / 0.12)
        for fraction in (1.0, 0.5, 0.25):
            trial_center = np.clip(center + fraction * correction, lo, hi)
            (trial,) = sample([trial_center])
            if trial["objective"] is not None and trial["objective"] < best["objective"]:
                best, center = trial, trial_center
                break
        else:
            break
    valid = [r for r in history if r["objective"] is not None]
    return min(valid, key=lambda r: r["objective"], default=None), history


def run_continuation(rows, fitted, pool):
    """Follow a matching pair toward lower training pay, starting from the upper curve."""
    profiles = []
    matched = []
    # Short steps from the matching positive curves toward the original frontier
    # help track a narrow set of pairs on which both residuals are small.
    for shift in (0.55, 0.25, 0.20, 0.15, 0.10, 0.05, 0.0, -0.25, -0.35):
        candidates = [
            r
            for r in rows
            if r["adjustment"] == shift and r["intervals"] == 48 and r["objective"] is not None
        ]
        if not candidates and not matched:
            continue
        seed = min(candidates, key=lambda r: r["objective"], default=None)
        # When the independent search is far away, extrapolate the previously
        # matched pairs in log parameters. Re-solve and check every trial.
        if seed is None or (seed["objective"] > 9 and matched):
            old_shift, start = matched[-1]
            if len(matched) >= 2:
                prev_shift, prev = matched[-2]
                start = start + (shift - old_shift) * (start - prev) / (old_shift - prev_shift)
            start = np.exp(np.clip(start, *np.log(BOUNDS).T))
            seed = {"adjustment": shift, **dict(zip(PARAMETERS, start, strict=True))}
        best, history = refine_moments(seed, fitted, pool, intervals=48)
        profiles.append({"adjustment": shift, "seed": seed, "winner": best, "evaluations": history})
        if best is not None:
            print(f"Continuation {shift:+.2f}, coarse residuals {best['residual_se']}", flush=True)
            if max(map(abs, best["residual_se"])) < 1:
                matched.append((shift, np.log([best[k] for k in PARAMETERS])))
    return profiles


def proposals(rows, step):
    """Interpolate inside sampled triangles and poll around the best actual fit."""
    valid = sorted(
        (r for r in rows if r["objective"] is not None),
        key=lambda r: (r[PARAMETERS[0]], r[PARAMETERS[1]]),
    )
    if not valid:
        return []
    best = min(valid, key=lambda r: r["objective"])
    log_pairs = np.log([[r[k] for k in PARAMETERS] for r in valid])
    residuals = np.array([r["residual_se"] for r in valid])
    center = np.log([best[k] for k in PARAMETERS])
    candidates = [center + step * v for v in np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])]
    if len(valid) >= 3 and np.linalg.matrix_rank(log_pairs - log_pairs[0]) == 2:
        roots = []
        for idx in Delaunay(log_pairs).simplices:
            # A triangle in parameter space may straddle a regime change. Its
            # interpolated zero only proposes a point for a fresh lifecycle solve.
            errors = residuals[idx]
            try:
                u, v = np.linalg.solve((errors[1:] - errors[0]).T, -errors[0])
            except np.linalg.LinAlgError:
                continue
            weights = np.array([1 - u - v, u, v])
            if min(weights) >= 0:
                roots.append((max(np.linalg.norm(errors, axis=1)), weights @ log_pairs[idx]))
        candidates.extend(x for _, x in sorted(roots, key=lambda r: r[0])[:2])
    lo, hi = np.log(BOUNDS).T
    return [tuple(np.exp(np.clip(x, lo, hi))) for x in candidates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("output/calibration/training-pay-search")
    )
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.inputs is None:
        files = list((Path("output/empirical-targets/empirical") / SPEC_ID).glob("*/targets.csv"))
        if len(files) != 1:
            parser.error("Supply --inputs to select an ASEC bundle")
        args.inputs = files[0].parent
    spec_path, target_path = (args.inputs / p for p in ("measurement_spec.json", "targets.csv"))
    spec = read_spec(spec_path)
    if spec["data_kind"] != "empirical":
        parser.error("Expected an empirical ASEC target bundle")
    targets = read_targets(target_path, spec, {})
    fitted = {k: targets[k] for k in FIT_UNITS}
    args.output.mkdir(parents=True, exist_ok=True)
    directory = os.open(args.output, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        run_search(args, fitted, spec["design"]["annual_endowment_hours"], (spec_path, target_path))
    finally:
        os.close(directory)


def run_search(args, fitted, annual, inputs):
    steps = (0.08, 0.035, 0.015, 0.006)
    for name in ("summary.csv", "continuation.json", "fine_search.json", "validation.json"):
        (args.output / name).unlink(missing_ok=True)
    write_json(
        args.output / "settings.json",
        {
            "depreciation": 0.0,
            "adjustments": ADJUSTMENTS,
            "bounds": BOUNDS.tolist(),
            "parameters": PARAMETERS,
            "screen_pairs": screen_pairs(),
            "local_log_steps": steps,
            "fitted_targets": {k: asdict(v) for k, v in fitted.items()},
            "inputs_sha256": {str(p): sha256(p.read_bytes()).hexdigest() for p in inputs},
        },
    )
    rows = {}
    solve = partial(evaluate, fitted=fitted)
    with (
        (args.output / "evaluations.jsonl").open("w", buffering=1) as log,
        ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool,
    ):

        def batch(stage, requests):
            unique = {}
            for shift, pair, mesh in requests:
                key = (shift, *map(float, np.round(pair, 12)), mesh)
                if key not in rows:
                    unique[key] = None
            futures = {pool.submit(solve, key): key for key in unique}
            for future in as_completed(futures):
                key = futures[future]
                row = future.result()
                row["stage"] = stage
                rows[key] = row
                log.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
            best = {}
            for shift in ADJUSTMENTS:
                eligible = [
                    r["objective"]
                    for r in rows.values()
                    if r["adjustment"] == shift
                    and r["intervals"] == 48
                    and r["objective"] is not None
                ]
                best[shift] = round(min(eligible), 4) if eligible else None
            print(f"{stage}, {len(unique)} new evaluations, best coarse scores {best}", flush=True)

        def profile(shift, mesh):
            return [r for r in rows.values() if r["adjustment"] == shift and r["intervals"] == mesh]

        batch("screen", ((s, p, 48) for s in ADJUSTMENTS for p in screen_pairs()))
        for i, step in enumerate(steps, 1):
            batch(
                f"local_{i}",
                ((s, p, 48) for s in ADJUSTMENTS for p in proposals(profile(s, 48), step)),
            )
        finalists = []
        for shift in ADJUSTMENTS:
            valid = sorted(
                (r for r in profile(shift, 48) if r["objective"] is not None),
                key=lambda r: r["objective"],
            )
            finalists.extend((shift, tuple(r[k] for k in PARAMETERS), 96) for r in valid[:2])
        batch("verify", finalists)

        all_rows = list(rows.values())
        continuation = run_continuation(all_rows, fitted, pool)
        write_json(args.output / "continuation.json", continuation)
        seed = min(
            (r for r in all_rows if r["stage"] == "screen" and r["objective"] is not None),
            key=lambda r: r["objective"],
        )
        best, trials = refine_moments(seed, fitted, pool)
        write_json(
            args.output / "fine_search.json", {"seed": seed, "winner": best, "evaluations": trials}
        )
        finish_profiles(args.output, annual, fitted, all_rows, continuation, trials, pool)


def finish_profiles(output, annual, fitted, rows, continuation, fine_trials, pool):
    checked = [r for r in rows if r["intervals"] == 96] + fine_trials
    followups = [
        item["winner"]
        for item in continuation
        if item["adjustment"] in ADJUSTMENTS and item["winner"] is not None
    ]
    extra = list(
        pool.map(
            partial(evaluate, fitted=fitted),
            [(r["adjustment"], *(r[k] for k in PARAMETERS), 96) for r in followups],
        )
    )
    checked.extend(extra)
    winners = []
    for shift in ADJUSTMENTS:
        eligible = [r for r in checked if r["adjustment"] == shift and r["objective"] is not None]
        if not eligible:
            raise RuntimeError(f"No accepted 96-interval fit at adjustment {shift}")
        winners.append(min(eligible, key=lambda r: r["objective"]))

    # Freeze the best pair on each curve before inspecting the held-out ages.
    confirmed = list(
        pool.map(
            partial(evaluate, fitted=fitted, report_holdout=True),
            [(r["adjustment"], *(r[k] for k in PARAMETERS), 96) for r in winners],
        )
    )
    write_json(
        output / "validation.json", {"continuation_refinements": extra, "confirmed": confirmed}
    )
    summary = []
    for winner, r in zip(winners, confirmed, strict=True):
        if r["objective"] is None or not np.allclose(
            r["residual_se"], winner["residual_se"], atol=0.01, rtol=0
        ):
            raise RuntimeError(
                f"Fresh solve did not reproduce the fit at adjustment {r['adjustment']}"
            )
        summary.append(
            {
                "adjustment": r["adjustment"],
                **{k: r[k] for k in PARAMETERS},
                "intervals": 96,
                "early_earnings_growth_pct": 100 * math.expm1(r["fit"]["earnings_growth"]),
                "midlife_annual_hours": annual * r["fit"]["mean_hours"],
                "earnings_growth_residual_se": r["residual_se"][0],
                "mean_hours_residual_se": r["residual_se"][1],
                "objective": r["objective"],
                "material_mesh_change": r["mesh_check"]["material"],
                "held_out_annual_hours": annual * r["late_mean_hours"],
            }
        )
    summary_path = output / "summary.csv"
    pending = summary_path.with_suffix(".tmp")
    write_csv(pending, summary)
    pending.replace(summary_path)
    for row in summary:
        print(
            f"{row['adjustment']:+.2f}  {row['early_earnings_growth_pct']:.2f}%  "
            f"{row['midlife_annual_hours']:.1f} hours  J={row['objective']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
