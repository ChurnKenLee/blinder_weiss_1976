"""Profile the two fitted ASEC moments outside the local identification rectangle."""

from __future__ import annotations

import argparse
import fcntl
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from blinder_weiss.calibration import (
    PARAMETERS,
    Evaluation,
    evaluate_pair,
    read_spec,
    read_targets,
    score,
)
from blinder_weiss.diagnostics import _market_hours, _window_mean
from blinder_weiss.identification import FIT_UNITS, _measure
from blinder_weiss.multistart import MultistartResult, solve_lifecycle_multistart
from calibrate import mesh_comparison, provenance
from parameter_identification import MESH_TOLERANCES, write_csv, write_json

PRODUCTIVITY = (0.20, 0.22, 0.25, 0.28, 0.32, 0.36)
LEISURE = (0.8, 1.0, 1.4, 2.0, 2.8, 4.0)


def retry_failed_refinement(ev, targets):
    """Restart stalled fine candidates, keeping the full path acceptance checks."""
    prediction = ev.prediction
    if prediction is None or prediction.selected is not None:
        return ev
    candidates = tuple(row.candidate for row in prediction.candidates)
    starts = {
        f"retry/{c.start}": c.path.decision
        for c in candidates
        if np.isfinite(c.path.decision).all()
    }
    if not starts:
        return ev
    path = candidates[0].path
    try:
        retry = solve_lifecycle_multistart(
            path.params, replace(path.config, objective_tolerance=1e-9), starts=starts
        )
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        failure = f"{ev.failure}. Fine-mesh restart failed: {exc}"
        return Evaluation(ev.pair, ev.intervals, None, failure, prediction)
    combined = _measure(MultistartResult(candidates + retry.candidates), include_holdout=False)
    objective, failure = score(combined, targets)
    return Evaluation(ev.pair, ev.intervals, objective, failure, combined)


def evaluate(pair, *, targets, refine=False, retry=False):
    coarse = evaluate_pair(pair, 48, targets)
    ev = coarse
    check = {}
    if refine:
        ev = evaluate_pair(pair, 96, targets, refine_from=coarse.prediction)
        if retry:
            ev = retry_failed_refinement(ev, targets)
        if coarse.objective is not None:
            check = mesh_comparison(coarse, ev)
    result = ev.summary()
    row = {
        **dict(zip(PARAMETERS, pair, strict=True)),
        "intervals": ev.intervals,
        "objective": ev.objective,
        **{k: result["fit"].get(k) for k in FIT_UNITS},
        "utility": result["utility"],
        "selected_start": result["selected_start"],
        "last_paid_age": None,
        "log_hours_growth": None,
        "log_earnings_per_paid_hour_growth": None,
        "distinct_utility_gap": result["distinct_utility_gap"],
        "control_rms_change": check.get("control_rms_change"),
        "material_mesh_change": check.get("material"),
        "failure": ev.failure,
    }
    if ev.prediction and ev.prediction.selected:
        path = ev.prediction.selected.path
        # Report the last working node, using the model's retirement tolerance.
        paid_nodes = path.time[(path.hours > 1e-4) & (path.investment_share < 1 - 1e-6)]
        if len(paid_nodes):
            row["last_paid_age"] = 16.0 + float(paid_nodes[-1])
        if ev.objective is not None:
            hours = _market_hours(path)
            early = _window_mean(path.time, hours, 10, 15)
            late = _window_mean(path.time, hours, 20, 25)
            if early > 0 and late > 0:
                growth = math.log(late) - math.log(early)
                row["log_hours_growth"] = growth
                row["log_earnings_per_paid_hour_growth"] = (
                    ev.prediction.fit["earnings_growth"] - growth
                )
    print(f"{pair}  N={ev.intervals}  J={ev.objective}  {ev.failure or ''}", flush=True)
    return row, result


def run(args):
    spec = read_spec(args.inputs / "measurement_spec.json")
    if spec["data_kind"] != "empirical":
        raise ValueError("Expected empirical ASEC inputs")
    targets = read_targets(args.inputs / "targets.csv", spec, {})
    fitted = {k: targets[k] for k in FIT_UNITS}
    pairs = list(product(dict.fromkeys(args.productivity), dict.fromkeys(args.leisure_weight)))
    distance_band = 2 * math.hypot(*(fitted[k].standardize(MESH_TOLERANCES[k]) for k in FIT_UNITS))
    settings = {
        **provenance(args),
        "spec_id": spec["spec_id"],
        "inputs_sha256": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in (args.inputs / "targets.csv", args.inputs / "measurement_spec.json")
        },
        "productivity": args.productivity,
        "leisure_weight": args.leisure_weight,
        "fitted_targets": {k: asdict(v) for k, v in fitted.items()},
        "refinement_intervals": 96,
        "refinement_distance_band": distance_band,
        "retry_stalled_refinements": args.retry_fine,
    }
    for name in ("grid.csv", "coarse_candidates.json", "fine_candidates.json"):
        (args.output / name).unlink(missing_ok=True)
    write_json(args.output / "grid_settings.json", settings)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        coarse = list(pool.map(partial(evaluate, targets=fitted), pairs))
        ranked = sorted(
            (
                (r["objective"], p)
                for (r, _), p in zip(coarse, pairs, strict=True)
                if r["objective"] is not None
            ),
        )
        # Recheck the top three and any other pair close enough for a rank reversal
        # under the original calibration's mesh-error screen.
        promising = [
            p
            for i, (obj, p) in enumerate(ranked)
            if i < 3 or math.sqrt(obj) <= math.sqrt(ranked[0][0]) + distance_band
        ]
        write_csv(args.output / "grid.csv", [row for row, _ in coarse])
        write_json(args.output / "coarse_candidates.json", [res for _, res in coarse])
        if not promising:
            raise ValueError("All coarse-grid points failed. See coarse_candidates.json")
        refine = partial(evaluate, targets=fitted, refine=True, retry=args.retry_fine)
        fine = list(pool.map(refine, promising))
    write_csv(args.output / "grid.csv", [row for row, _ in coarse + fine])
    write_json(args.output / "fine_candidates.json", [res for _, res in fine])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="ASEC target bundle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--productivity", type=float, nargs="+", default=PRODUCTIVITY)
    parser.add_argument("--leisure-weight", type=float, nargs="+", default=LEISURE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--retry-fine",
        action="store_true",
        help="Restart rejected fine-mesh paths with SLSQP ftol=1e-9.",
    )
    parser.set_defaults(intervals=48)
    args = parser.parse_args()
    if args.workers < 1 or not all(
        math.isfinite(v) and v > 0 for v in (*args.productivity, *args.leisure_weight)
    ):
        parser.error("Expected a positive worker count and positive finite parameter values")
    args.output.mkdir(parents=True, exist_ok=True)
    directory = os.open(args.output, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        run(args)
    finally:
        os.close(directory)


if __name__ == "__main__":
    main()
