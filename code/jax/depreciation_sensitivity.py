"""Refit the two ASEC moments at three fixed rates of human-capital depreciation."""

import argparse
import csv
import fcntl
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from blinder_weiss.calibration import PARAMETERS, Search, read_spec, read_targets
from blinder_weiss.diagnostics import _market_hours, _window_mean
from blinder_weiss.identification import FIT_UNITS, SPEC_ID, predict_pilot_moments
from calibrate import competitive_points, mesh_comparison, provenance
from calibration_grid import retry_failed_refinement
from parameter_identification import json_safe, write_csv, write_json

RATES = (0.0, 0.025, 0.05)
BOUNDS = {"human_capital_productivity": (0.08, 0.64), "leisure_weight": (0.6, 4.0)}
PRIOR_PAIR = (0.46, 1.20)
AGE_WINDOWS = ((48, 52), (52, 56))


def survey_pay_windows(cells: Path, age_windows) -> list[dict]:
    """Give each single-year ASEC cell equal weight within its age window."""
    with cells.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    pay = []
    for low, high in age_windows:
        window = [r for r in rows if low <= int(r["outcome_age"]) < high]
        if sorted(int(r["outcome_age"]) for r in window) != list(range(low, high)) or any(
            r["spec_id"] != SPEC_ID or r["status"] != "ok" for r in window
        ):
            raise ValueError(
                f"Missing, duplicate or unsupported age in {cells} for [{low}, {high})"
            )
        # Equal-age means of person-weighted earnings and hours. Window lengths cancel.
        earnings = math.fsum(float(r["earnings_1999"]) for r in window)
        hours = math.fsum(float(r["hours"]) for r in window)
        if not all(math.isfinite(v) and v > 0 for v in (earnings, hours)):
            raise ValueError(f"Undefined survey hourly pay for ages {low}–{high - 1}")
        pay.append(
            {
                "first_age": low,
                "last_age": high - 1,
                "annual_paid_hours": hours / len(window),
                "annual_earnings_1999": earnings / len(window),
                "hourly_pay_1999": earnings / hours,
            }
        )
    return pay


def survey_pay_change(cells: Path) -> float:
    early, later = survey_pay_windows(cells, AGE_WINDOWS)
    return 100 * (later["hourly_pay_1999"] / early["hourly_pay_1999"] - 1)


def model_pay_change(path, origin: int) -> float | None:
    paid = _market_hours(path)
    ages = origin + path.time
    pay = []
    for low, high in AGE_WINDOWS:
        # Use the solver's retirement tolerance to screen out work at numerical zero.
        if _window_mean(ages, np.where(paid > 1e-4, paid, 0.0), low, high) <= 0:
            return None
        hours = _window_mean(ages, paid, low, high)
        earnings = _window_mean(ages, paid * path.wage, low, high)
        if hours <= 0 or earnings <= 0:
            return None
        pay.append(earnings / hours)
    return 100 * (pay[1] / pay[0] - 1)


def fit_rate(rate, fitted, design, output, max_evals):
    directory = output / f"delta-{rate:g}"
    directory.mkdir(exist_ok=True)
    predictor = partial(predict_pilot_moments, human_capital_depreciation=rate)
    with (directory / "evaluations.jsonl").open("w", buffering=1) as stream:
        count = 0

        def record(entry):
            nonlocal count
            stream.write(json.dumps(json_safe(entry), allow_nan=False) + "\n")
            count += 1
            if count == 1 or count % 10 == 0:
                print(
                    f"Depreciation {rate:.1%}   evaluation {count}   {entry['stage']}", flush=True
                )

        search = Search(fitted, BOUNDS, 48, record, predictor=predictor)
        finalists, runs = search.run(max_evals, initial_pairs=((0.22, 1.0), PRIOR_PAIR))
        # Include the previous wide-grid winner if its coarse score is competitive.
        prior = search.cache[(PRIOR_PAIR, 48)]
        eligible = finalists + ([prior] if prior.objective is not None else [])
        competing, _ = competitive_points(search, eligible)
        checks, accepted = [], []
        for coarse in competing:
            fine = search.evaluate(
                coarse.pair, "refine", intervals=96, refine_from=coarse.prediction
            )
            checked = retry_failed_refinement(fine, fitted)
            if checked is not fine:
                record({"stage": "retry_refine", **checked.summary()})
            checks.append(mesh_comparison(coarse, checked))
            if checked.objective is not None:
                accepted.append((checked, coarse))
    details = {"depreciation": rate, "outer_runs": runs, "mesh_checks": checks}
    write_json(directory / "fit.json", details)
    if not accepted:
        raise ValueError("No accepted 96-interval fit")
    winner, coarse = min(accepted, key=lambda pair: pair[0].objective)
    # Freeze the pair before inspecting the late-career pay comparison.
    pred = winner.prediction
    late = model_pay_change(pred.selected.path, design["model_origin_age"])
    converged = any(r["success"] and r["returned"] == winner.pair for r in runs)
    return {
        "depreciation": rate,
        **dict(zip(PARAMETERS, winner.pair, strict=True)),
        "coarse_objective_at_pair": coarse.objective,
        "objective": winner.objective,
        "early_earnings_growth_pct": 100 * math.expm1(pred.fit["earnings_growth"]),
        "midlife_annual_hours": design["annual_endowment_hours"] * pred.fit["mean_hours"],
        "late_hourly_pay_change_pct": late,
        "bounds_hit": ", ".join(
            f"{name} {side}"
            for name, value in zip(PARAMETERS, winner.pair, strict=True)
            for side, limit in zip(("lower", "upper"), BOUNDS[name], strict=True)
            if abs(math.log(value / limit)) < 1e-5
        ),
        "outer_converged_at_pair": converged,
        "mesh_check_unresolved": any(c["material"] for c in checks)
        or winner.pair != finalists[0].pair,
        "status": "ok" if late is not None else "late pay undefined",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, help="Empirical target bundle (auto-detected if unique)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output/calibration/depreciation-sensitivity")
    )
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument(
        "--max-evals", type=int, default=80, help="COBYQA evaluations per outer start"
    )
    parser.set_defaults(intervals=48)
    args = parser.parse_args()
    if args.max_evals < 6:
        parser.error("--max-evals must be at least 6")
    if args.inputs is None:
        root = Path("output/empirical-targets/empirical") / SPEC_ID
        matches = sorted(root.glob("*/targets.csv"))
        if len(matches) != 1:
            parser.error(
                f"Found {len(matches)} target bundles in {root}. Supply --inputs DIRECTORY"
            )
        args.inputs = matches[0].parent
    spec = read_spec(args.inputs / "measurement_spec.json")
    if spec["data_kind"] != "empirical":
        parser.error("Expected empirical ASEC inputs")
    targets = read_targets(args.inputs / "targets.csv", spec, {})
    fitted = {k: targets[k] for k in FIT_UNITS}
    design = spec["design"]
    observed = survey_pay_change(args.inputs / "cells.csv")
    reference = {
        "early_earnings_growth_pct": 100 * math.expm1(fitted["earnings_growth"].value),
        "midlife_annual_hours": design["annual_endowment_hours"] * fitted["mean_hours"].value,
        "late_hourly_pay_change_pct": observed,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    directory = os.open(args.output, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        summary = args.output / "summary.csv"
        summary.unlink(missing_ok=True)
        for rate in RATES:
            (args.output / f"delta-{rate:g}" / "fit.json").unlink(missing_ok=True)
            (args.output / f"delta-{rate:g}" / "evaluations.jsonl").unlink(missing_ok=True)
        write_json(
            args.output / "settings.json",
            {
                **provenance(args),
                "rates": RATES,
                "bounds": BOUNDS,
                "max_evals_per_start": args.max_evals,
                "fitted_targets": {k: asdict(v) for k, v in fitted.items()},
                "asec": reference,
                "inputs_sha256": {
                    str(p): sha256(p.read_bytes()).hexdigest()
                    for p in (
                        args.inputs / "measurement_spec.json",
                        args.inputs / "targets.csv",
                        args.inputs / "cells.csv",
                    )
                },
            },
        )
        print(
            f"ASEC: {reference['early_earnings_growth_pct']:+.1f}% earnings, "
            f"{reference['midlife_annual_hours']:,.0f} hours, {observed:+.1f}% late hourly pay",
            flush=True,
        )
        fields = dict.fromkeys(
            (
                "source",
                "depreciation",
                *PARAMETERS,
                "coarse_objective_at_pair",
                "objective",
                *reference,
                "bounds_hit",
                "outer_converged_at_pair",
                "mesh_check_unresolved",
                "status",
            )
        )
        survey_row = fields | {"source": "ASEC", **reference, "status": "observed"}
        rows = {}
        failed = False
        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs = {
                pool.submit(fit_rate, rate, fitted, design, args.output, args.max_evals): rate
                for rate in RATES
            }
            for future in as_completed(jobs):
                rate = jobs[future]
                try:
                    row = future.result()
                    late = row["late_hourly_pay_change_pct"]
                    pay_text = "undefined" if late is None else f"{late:+.1f}%"
                    print(
                        f"Depreciation {rate:.1%}   objective {row['objective']:.2f}   "
                        f"late hourly pay {pay_text}",
                        flush=True,
                    )
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    row = {"depreciation": rate, "status": f"fit failed: {exc}"}
                    failed = True
                    print(f"Depreciation {rate:.1%}   {row['status']}", flush=True)
                rows[rate] = fields | {"source": "model"} | row
                pending = summary.with_suffix(".tmp")
                write_csv(pending, [survey_row] + [rows[r] for r in sorted(rows)])
                pending.replace(summary)
        print(f"Comparison saved to {summary}")
        if failed:
            parser.exit(1, "One or more refits failed. See summary.csv and the evaluation logs.\n")
    finally:
        os.close(directory)


if __name__ == "__main__":
    main()
