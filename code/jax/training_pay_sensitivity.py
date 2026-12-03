"""Compare pay at training jobs around the zero-depreciation ASEC fit."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

from blinder_weiss.calibration import PARAMETERS, evaluate_pair, read_spec, read_targets
from blinder_weiss.diagnostics import _market_hours, _window_mean, pilot_moments
from blinder_weiss.identification import FIT_UNITS, SPEC_ID, predict_pilot_moments
from blinder_weiss.model import earnings_tradeoff
from calibrate import mesh_comparison
from calibration_grid import retry_failed_refinement
from decompose_hourly_pay import window_pay
from depreciation_sensitivity import survey_pay_windows
from parameter_identification import write_csv, write_json

ADJUSTMENTS = (-0.25, 0.0, 0.25)


def window_measures(path, windows, design):
    paid = _market_hours(path)
    endowment = design["annual_endowment_hours"]
    origin = design["model_origin_age"]
    rows = []
    for start, end in windows:
        pay = window_pay(path, start, end)
        rows.append(
            {
                "first_age": origin + start,
                "last_age": origin + end - 1,
                "annual_paid_hours": endowment * _window_mean(path.time, paid, start, end),
                "paid_job_training_equivalent_hours": endowment
                * _window_mean(path.time, paid * path.investment_share, start, end),
                "hourly_pay": pay["Earnings per paid hour"],
                "hours_weighted_human_capital": pay["Hours-weighted human capital"],
                "fraction_of_potential_pay": pay["Fraction of potential earnings paid"],
            }
        )
    return rows


def run_scenario(adjustment, *, pair, fitted, windows, design):
    predict = partial(
        predict_pilot_moments, human_capital_depreciation=0.0, training_pay_adjustment=adjustment
    )
    coarse = evaluate_pair(pair, 48, fitted, predictor=predict)
    if coarse.failure:
        raise RuntimeError(f"Adjustment {adjustment}, 48 intervals: {coarse.failure}")
    fine = retry_failed_refinement(
        evaluate_pair(pair, 96, fitted, refine_from=coarse.prediction), fitted
    )
    if fine.failure:
        raise RuntimeError(f"Adjustment {adjustment}, 96 intervals: {fine.failure}")
    check = mesh_comparison(coarse, fine)
    summaries, details, frozen = [], [], {}
    for ev in (coarse, fine):
        path = ev.prediction.selected.path
        fit = ev.prediction.fit
        key = {"adjustment": adjustment, "intervals": ev.intervals}
        early, later = window_measures(path, windows, design)
        changes = {
            k: math.log(later[k] / early[k])
            for k in (
                "annual_paid_hours",
                "hourly_pay",
                "hours_weighted_human_capital",
                "fraction_of_potential_pay",
            )
        }
        growth = fit["earnings_growth"]
        total = (
            changes["annual_paid_hours"]
            + changes["hours_weighted_human_capital"]
            + changes["fraction_of_potential_pay"]
        )
        if not math.isclose(total, growth, abs_tol=1e-12):
            raise ValueError(
                "Hours, skill and payout changes do not reproduce fitted earnings growth"
            )
        summaries.append(
            {
                **key,
                "pay_share_at_half_training": float(earnings_tradeoff(0.5, adjustment)),
                "earnings_growth_pct": 100 * math.expm1(growth),
                "midlife_annual_hours": design["annual_endowment_hours"] * fit["mean_hours"],
                "earnings_growth_residual_se": fitted["earnings_growth"].standardize(
                    growth - fitted["earnings_growth"].value
                ),
                "midlife_hours_residual_se": fitted["mean_hours"].standardize(
                    fit["mean_hours"] - fitted["mean_hours"].value
                ),
                "objective": ev.objective,
                **{f"log_change_{k}": v for k, v in changes.items()},
                "material_mesh_change": check["material"],
            }
        )
        details.extend([key | early, key | later])
        if adjustment == 0:
            for shift in ADJUSTMENTS:
                # Only reprice the baseline choices. The asset path here is never used.
                repriced = replace(path, params=path.params._replace(training_pay_adjustment=shift))
                frozen[shift, ev.intervals] = 100 * math.expm1(
                    pilot_moments(repriced, market_work=True)["earnings_growth"]
                )
    return summaries, details, check, frozen


def asec_comparison(cells_path, windows, fitted, design):
    origin = design["model_origin_age"]
    rows = survey_pay_windows(
        cells_path, [(origin + start, origin + end) for start, end in windows]
    )
    growth = math.log(rows[1]["annual_earnings_1999"] / rows[0]["annual_earnings_1999"])
    if not math.isclose(growth, fitted["earnings_growth"].value, abs_tol=1e-10):
        raise ValueError("Survey cells and fitted earnings target disagree")
    return {
        "windows": rows,
        "earnings_growth_pct": 100 * math.expm1(growth),
        "midlife_annual_hours": design["annual_endowment_hours"] * fitted["mean_hours"].value,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=Path("output/calibration/depreciation-sensitivity")
    )
    parser.add_argument(
        "--inputs", type=Path, help="ASEC target directory used for the baseline fit"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output/calibration/training-pay-sensitivity")
    )
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if args.inputs is None:
        bundles = list((Path("output/empirical-targets/empirical") / SPEC_ID).glob("*/targets.csv"))
        if len(bundles) != 1:
            parser.error("Supply --inputs to identify the ASEC target directory")
        args.inputs = bundles[0].parent

    baseline_csv = args.baseline / "summary.csv"
    with baseline_csv.open(newline="") as stream:
        (baseline,) = [
            r
            for r in csv.DictReader(stream)
            if r["source"] == "model" and float(r["depreciation"]) == 0
        ]
    recorded = json.loads((args.baseline / "settings.json").read_text())["inputs_sha256"]
    hashes = {
        name: sha256((args.inputs / name).read_bytes()).hexdigest()
        for name in ("measurement_spec.json", "targets.csv", "cells.csv")
    }
    if {Path(path).name: digest for path, digest in recorded.items()} != hashes:
        parser.error("ASEC inputs differ from the zero-depreciation fit")
    spec = read_spec(args.inputs / "measurement_spec.json")
    if spec["data_kind"] != "empirical":
        parser.error("Expected empirical ASEC targets")
    targets = read_targets(args.inputs / "targets.csv", spec, {})
    fitted = {k: targets[k] for k in FIT_UNITS}
    windows = [
        (w["start"], w["end"]) for w in spec["windows"] if w["moment_id"] == "earnings_growth"
    ]
    pair = tuple(float(baseline[k]) for k in PARAMETERS)
    observed = asec_comparison(args.inputs / "cells.csv", windows, fitted, spec["design"])
    run = partial(run_scenario, pair=pair, fitted=fitted, windows=windows, design=spec["design"])
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run, ADJUSTMENTS))
    summaries, details, checks, frozen = [], [], [], {}
    for rows, levels, check, accounting in results:
        summaries.extend(rows)
        details.extend(levels)
        checks.append({"adjustment": rows[0]["adjustment"], **check})
        frozen.update(accounting)
    for row in summaries:
        row["fixed_baseline_choices_earnings_growth_pct"] = frozen[
            row["adjustment"], row["intervals"]
        ]
        if row["adjustment"] == 0:
            reference = "objective" if row["intervals"] == 96 else "coarse_objective_at_pair"
            if not math.isclose(row["objective"], float(baseline[reference]), rel_tol=1e-6):
                raise ValueError(f"Reference objective differs at {row['intervals']} intervals")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "summary.csv", summaries)
    write_csv(args.output / "windows.csv", details)
    write_json(
        args.output / "checks.json",
        {"baseline": baseline, "asec": observed, "inputs_sha256": hashes, "mesh_checks": checks},
    )
    print(
        f"{'Adjustment':>10} {'Early earnings growth':>23} {'Midlife hours':>15} {'Objective':>12}"
    )
    print(
        f"{'ASEC':>10} {observed['earnings_growth_pct']:22.2f}% "
        f"{observed['midlife_annual_hours']:15.1f}"
    )
    for row in summaries:
        if row["intervals"] == 96:
            print(
                f"{row['adjustment']:+10.2f} {row['earnings_growth_pct']:22.2f}% "
                f"{row['midlife_annual_hours']:15.1f} {row['objective']:12.2f}"
            )
    print(f"Saved results in {args.output}")


if __name__ == "__main__":
    main()
