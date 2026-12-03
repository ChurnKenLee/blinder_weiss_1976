"""Profile training pay while fitting productivity, leisure weight and leisure curvature."""

import argparse
import fcntl
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from blinder_weiss.calibration import Target, read_spec, read_targets
from parameter_identification import write_csv, write_json
from three_moment_fit import BASE_CURVATURE, HIGH, LOW, MOMENTS, evaluate, local_fit

# Same productivity and weight ranges as the three-moment run. For u(l) = w*l^p/p,
# relative curvature is 1-p. The negative range avoids the logarithmic special case.
BOUNDS = (np.r_[LOW[:2], -5.0], np.r_[HIGH[:2], -0.05])
PAY = (0.0, 0.25, 0.55, float(HIGH[2]))
PARAMS = ("human_capital_productivity", "leisure_weight", "leisure_power")


def solve(params, *, intervals, targets, shift, holdout=False):
    a, weight, power = params
    row = evaluate(
        (a, weight, shift),
        intervals=intervals,
        targets=targets,
        leisure_power=power,
        holdout=holdout,
    )
    return {**row, "params": params, "training_pay_adjustment": shift}


def screen(shift, baseline, mean_hours):
    # Include starts near the two earlier interior matches. At alternative powers
    # preserve marginal utility of leisure at the observed midlife mean hours.
    a, w = {0.25: (0.14751724, 1.77922890), 0.55: (0.14291640, 1.90645579)}.get(shift, baseline[:2])
    starts = [
        (a, np.clip(w * (1 - mean_hours) ** (-1 - power), np.exp(LOW[1]), np.exp(HIGH[1])), power)
        for power in (-1.0, -2.0, -3.5)
    ]
    if shift == 0:
        starts.extend([(0.29138524, 1.96789198, -1.0), (0.15, 1.55, -1.0)])
    return starts


def fit_curve(shift, seed, mesh, targets, output, suffix):
    return local_fit(
        seed,
        mesh,
        targets,
        output,
        f"{suffix}_{shift:.5f}",
        predictor=partial(solve, shift=shift),
        bounds=BOUNDS,
        max_nfev=20,
        match_tolerance=0.005,
    )


def original_pay_seed(coarse):
    # Follow the lower-productivity branch back to the original job frontier.
    lower = np.array(coarse[0.25]["params"])
    upper = np.array(coarse[0.55]["params"])
    guess = lower + (0.25 / (0.55 - 0.25)) * (lower - upper)
    low, high = BOUNDS
    return tuple(np.clip(guess, np.r_[np.exp(low[:2]), low[2]], np.r_[np.exp(high[:2]), high[2]]))


def read_inputs(baseline):
    settings = json.loads((baseline / "settings.json").read_text())
    report = json.loads((baseline / "result.json").read_text())
    for name, digest in settings["input_sha256"].items():
        with Path(name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Input differs from three-moment calibration: {name}")
    (spec_path,) = [
        Path(name)
        for name in settings["input_sha256"]
        if Path(name).name == "measurement_spec.json"
    ]
    spec = read_spec(spec_path)
    if settings["depreciation"] != 0 or spec["data_kind"] != "empirical":
        raise ValueError("Expected the zero-depreciation three-moment empirical fit")
    fitted = {k: Target(**settings["fitted"][k]) for k in MOMENTS}
    return fitted, spec, spec_path, report["winner"]["params"], settings


def run(args):
    output = args.output
    fitted, spec, spec_path, baseline, settings = read_inputs(args.baseline)
    (output / "summary.csv").unlink(missing_ok=True)
    (output / "result.json").unlink(missing_ok=True)
    annual = spec["design"]["annual_endowment_hours"]
    starts = {s: screen(s, baseline, fitted["mean_hours"].value) for s in PAY}
    write_json(
        output / "settings.json",
        {
            "depreciation": 0,
            "training_pay_adjustments": PAY,
            "parameters": PARAMS,
            "bounds": [
                [float(np.exp(LOW[0])), float(np.exp(HIGH[0]))],
                [float(np.exp(LOW[1])), float(np.exp(HIGH[1]))],
                [-5, -0.05],
            ],
            "baseline": baseline,
            "fitted": settings["fitted"],
            "input_sha256": settings["input_sha256"],
            "starts": {str(s): p for s, p in starts.items()},
        },
    )
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        trials = {s: [] for s in PAY}
        jobs = {
            pool.submit(solve, p, intervals=48, targets=fitted, shift=s): s
            for s in PAY
            for p in starts[s]
        }
        for future in as_completed(jobs):
            trials[jobs[future]].append(future.result())
        best = {}
        for s in PAY:
            feasible = [r for r in trials[s] if r["objective"] is not None]
            if not feasible:
                raise RuntimeError(f"No accepted starting point for training-pay adjustment {s}")
            best[s] = min(feasible, key=lambda r: r["objective"])
        jobs = {
            pool.submit(fit_curve, s, r["params"], 48, fitted, output, "coarse"): s
            for s, r in best.items()
            if s != 0
        }
        coarse = {}
        for future in as_completed(jobs):
            s = jobs[future]
            coarse[s] = future.result()
            print(
                f"48 intervals, pay adjustment {s:+.3f}, objective {coarse[s]['objective']}",
                flush=True,
            )
        seed = original_pay_seed(coarse)
        continuation = pool.submit(solve, seed, intervals=48, targets=fitted, shift=0.0).result()
        trials[0.0].append(continuation)
        write_json(output / "screen.json", [r for group in trials.values() for r in group])
        if (
            continuation["objective"] is not None
            and continuation["objective"] < best[0]["objective"]
        ):
            best[0] = continuation
        coarse[0.0] = pool.submit(
            fit_curve, 0.0, best[0]["params"], 48, fitted, output, "coarse"
        ).result()
        print(
            f"48 intervals, original training pay, objective {coarse[0]['objective']}", flush=True
        )
        jobs = {
            pool.submit(solve, r["params"], intervals=96, targets=fitted, shift=s): s
            for s, r in coarse.items()
        }
        fine = {}
        for future in as_completed(jobs):
            s = jobs[future]
            fine[s] = future.result()
            if fine[s]["objective"] is None:
                raise RuntimeError(
                    f"Fine check failed for training-pay adjustment {s}: {fine[s]['failure']}"
                )
        # Refine near-matches on the fine mesh. A large coarse miss is only a
        # checked local result, so preserve its two mesh scores in the output.
        jobs = {
            pool.submit(fit_curve, s, r["params"], 96, fitted, output, "fine"): s
            for s, r in fine.items()
            if max(map(abs, r["errors"])) > 0.01 and coarse[s]["objective"] <= 3
        }
        refined = {jobs[f]: f.result() for f in as_completed(jobs)}
        chosen = {
            s: min(
                [fine[s]]
                + ([refined[s]] if s in refined and refined[s]["objective"] is not None else []),
                key=lambda r: r["objective"],
            )
            for s in PAY
        }
        # Each profile freezes its own three parameters before any holdout evaluation.
        jobs = {
            pool.submit(solve, r["params"], intervals=96, targets=fitted, shift=s, holdout=True): s
            for s, r in chosen.items()
        }
        confirmed = {jobs[f]: f.result() for f in as_completed(jobs)}
    late = read_targets(spec_path.with_name("targets.csv"), spec, {})["late_mean_hours"]
    rows = []
    for s in PAY:
        row = confirmed[s]
        if row["objective"] is None or not math.isclose(
            row["objective"], chosen[s]["objective"], abs_tol=1e-5, rel_tol=1e-4
        ):
            raise RuntimeError(f"Frozen fit did not reproduce at adjustment {s}")
        fit = row["fit"]
        rows.append(
            {
                "training_pay_adjustment": s,
                "half_training_pay": 0.5 + 0.25 * (BASE_CURVATURE + s),
                **dict(zip(PARAMS, row["params"], strict=True)),
                "relative_leisure_curvature": 1 - row["params"][2],
                "earnings_growth_pct": 100 * math.expm1(fit["earnings_growth"]),
                "midlife_annual_hours": annual * fit["mean_hours"],
                "change_in_midlife_hours": annual * fit["midlife_hours_change"],
                "objective": row["objective"],
                **{f"{k}_residual_se": e for k, e in zip(MOMENTS, row["errors"], strict=True)},
                "held_out_annual_hours": annual * row["late_mean_hours"],
                "held_out_residual_se": (row["late_mean_hours"] - late.value) / late.se,
            }
        )
    write_json(
        output / "result.json",
        {
            "coarse_runs": {str(s): coarse[s] for s in PAY},
            "fine_checks": [fine[s] for s in PAY],
            "fine_runs": {str(s): r for s, r in refined.items()},
            "confirmed": [confirmed[s] for s in PAY],
            "held_out_hours_observed": annual * late.value,
            "held_out_hours_se": annual * late.se,
        },
    )
    write_csv(output / "summary.tmp", rows)
    (output / "summary.tmp").replace(output / "summary.csv")
    for r in rows:
        print(
            f"Pay {r['half_training_pay']:.1%}, curvature {r['relative_leisure_curvature']:.4f}, "
            f"J={r['objective']:.5f}, held-out hours {r['held_out_annual_hours']:.1f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=Path("output/calibration/three-moment-fit")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output/calibration/leisure-curvature-fit")
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.output.resolve() == args.baseline.resolve():
        parser.error("Use distinct baseline and output directories and a positive worker count")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = os.open(args.output, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()
