import csv
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import calibrate
import depreciation_sensitivity as sensitivity
import numpy as np
import pytest
from blinder_weiss import calibration
from blinder_weiss.calibration import (
    FIT_UNITS,
    SEARCH_BOUNDS,
    SPEC_ID,
    SPEC_PATH,
    TARGET_COLUMNS,
    Evaluation,
    Search,
    read_bounds,
    read_spec,
    read_targets,
)
from blinder_weiss.identification import PilotPrediction
from blinder_weiss.model import benchmark_params
from blinder_weiss.multistart import PathCandidate

ROWS = [
    [SPEC_ID, "late_mean_hours", "holdout", 0.32, "NA", "time_share", 5],
    [SPEC_ID, "mean_hours", "fit", 0.996, 0.005, "time_share", 20],
    [SPEC_ID, "earnings_growth", "fit", 0.2213, 0.01, "log_points", 10],
]


def load(tmp_path, rows=ROWS, scales=None):
    path = tmp_path / "targets.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(TARGET_COLUMNS)
        writer.writerows(rows)
    return read_targets(path, read_spec(SPEC_PATH), scales or {})


def prediction(a, w, *, intervals, params=None):
    # Fit is deliberately transparent, so the exact optimum is known.
    selected = SimpleNamespace(
        start="high_training",
        path=SimpleNamespace(
            lifetime_utility=10,
            params=benchmark_params() if params is None else params,
            time=np.array([0, 70]),
            hours=np.array([w, w]),
            training_time=np.zeros(2),
        ),
        diagnostics=SimpleNamespace(regime_sequence="work"),
    )
    return PilotPrediction(
        SPEC_ID,
        FIT_UNITS,
        {"earnings_growth": a, "mean_hours": w},
        {},
        None,
        cast(PathCandidate, selected),
        (),
        None,
    )


def test_depreciation_refits_both_parameters_before_computing_late_pay(tmp_path, monkeypatch):
    fitted = load(tmp_path)
    calls = []

    def checked(a, w, *, intervals, human_capital_depreciation):
        delta = human_capital_depreciation
        calls.append(("fit", delta))
        base = prediction(
            a, w, intervals=intervals, params=benchmark_params(human_capital_depreciation=delta)
        )
        return replace(base, fit={"earnings_growth": a - delta, "mean_hours": w - 2 * delta})

    def refine(p, *, intervals):
        assert intervals == 96
        calls.append(("refine", p.selected.path.params.human_capital_depreciation))
        return p

    def late(path, origin):
        assert origin == 16
        calls.append(("late", path.params.human_capital_depreciation))
        return None

    monkeypatch.setattr(sensitivity, "predict_pilot_moments", checked)
    monkeypatch.setattr(calibration, "refine_pilot_prediction", refine)
    monkeypatch.setattr(sensitivity, "model_pay_change", late)
    for delta in sensitivity.RATES:
        calls.clear()
        row = sensitivity.fit_rate(
            delta, fitted, {"model_origin_age": 16, "annual_endowment_hours": 5840}, tmp_path, 80
        )
        assert calls[-1] == ("late", delta)
        assert ("refine", delta) in calls[:-1]
        assert all(k != "late" and v == delta for k, v in calls[:-1])
        assert row["human_capital_productivity"] == pytest.approx(0.2213 + delta, abs=2e-4)
        assert row["leisure_weight"] == pytest.approx(0.996 + 2 * delta, abs=2e-4)
        assert row["late_hourly_pay_change_pct"] is None


def test_late_pay_uses_ratio_of_window_means_and_handles_retirement(tmp_path):
    path = SimpleNamespace(
        time=np.array([32, 36, 40]),
        hours=np.array([0.1, 0.2, 0.3]),
        wage=np.array([1.0, 2.0, 3.0]),
        investment_share=np.zeros(3),
    )
    assert sensitivity.model_pay_change(path, 16) == pytest.approx(56)
    cells = tmp_path / "cells.csv"
    with cells.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("spec_id", "outcome_age", "earnings_1999", "hours", "status"))
        for age in range(48, 56):
            midpoint = age + 0.5 - 16
            writer.writerow(
                (
                    SPEC_ID,
                    age,
                    np.interp(midpoint, path.time, path.hours * path.wage),
                    np.interp(midpoint, path.time, path.hours),
                    "ok",
                )
            )
    assert sensitivity.survey_pay_change(cells) == pytest.approx(56)
    path.hours[:] = 1e-14
    assert sensitivity.model_pay_change(path, 16) is None
    with cells.open("a") as stream:
        stream.write(f"{SPEC_ID},48,1,1,ok\n")
    with pytest.raises(ValueError, match="duplicate"):
        sensitivity.survey_pay_change(cells)


def test_matches_rows_and_requires_explicit_missing_fit_scales(tmp_path):
    targets = load(tmp_path)
    assert targets["earnings_growth"].value == 0.2213
    assert targets["late_mean_hours"].scale is None
    assert targets["mean_hours"].scale_source == "target SE"
    rows = [row.copy() for row in ROWS]
    rows[1][4] = "NA"
    with pytest.raises(ValueError, match="No positive SE for mean_hours"):
        load(tmp_path, rows)
    assert load(tmp_path, rows, {"mean_hours": 0.2})["mean_hours"].scale_source == "explicit"


@pytest.mark.parametrize(
    ("column", "value"),
    [
        (0, SPEC_ID + "-fixture"),
        (1, "other"),
        (2, "holdout"),
        (3, "nan"),
        (4, "inf"),
        (4, -1),
        (5, "annual_hours"),
        (6, 0),
    ],
)
def test_invalid_target_row(tmp_path, column, value):
    rows = [row.copy() for row in ROWS]
    rows[1][column] = value
    with pytest.raises(ValueError):
        load(tmp_path, rows)


def test_validates_keys_weights_and_measurement_rules(tmp_path):
    for rows in (ROWS + [ROWS[0]], ROWS[1:]):
        with pytest.raises(ValueError):
            load(tmp_path, rows)
    for scales in ({"mean_hours": 0}, {"mean_hours": float("nan")}, {"unknown": 2}):
        with pytest.raises(ValueError):
            load(tmp_path, scales=scales)
    spec = read_spec(SPEC_PATH)
    spec["windows"][0]["start"] += 1
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="windows"):
        read_spec(path)


def test_invalid_model_evaluations_and_all_failed_diagnostic(tmp_path):
    targets = load(tmp_path)
    base = prediction(0.2213, 0.996, intervals=48)
    for invalid in (
        replace(base, failure="integration failed"),
        replace(base, selected=None),
        replace(base, fit={"mean_hours": 0.996}),
        replace(base, fit={"mean_hours": 0.996, "earnings_growth": float("nan")}),
    ):
        logged = []
        search = Search(targets, SEARCH_BOUNDS, 48, logged.append, lambda *a, p=invalid, **kw: p)
        with pytest.raises(ValueError, match="All grid evaluations failed"):
            search.run(12)
        assert len(logged) == 9
        assert all(r["objective"] is None and r["failure"] for r in logged)


def test_recovery_holdout_isolation_cache_and_verification(tmp_path):
    baseline = load(tmp_path)
    records = []
    for holdout_value in (0.32, 42.0):
        targets = baseline | {
            "late_mean_hours": replace(baseline["late_mean_hours"], value=holdout_value)
        }
        log = []

        def partial_failure(a, w, *, intervals):
            if a < 0.216:
                raise ValueError("invalid path")
            return prediction(a, w, intervals=intervals)

        search = Search(targets, SEARCH_BOUNDS, 48, log.append, partial_failure)
        finalists, outcomes = search.run(80)
        winner = finalists[0]
        assert winner.pair == pytest.approx((0.2213, 0.996), abs=1e-5)
        assert any(r["failure"] for r in log)
        assert any(o["success"] for o in outcomes)
        assert len({tuple(o["start"]) for o in outcomes}) == 3
        assert len([r for r in log if r["stage"].endswith("_verify")]) >= 3
        records.append((winner.pair, winner.objective, log.copy()))
        point = (0.22, 1.0)
        search.evaluate(point, "check")
        count = len(log)
        search.evaluate(point, "repeat")
        assert len(log) == count
        search.evaluate(point, "different_mesh", intervals=96)
        search.evaluate(point, "fresh", fresh=True)
        assert len(log) == count + 2
    assert records[0] == records[1]


def test_rejects_an_optimum_that_fails_fresh_verification(tmp_path):
    tested = set()

    def first_only(a, w, *, intervals):
        p = prediction(a, w, intervals=intervals)
        if (a, w) in tested:
            return replace(p, failure="fresh solve failed")
        tested.add((a, w))
        return p

    search = Search(load(tmp_path), read_bounds(None), 48, lambda row: None, first_only)
    with pytest.raises(ValueError, match="No feasible optimum passed a fresh solve"):
        search.run(12)


def test_fit_writes_mesh_range_and_only_measures_holdout_after_freeze(tmp_path, monkeypatch):
    calls = []

    def checked(a, w, *, intervals):
        calls.append(("fit", intervals))
        return prediction(a, w, intervals=intervals)

    def refine(p, *, intervals):
        calls.append(("refine", intervals))
        return replace(p, fit=p.fit | {"earnings_growth": p.fit["earnings_growth"] + 0.02})

    def late(path):
        calls.append(("holdout", None))
        return 0.3

    monkeypatch.setattr(calibrate, "Search", lambda *args: Search(*args, predictor=checked))
    monkeypatch.setattr(calibration, "refine_pilot_prediction", refine)
    monkeypatch.setattr(calibrate, "late_mean_hours", late)
    out = tmp_path / "fit"
    out.mkdir()
    args = SimpleNamespace(
        measurement_spec=SPEC_PATH,
        targets=tmp_path / "targets.csv",
        identification=None,
        output=out,
        intervals=48,
        max_evals=80,
        scale=[],
    )
    results = []
    for holdout in (0.3, 0.9):
        calls.clear()
        load(tmp_path, [[*ROWS[0][:3], holdout, *ROWS[0][4:]], *ROWS[1:]])
        calibrate.fit(args)
        assert calls[-2:] == [("holdout", None)] * 2
        assert all(k != "holdout" for k, _ in calls[:-2])
        assert calls[-3] == ("refine", 96)
        r = json.loads((out / "result.json").read_text())
        assert r["converged"] and r["mesh_status"] == "unresolved"
        lo, hi = r["observed_numerical_range"]["earnings_growth"]
        assert hi - lo == pytest.approx(0.02)
        assert r["moments"][-1]["raw_residual"] == pytest.approx(0.3 - holdout)
        assert r["moments"][-1]["standardized_residual"] is None
        results.append((r["winner"], r["outer_results"], (out / "evaluations.jsonl").read_text()))
    assert results[0] == results[1]


def test_reads_plan3_domain_and_fixed_parameters(tmp_path):
    path = tmp_path / "specification.json"
    config = {
        "spec_id": SPEC_ID,
        "benchmark": benchmark_params()._asdict(),
        "recommended_bounds": SEARCH_BOUNDS.copy(),
    }
    path.write_text(json.dumps(config))
    assert read_bounds(path) == SEARCH_BOUNDS
    config["benchmark"]["training_pay_adjustment"] = 0.25
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="fixed benchmark"):
        read_bounds(path)
    del config["benchmark"]["training_pay_adjustment"]
    path.write_text(json.dumps(config))
    assert read_bounds(path) == SEARCH_BOUNDS
    config["recommended_bounds"]["leisure_weight"] = [0.95, 1.05]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="identified rectangle"):
        read_bounds(path)
    config["benchmark"]["horizon"] = 80
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="fixed benchmark"):
        read_bounds(path)


def test_distinct_near_minima_and_competitive_mesh_ordering(tmp_path):
    search = Search(load(tmp_path), SEARCH_BOUNDS, 48, lambda row: None, prediction)
    winner = Evaluation((0.22, 1.0), 48, 0.0, None, None)
    near = replace(winner, pair=(0.221, 1.0), objective=1e-6)
    same_pair_to_resolution = replace(near, pair=(0.221001, 1.0))
    competitor = replace(winner, pair=(0.219, 1.0), objective=0.4)
    distant = replace(winner, pair=(0.216, 1.0), objective=100.0)
    failed = replace(winner, pair=(0.224, 1.0), objective=None, failure="no path")
    for e in (near, same_pair_to_resolution, distant, failed):
        search.cache[e.pair, e.intervals] = e
    checked, tied = calibrate.competitive_points(search, [winner, competitor, distant])
    assert checked == [winner, near, competitor]
    assert tied == [near, same_pair_to_resolution]


def test_training_pay_search_proposes_the_interior_joint_fit():
    from training_pay_search import proposals

    # An affine moment map in log parameters has a known zero inside this triangle.
    truth = np.log([0.2, 1.5])
    offsets = np.array([[0.1, 0.2], [-0.2, 0.1], [0.05, -0.1]])
    rows = [
        {
            "human_capital_productivity": pair[0],
            "leisure_weight": pair[1],
            "residual_se": delta,
            "objective": delta @ delta,
        }
        for delta, pair in zip(offsets, np.exp(truth + offsets), strict=True)
    ]
    rows.append({"objective": None})
    points = proposals(rows, step=0.08)
    assert any(np.allclose(p, np.exp(truth), atol=1e-12, rtol=0) for p in points)
    np.testing.assert_allclose(proposals(rows[::-1], 0.08), points)


def test_training_pay_fine_search_checks_a_matching_pair_and_stays_on_its_pay_curve():
    from training_pay_search import refine_moments

    truth = np.log([0.145, 1.7])

    class ModelPool:
        def map(self, solve, points):
            for shift, a, w, mesh in points:
                assert shift == 0.25 and mesh == 96
                errors = np.array([[50, -20], [40, -70]]) @ (np.log([a, w]) - truth)
                yield {
                    "objective": errors @ errors,
                    "residual_se": errors.tolist(),
                    "human_capital_productivity": a,
                    "leisure_weight": w,
                }

    seed = {"adjustment": 0.25, "human_capital_productivity": 0.14, "leisure_weight": 1.65}
    best, trials = refine_moments(seed, {}, ModelPool())
    np.testing.assert_allclose(
        [best["human_capital_productivity"], best["leisure_weight"]], np.exp(truth)
    )
    assert len(trials) == 4 and best["objective"] < 1e-12


def test_midlife_contrast_uses_paid_hours_and_scores_all_three_residuals(tmp_path):
    from three_moment_fit import CONTRAST, measure, midlife_change

    path = SimpleNamespace(
        time=np.array([20, 25, 30, 35, 40, 45]),
        hours=np.array([0.4, 0.4, 0.3, 0.2, 0.1, 0.9]),
        investment_share=np.array([1, 0, 0, 0, 0, 0]),
    )
    assert midlife_change(path) == pytest.approx(-0.075)
    targets = load(tmp_path)
    targets[CONTRAST] = calibration.Target(-0.1, 0.01, 0.01, "target SE", 20)
    fit = {k: t.value + t.scale for k, t in targets.items() if k in FIT_UNITS}
    ev = SimpleNamespace(
        objective=2.0,
        summary=lambda: {},
        prediction=SimpleNamespace(fit=fit, selected=SimpleNamespace(path=path)),
    )
    row = measure(ev, targets)
    assert row["errors"] == pytest.approx([1, 1, 2.5])
    assert row["objective"] == pytest.approx(8.25)


def test_three_moment_refit_moves_all_parameters(tmp_path, monkeypatch):
    import three_moment_fit as fit

    solution = np.array([0.15, 1.8, 0.4])

    def evaluate(params, *, intervals, targets):
        errors = (fit.encode(params) - fit.encode(solution)) * np.array([10, 8, 6])
        return {"params": params, "objective": float(errors @ errors), "errors": errors.tolist()}

    monkeypatch.setattr(fit, "evaluate", evaluate)
    result = fit.local_fit((0.143, 1.9, 0.55), 48, {}, tmp_path, "three")
    assert result["converged"]
    np.testing.assert_allclose(result["params"], solution, atol=1e-6)


def test_curvature_fit_varies_power_at_fixed_training_pay(tmp_path, monkeypatch):
    import leisure_curvature_fit as fit

    truth = np.array([0.15, 1.5, -2.1])

    def evaluate(params, *, intervals, targets, leisure_power, holdout):
        a, w, shift = params
        assert shift == 0.25 and intervals == 48 and holdout is False
        errors = np.array([np.log(a / truth[0]), np.log(w / truth[1]), leisure_power - truth[2]])
        return {"params": params, "objective": float(errors @ errors), "errors": errors.tolist()}

    monkeypatch.setattr(fit, "evaluate", evaluate)
    result = fit.fit_curve(0.25, (0.14, 1.8, -1.0), 48, {}, tmp_path, "profile")
    assert result["converged"]
    np.testing.assert_allclose(result["params"], truth, atol=0.005)
    rows = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    assert all(row["training_pay_adjustment"] == 0.25 for row in rows)


def test_original_training_pay_start_extrapolates_the_matching_branch():
    from leisure_curvature_fit import original_pay_seed

    original = np.array([0.15, 1.3, -3.0])
    change = np.array([-0.02, 1.2, 2.0])
    profiles = {s: {"params": original + s * change} for s in (0.25, 0.55)}
    np.testing.assert_allclose(original_pay_seed(profiles), original)
