"""Compare late hourly pay growth at the four frozen leisure-curvature fits."""

import csv
import json
import math
import subprocess
from functools import partial
from hashlib import file_digest
from io import StringIO
from pathlib import Path

from blinder_weiss.calibration import Target, evaluate_pair
from blinder_weiss.identification import predict_pilot_moments
from calibration_grid import retry_failed_refinement
from decompose_hourly_pay import window_pay
from depreciation_sensitivity import AGE_WINDOWS, model_pay_change, survey_pay_change
from parameter_identification import write_csv
from three_moment_fit import BASE_CURVATURE, measure

FITS = Path("output/calibration/leisure-curvature-fit")
OUTPUT = Path("output/calibration/late-hourly-pay")


def frozen_growth(row, targets, origin):
    a, w, power = row["params"]
    shift = row["training_pay_adjustment"]
    predict = partial(
        predict_pilot_moments,
        human_capital_depreciation=0.0,
        training_pay_adjustment=shift,
        leisure_power=power,
    )
    coarse = evaluate_pair((a, w), 48, targets, predictor=predict)
    if coarse.failure:
        raise RuntimeError(coarse.failure)
    fine = retry_failed_refinement(
        evaluate_pair((a, w), 96, targets, refine_from=coarse.prediction), targets
    )
    if fine.failure:
        raise RuntimeError(fine.failure)
    verified = measure(fine, targets)
    if any(
        abs(target.standardize(verified["fit"][k] - row["fit"][k])) > 0.001
        for k, target in targets.items()
    ):
        raise ValueError(f"Could not reproduce frozen calibration at pay adjustment {shift}")
    path = fine.prediction.selected.path
    growth = model_pay_change(path, origin)
    coarse_growth = model_pay_change(coarse.prediction.selected.path, origin)
    if growth is None or coarse_growth is None:
        raise ValueError("Hourly pay undefined in at least one late-career window")
    early, late = [window_pay(path, lo - origin, hi - origin) for lo, hi in AGE_WINDOWS]
    capital = late["Hours-weighted human capital"] / early["Hours-weighted human capital"]
    share = (
        late["Fraction of potential earnings paid"] / early["Fraction of potential earnings paid"]
    )
    if not math.isclose(growth, 100 * (capital * share - 1), abs_tol=1e-8):
        raise ValueError("Pay decomposition does not reproduce growth")
    return {
        "source": "model",
        "pay_at_half_training_pct": 100 * (0.5 + 0.25 * (BASE_CURVATURE + shift)),
        "relative_leisure_curvature": 1 - power,
        "growth_pct": growth,
        "capital_growth_pct": 100 * (capital - 1),
        "paid_share_growth_pct": 100 * (share - 1),
        "growth_at_48_intervals_pct": coarse_growth,
    }


def main():
    settings = json.loads((FITS / "settings.json").read_text())
    frozen = json.loads((FITS / "result.json").read_text())["confirmed"]
    if settings["depreciation"] != 0 or sorted(
        r["training_pay_adjustment"] for r in frozen
    ) != sorted(settings["training_pay_adjustments"]):
        raise ValueError("Expected all confirmed zero-depreciation fits")
    for name, digest in settings["input_sha256"].items():
        with Path(name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed calibration input: {name}")
    (spec_path,) = [
        Path(p) for p in settings["input_sha256"] if Path(p).name == "measurement_spec.json"
    ]
    spec = json.loads(spec_path.read_text())
    targets = {k: Target(**v) for k, v in settings["fitted"].items()}
    rows = []
    for fit in frozen:
        row = frozen_growth(fit, targets, spec["design"]["model_origin_age"])
        rows.append(row)
        print(
            f"Pay at half training {row['pay_at_half_training_pct']:.2f}%, "
            f"late pay growth {row['growth_pct']:.3f}%",
            flush=True,
        )

    raw = subprocess.check_output(
        [
            "Rscript",
            "code/r/late_hourly_pay_growth.R",
            Path("data") / spec["input_file"],
            spec_path.parent,
        ],
        text=True,
    )
    by_education = {int(r["education_code"]): r for r in csv.DictReader(StringIO(raw))}
    survey = by_education[73]
    observed = float(survey["growth_pct"])
    se = float(survey["se_pp"])
    if not math.isclose(
        observed, survey_pay_change(spec_path.with_name("cells.csv")), abs_tol=1e-8
    ):
        raise ValueError("Survey growth does not reproduce the frozen age cells")
    for row in rows:
        row["gap_vs_hs_pp"] = row["growth_pct"] - observed
        row["gap_in_hs_survey_se"] = row["gap_vs_hs_pp"] / se
    empirical = []
    for code, label in ((73, "high school"), (111, "bachelor's")):
        group = by_education[code]
        empirical.append(
            {
                **dict.fromkeys(rows[0]),
                "source": f"CPS ASEC ({label})",
                "growth_pct": float(group["growth_pct"]),
                "survey_se_pp": float(group["se_pp"]),
                "early_pay_1999": float(group["early_pay_1999"]),
                "late_pay_1999": float(group["late_pay_1999"]),
                "person_years": int(group["n"]),
                "households": int(group["households"]),
                "gap_vs_hs_pp": float(group["growth_pct"]) - observed if code == 111 else None,
                "education_gap_se_pp": float(group["gap_se_pp"]) if code == 111 else None,
            }
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "summary.csv", [*empirical, *rows])
    print(f"ASEC {observed:.3f}% (household-clustered SE {se:.3f} pp)")


if __name__ == "__main__":
    main()
