import csv
import json
from pathlib import Path

import pytest
from blinder_weiss.identification import FIT_UNITS, HOLDOUT_UNITS, SPEC_ID
from parameter_identification import MESH_TOLERANCES, row_scales


def test_identification_matches_plan2_specification() -> None:
    spec_path = Path(__file__).resolve().parents[1] / "code" / "r" / "measurement_spec.json"
    spec = json.loads(spec_path.read_text())
    assert spec["spec_id"] == SPEC_ID
    assert spec["design"]["model_origin_age"] == 16
    assert spec["design"]["outcome_year_lag"] == 1
    assert spec["design"]["annual_endowment_hours"] == 5840
    assert {
        (w["moment_id"], w["role"], w["unit"], w["start"], w["end"], w["coefficient"])
        for w in spec["windows"]
    } == {
        ("earnings_growth", "fit", FIT_UNITS["earnings_growth"], 10, 15, -1),
        ("earnings_growth", "fit", FIT_UNITS["earnings_growth"], 20, 25, 1),
        ("mean_hours", "fit", FIT_UNITS["mean_hours"], 20, 40, 1),
        ("late_mean_hours", "holdout", HOLDOUT_UNITS["late_mean_hours"], 40, 45, 1),
    }


def test_sensitivity_scaling_uses_only_matching_fitted_standard_errors(tmp_path) -> None:
    targets = tmp_path / "targets.csv"
    with targets.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("spec_id", "moment_id", "role", "value", "se", "unit", "n"))
        writer.writerows(
            (
                (SPEC_ID, "late_mean_hours", "holdout", "reserved", "reserved", "time_share", 10),
                (SPEC_ID, "mean_hours", "fit", 0.5, "NA", "time_share", 40),
                (SPEC_ID, "earnings_growth", "fit", 0.6, 0.12, "log_points", 20),
            )
        )
    scales, sources = row_scales(targets)
    assert scales == {"earnings_growth": 0.12, "mean_hours": MESH_TOLERANCES["mean_hours"]}
    assert sources["mean_hours"] == "provisional mesh tolerance"
    targets.write_text(targets.read_text().replace(SPEC_ID, SPEC_ID + "-fixture"))
    with pytest.raises(ValueError, match="both empirical fitted rows"):
        row_scales(targets)
