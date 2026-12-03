"""Explain hourly pay growth at the wider grid's best 96-interval parameter pair."""

import argparse
import csv
import json
from math import log
from pathlib import Path

from blinder_weiss.diagnostics import _market_hours, _window_mean
from blinder_weiss.identification import predict_pilot_moments
from blinder_weiss.solver import CollocationResult


def window_pay(path: CollocationResult, start: int, end: int) -> dict[str, float]:
    """Use ratios of window totals so the two factors multiply to hourly pay."""
    paid = _market_hours(path)
    hours = _window_mean(path.time, paid, start, end)
    # g(0) = 1. At the same hours and human capital, full pay would be K per hour.
    potential = _window_mean(path.time, paid * path.human_capital, start, end)
    earned = _window_mean(path.time, paid * path.wage, start, end)
    if min(hours, potential, earned) <= 0:
        raise ValueError(f"Pay decomposition requires positive totals in [{start}, {end})")
    return {
        "Hours-weighted human capital": potential / hours,
        "Fraction of potential earnings paid": earned / potential,
        "Earnings per paid hour": earned / hours,
    }


def save_age_profile(path: CollocationResult, directory: Path) -> None:
    import numpy as np
    from blinder_weiss.calibration import SPEC_PATH
    from matplotlib.figure import Figure
    from scipy.interpolate import CubicHermiteSpline

    design = json.loads(SPEC_PATH.read_text())["design"]
    endowment = design["annual_endowment_hours"]
    node_ages = design["model_origin_age"] + path.time
    ages = np.arange(int(node_ages[0]) + 10, int(node_ages[-1]) + 1)
    params = path.params
    a = params.human_capital_productivity
    delta = params.human_capital_depreciation
    # The log-stock derivative is linear between nodes because q is linear there.
    rate = a * path.training_time - delta
    log_stock = CubicHermiteSpline(node_ages, path.log_human_capital, rate)(ages)
    stocks = np.exp(log_stock)
    hours = endowment * np.array(
        [_window_mean(node_ages, path.training_time, age, age + 1) for age in ages[:-1]]
    )
    replacement_hours = endowment * delta / a

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "training_by_age.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "age_at_start",
                "human_capital_start",
                "human_capital_end",
                "annual_training_hours",
                "net_log_stock_growth",
            )
        )
        writer.writerows(
            zip(ages[:-1], stocks[:-1], stocks[1:], hours, np.diff(log_stock), strict=True)
        )

    fig = Figure(figsize=(9, 6.7))
    upper, lower = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.14, top=0.84, hspace=0.31)
    fig.text(0.12, 0.94, "Human capital and training from age 26", size=18, weight="bold")
    fig.text(
        0.12, 0.895, "Shaded bands mark the earnings windows at ages 26–30 and 36–40.", size=11
    )
    for ax in (upper, lower):
        for start in (26, 36):
            ax.axvspan(start, start + 5, color="#e8ecef", zorder=0)
        ax.grid(axis="y", color="#d0d5d8", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlim(ages[0], ages[-1])
    upper.plot(ages, stocks, color="#17675f", linewidth=2.5)
    upper.set_title("Human capital at each birthday (model units)", loc="left", fontsize=12)
    upper.set_ylim(bottom=0)
    lower.stairs(hours, ages, baseline=None, color="#a34d29", linewidth=2.2)
    lower.set_title("Training in equivalent hours of schooling per year", loc="left", fontsize=12)
    lower.set_ylim(-40, hours.max() * 1.12)
    lower.axhline(replacement_hours, color="#4b5464", linestyle="--", linewidth=1.2)
    lower.text(
        ages[-1] - 0.7,
        replacement_hours + 70,
        f"{replacement_hours:,.0f} hours to offset depreciation",
        ha="right",
        color="#3c4552",
    )
    lower.set_xticks(ages[::10])
    lower.set_xlabel("Age (years)")
    fig.text(
        0.12,
        0.035,
        f"Productivity {a:g}   ·   Depreciation {delta:.0%} per year   ·   "
        f"Leisure weight {params.leisure_weight:g}   ·   {path.config.intervals} intervals",
        size=9,
        color="#4b5464",
    )
    figure_path = directory / "training_by_age.png"
    fig.savefig(figure_path, dpi=180)
    print(f"Saved {figure_path} and {directory / 'training_by_age.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--age-profile",
        type=Path,
        metavar="DIRECTORY",
        help="Save a figure and annual data for human capital and training.",
    )
    args = parser.parse_args()
    prediction = predict_pilot_moments(0.46, 1.20, intervals=96)
    if prediction.failure or prediction.selected is None:
        raise RuntimeError(prediction.failure or "No accepted model path")
    path = prediction.selected.path
    early, late = window_pay(path, 10, 15), window_pay(path, 20, 25)
    print(f"{'Measure':36} {'Ages 26–30':>11} {'Ages 36–40':>11} {'Log change':>11}")
    for name, initial in early.items():
        final = late[name]
        print(f"{name:36} {initial:11.5f} {final:11.5f} {log(final / initial):11.5f}")
    if args.age_profile is not None:
        save_age_profile(path, args.age_profile)


if __name__ == "__main__":
    main()
