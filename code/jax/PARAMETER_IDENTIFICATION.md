# Can earnings growth and hours distinguish productivity from the weight on leisure?

**Use a local two-parameter search for Plan 4.** Center it at productivity
*a* = 0.22 and leisure weight *w* = 1, with each log parameter within 0.02
of its center. This gives *a* in **[0.215644, 0.224444]** and *w* in
**[0.980199, 1.020201]** (rounded). The two fitted moments distinguish the
parameters locally. All 13 tested points in this rectangle, including its
corners, select the longer-working-life path on both meshes. The smallest
utility advantage over a distinct accepted competitor in the rectangle is
0.799. These checks cover the sampled points and the local optima reached by the
solver starts.

Use 48 intervals for search and verify competitive fits at 96. Keep the wider
box as a stress test. At *a* = 0.210468 and *w* = 1, mesh refinement reverses the
ranking of two accepted paths, shifting predicted hours by 0.425 of available
time. That jump is large enough to dominate a fit.

## Reproduction and shared evaluator

From the repository root with the project environment installed, run

```bash
LD_LIBRARY_PATH="$PWD/.devenv/profile/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python code/jax/parameter_identification.py --workers 4
```

The command writes `points.csv` with both meshes and full-precision parameter
pairs under `output/parameter_identification/`. In the same directory,
`candidates.json` retains every guess, solver status, acceptance diagnostic,
control profile, utility gap and fitted-moment difference.
`sensitivity.json` contains raw and scaled matrices and singular vectors.
`one_sided.csv` compares adjacent parameter pairs along each sampled row and
column, for the selected path and for each available family.
`specification.json` records fixed parameters, bounds, solver settings and
scales. Held-out model predictions go to `holdout_predictions.csv`.

```python
from blinder_weiss import predict_pilot_moments
from blinder_weiss.identification import SEARCH_BOUNDS

prediction = predict_pilot_moments(0.22, 1.0)
if prediction.failure is not None:
    raise ValueError(prediction.failure, [
        (row.candidate.start, row.candidate.diagnostics.failed_checks, row.failure)
        for row in prediction.candidates
    ])
growth = prediction.fit["earnings_growth"]
hours = prediction.fit["mean_hours"]
```

`SEARCH_BOUNDS` gives the recommended bounds at full precision. The result
carries the measurement `spec_id`, units by moment ID, and the highest-utility
accepted candidate in `selected`. An undefined requested moment makes the
evaluation ineligible even when another candidate has defined moments.
`intervals=96` refines the pair. Request `include_holdout=True` after freezing
a fit to populate `holdout["late_mean_hours"]`.

## Measurement and fixed parameters

The study uses the Plan 2 ASEC specification `bw-asec-entry1983-v1`. The
comparison population is the 1965 birth-year proxy cohort of US men whose
highest qualification is high school. It includes eligible wage/salary workers
and genuine nonworkers with zeros. Each model candidate represents one individual, with
no self-employment sector, survey missingness or calendar shocks. Model year zero
is age 16. For the prior-year ASEC outcomes, model year is interview age minus
one minus 16. Potential labor-market entry at 18 is a separate date. See the
[survey measurement specification](../r/measurement_spec.json).

| Moment ID | Role | Counterpart | Unit |
|---|---|---|---|
| `earnings_growth` | Fit | Log mean real annual labor earnings in [20,25) less log mean in [10,15) | `log_points` |
| `mean_hours` | Fit | Mean paid work in [20,40), including paid training | `time_share` |
| `late_mean_hours` | Holdout | Same paid work measure in [40,45) | `time_share` |

The model time endowment is 5,840 waking hours per year. Multiplying model
market hours by 5,840 gives annual paid hours, so division by the survey
endowment recovers the model share. At nodes where the training fraction reaches 0.999999, market hours and earnings are zero. Other paid training
counts at full job hours. Nonworkers remain in both window denominators.
Integrating the linearly interpolated node outputs over the exact window gives
the equal-weight average of its one-year integrals. Earnings enter as arithmetic
means before taking logs. A constant normalization of real earnings cancels.
The schooling adjustment leaves midlife mean hours unchanged on every accepted
path in this study. Reconstructing human capital from the time integral of
`a*q - depreciation` and averaging one year at a time reproduced all 185
candidate fitted vectors within 8 × 10⁻¹⁶ in their respective units.

| Fixed quantity | Value |
|---|---:|
| Horizon | 70 years |
| Initial assets, borrowing floor, initial human capital | 5, 0, 1 |
| Interest, discount, human-capital depreciation rates | 0.05, 0.03, 0.05 |
| Consumption weight, bequest weight | 1, 1 |
| Consumption, leisure and bequest powers | −1 each (CRRA 2) |

## Independent responses near the benchmark

Each column of the raw matrix is the difference of the selected fitted vectors
at `theta * exp(+step)` and `theta * exp(-step)`, divided by twice the log step.
Rows are earnings growth and hours. Columns are log productivity and log
leisure weight. All eight endpoints select the longer-working-life family on
both meshes. For the SVD, divide the first row by **0.01 log points** and the
second by **0.005 hours share**, the project's absolute mesh tolerances. These
provisional scales describe numerical resolution. The table below predates the survey extract.
Dividing the same raw matrix rows by the subsequently measured ASEC standard errors
(0.029149 and 0.002641) gives condition numbers of 2.15–2.60 across both steps and
meshes. All four local sensitivity matrices remain full rank at the benchmark.
Supply `--targets PATH/targets.csv` to reproduce the empirical scaling.
Holdout values and SEs do not enter this calculation. [Empirical targets](../r/README.md#empirical-estimates)

| Intervals | Log step | Growth row | Hours row | Scaled singular values | Condition number | Weak unit direction in log parameters |
|---:|---:|---|---|---|---:|---|
| 48 | 0.01 | (−3.496, 1.695) | (0.0039, −0.1993) | 388.92, 35.48 | 10.96 | (0.440, 0.898) |
| 48 | 0.02 | (−3.965, 1.712) | (0.0433, −0.2013) | 432.57, 33.47 | 12.92 | (0.400, 0.916) |
| 96 | 0.01 | (−4.072, 1.849) | (0.0312, −0.2098) | 447.77, 35.58 | 12.59 | (0.417, 0.909) |
| 96 | 0.02 | (−4.051, 1.947) | (0.0279, −0.2175) | 450.09, 36.73 | 12.25 | (0.437, 0.899) |

Higher productivity reduces earnings growth across the two measurement
windows. Higher leisure weight raises that growth and lowers hours. Moving the
parameters up together in the indicated proportions offsets much of the growth
response. A 0.01 log displacement along the weak unit direction produces only
0.33–0.37 provisional scale units in the fitted vector. The same displacement
along the strong direction produces 3.89–4.50. As a check away from the center,
split the inner rectangle at each benchmark coordinate. In each of the four
resulting cells, average the two opposite edge slopes per log parameter. The
smallest scaled singular value ranges from 32.1 to 37.3 on 48 intervals and
from 35.9 to 37.6 on 96.

Within the recommended box the largest absolute selected mesh differences
are 0.00928 in growth and 0.00063 in hours. Both pass the documented tolerances.
At the minus-1% productivity endpoint, refinement shifts growth by 0.00928
against a center-to-endpoint 48-interval signal of 0.03534. It shifts hours
by 0.00045 against an hours signal of only 0.00016. At plus-1% leisure weight,
the corresponding 48-interval signals are +0.01674 and −0.00198. Hours carry
most of the independent information about leisure weight. If empirical
uncertainty or mesh changes make that joint direction unresolved, fix leisure
weight externally (1.0 for the benchmark experiment) and estimate productivity
from earnings growth. Midlife hours then provide a check. Late hours remain
reserved.

## The switch between lifecycle paths

The checked solver retains both standard guesses at every destination. At 48
intervals it also starts from the two solutions at the fixed reference pair
(0.209, 1), independent of evaluation order. At 96 it interpolates each
distinct coarse path and retains both standard guesses. Both meshes use
variable scaling, Hermite–Simpson collocation, SLSQP, the projected KKT check
and independent integration. Additional local optima may exist. A maximum node difference above 0.001 in hours
or training time distinguishes candidates at the same parameter pair and mesh.
Across pairs and meshes, the nearest reference profile in RMS hours and
training time on a quarter-year grid identifies the family. For every accepted candidate the RMS distance was below 0.056 to its own
reference and above 0.214 to the other. The labels “short” and “long”
describe those working lives.

At (0.209, 1) the short path wins by 0.328062 utility units on 48 intervals
and 0.327694 on 96. Its 48-interval growth and hours are −1.217881 and
0.070534. The long path gives +0.955931 and 0.498211. Holding leisure weight
at 1, the short path still wins at productivity 0.210 and the long path wins
at 0.211. At the low-productivity corners, lowering the leisure weight to 0.95
selects the long path, while raising it to 1.05 selects the short path.

The extra point at 0.210468 probes the interval between the two meshes'
estimated utility crossings. The short path wins by 0.000216 on 48 intervals
and the long path by 0.000173 on 96. On their own, the short path's moments
change by about (+0.00166, +0.00036) across meshes and the long path's by
(−0.00124, −0.00049). Changing the winner moves the selected moments by
**(+2.12500, +0.42495)**, over 200 and 84 times their respective mesh tolerances.

| Interval in productivity at *w* = 1 | Mesh | Selected slopes (growth, hours) per log *a* | Short-path slopes | Long-path slopes |
|---|---:|---|---|---|
| 0.210 → 0.210468 | 48 | (3.11, 0.58), short → short | (3.11, 0.58) | (−3.96, 0.25) |
| 0.210468 → 0.211 | 48 | (838.16, 168.78), short → long | (4.49, 0.75) | (−4.07, 0.26) |
| 0.210 → 0.210468 | 96 | (957.59, 191.35), short → long | (3.75, 0.62) | (−3.70, 0.16) |
| 0.210468 → 0.211 | 96 | (−3.72, 0.17), long → long | (3.79, 0.64) | (−3.72, 0.17) |

The selected secant across the switch measures the discrete change in working
life. Within-family responses on the same interval stay orders of magnitude
smaller. Matching moments by choosing a lower-utility candidate would change
the model being fitted.

## Point-by-point results

The table gives the selected 48-interval solution and signed 96-minus-48
differences. Both meshes agreed on the family except at the near tie. All 98
coarse candidates and 86 of 87 fine candidates passed. The rejected candidate
was a refinement of the short path at the minus-1% productivity point. SLSQP
reported failure there. An independent standard guess recovered that family,
and the accepted long path had higher utility.

| Productivity | Leisure weight | Family | Utility | Growth | Hours | Δ growth | Δ hours |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0.220000 | 1.000000 | long | -99.488879 | 0.743830 | 0.503531 | +0.002139 | -0.000189 |
| 0.209000 | 1.000000 | short | -101.924195 | -1.217881 | 0.070534 | -0.001082 | +0.000274 |
| 0.231000 | 1.000000 | long | -96.882315 | 0.580219 | 0.502153 | -0.005264 | +0.000193 |
| 0.220000 | 0.950000 | long | -96.390434 | 0.650389 | 0.513990 | -0.000520 | +0.000059 |
| 0.220000 | 1.050000 | long | -102.543471 | 0.839172 | 0.492064 | +0.004355 | +0.000402 |
| 0.209000 | 0.950000 | long | -99.136581 | 0.865177 | 0.511239 | -0.000560 | +0.000154 |
| 0.209000 | 1.050000 | short | -104.179361 | -1.319504 | 0.056093 | +0.000679 | +0.000159 |
| 0.231000 | 0.950000 | long | -93.808972 | 0.493958 | 0.512056 | +0.008729 | -0.000517 |
| 0.231000 | 1.050000 | long | -99.914578 | 0.655193 | 0.493466 | +0.002709 | -0.000463 |
| 0.217811 | 1.000000 | long | -100.027037 | 0.779166 | 0.503372 | +0.009282 | -0.000453 |
| 0.222211 | 1.000000 | long | -98.952002 | 0.709256 | 0.503449 | -0.002241 | +0.000093 |
| 0.220000 | 0.990050 | long | -98.875839 | 0.726668 | 0.505532 | +0.000549 | -0.000061 |
| 0.220000 | 1.010050 | long | -100.106347 | 0.760574 | 0.501547 | +0.003618 | -0.000271 |
| 0.215644 | 1.000000 | long | -100.565703 | 0.829771 | 0.501814 | +0.001398 | +0.000631 |
| 0.224444 | 1.000000 | long | -98.416401 | 0.671160 | 0.503547 | -0.002036 | +0.000015 |
| 0.220000 | 0.980199 | long | -98.267187 | 0.709034 | 0.507552 | -0.001155 | +0.000072 |
| 0.220000 | 1.020201 | long | -100.728284 | 0.777506 | 0.499501 | +0.008234 | -0.000577 |
| 0.215644 | 0.980199 | long | -99.340992 | 0.782688 | 0.507230 | +0.009185 | -0.000383 |
| 0.215644 | 1.020201 | long | -101.807589 | 0.868254 | 0.497304 | +0.002021 | +0.000131 |
| 0.224444 | 0.980199 | long | -97.198305 | 0.629129 | 0.507916 | +0.005270 | -0.000485 |
| 0.224444 | 1.020201 | long | -99.652061 | 0.710307 | 0.499275 | -0.003275 | +0.000109 |
| 0.210000 | 1.000000 | short | -101.891077 | -1.204279 | 0.073121 | +0.000233 | +0.000278 |
| 0.210468 | 1.000000 | short → long | -101.874976 | -1.197352 | 0.074422 | +2.125000 | +0.424949 |
| 0.211000 | 1.000000 | long | -101.739083 | 0.918598 | 0.500520 | -0.000344 | -0.000730 |
| 0.212000 | 1.000000 | long | -101.484101 | 0.900295 | 0.500845 | -0.000318 | -0.000203 |
