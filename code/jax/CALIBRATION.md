# Calibrating productivity and leisure weight

The original calibration fits human-capital productivity and leisure weight to ASEC earnings growth and midlife hours. Later calibrations also vary pay during training and the curvature of leisure utility, and target the decline in paid hours during midlife. [Original empirical fit](#empirical-fit) · [Three-moment leisure curvature search](#three-moment-leisure-curvature-search)

## Reproduce the synthetic fits

Run these commands in Bash from the repository root with the project environment installed.

```bash
export LD_LIBRARY_PATH="$PWD/.devenv/profile/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
runner=(.venv/bin/python code/jax/calibrate.py)
identification=()
if [[ -f output/parameter_identification/specification.json ]]; then
    identification=(--identification output/parameter_identification/specification.json)
fi

for mesh in 48 96
do
    inputs="output/calibration/synthetic-${mesh}/inputs"
    "${runner[@]}" generate --intervals "$mesh" --output "$inputs"
    "${runner[@]}" fit --measurement-spec "$inputs/measurement_spec.json" \
        --targets "$inputs/targets.csv" \
        "${identification[@]}" \
        --scale earnings_growth=0.01 --scale mean_hours=0.005 --scale late_mean_hours=0.005 \
        --output "output/calibration/recovery-${mesh}"
done

"${runner[@]}" stress --output output/calibration/stress
.venv/bin/python -m pytest -q tests/test_calibration.py
```

The checked-in input bundles can also be passed directly to `fit`. [48-interval synthetic inputs](fixtures/calibration/synthetic-48/) · [96-interval synthetic inputs](fixtures/calibration/synthetic-96/)

Both fits search on 48 intervals. The directory suffix identifies the **generation** mesh. The generating point, (0.2213, 0.994), is interior and off the initial grid in both coordinates. Each generated input directory contains a seven-column `targets.csv`, a `measurement_spec.json` with the synthetic ID, truth and mesh, and a `generation.json` with the checked candidates. The reported runs loaded Plan 3's generated `specification.json`. On a fresh checkout the command uses the same bounds and fixed parameters from the shared evaluator. [Plan 3 identification decision](PARAMETER_IDENTIFICATION.md)

## Run the empirical fit

Use the same shell setup above. Supply the 1992–2026 national IPUMS CPS ASEC person extract with the columns and coding specified by Plan 2. The R builder freezes the comparison population, age windows and input fingerprint. Its empirical output directory contains the two files consumed here. [Survey extract instructions](../r/README.md)

```bash
extract=data/cps_asec_1992_2026.csv.gz
Rscript code/r/build_targets.R "$extract"
digest=$(md5sum "$extract" | cut -d' ' -f1)
inputs="output/empirical-targets/empirical/bw-asec-entry1983-v1/$digest"
"${runner[@]}" fit --measurement-spec "$inputs/measurement_spec.json" \
    --targets "$inputs/targets.csv" --output "output/calibration/empirical-$digest"
```

Each fit row uses its positive survey SE by default. If a fitted SE is missing or zero, supply a prespecified positive `--scale MOMENT_ID=VALUE` in that moment's units. An explicit scale overrides an SE for that row. The fit directory records the actual scales and their sources. The late-hours SE or explicit scale is used only to report its standardized prediction error after freezing the fit. If both are absent, the table still gives its raw error. The fixture has a separate ID and the runner rejects it.

## Empirical fit

The best checked fit in the Plan 3 rectangle is **productivity 0.22444429** (bounds 0.21564371–0.22444429) and **leisure weight 1.02020134** (bounds 0.98019867–1.02020134). Two of the three outer starts converged to this upper corner. The third converged to (0.21800334, 1.02020134). All 59 parameter-and-mesh evaluations returned a fully accepted path with defined fitted moments. Results for extract #3 are under `output/calibration/empirical-ced402afd41e7ff0e7314ccccbfd95b9/`. [Survey target estimates and coverage](../r/README.md#empirical-estimates)

| Intervals | Moment | Role | Survey target | Prediction | Raw residual | Residual / survey SE |
|---:|---|---|---:|---:|---:|---:|
| 48 | Earnings growth (log points) | Fit | 0.177383 | 0.710307 | +0.532924 | +18.28 |
| 48 | Midlife hours (time share) | Fit | 0.290458 | 0.499275 | +0.208817 | +79.07 |
| 48 | Late hours (time share) | Holdout | 0.235801 | 0.266045 | +0.030244 | +4.00 |
| 96 | Earnings growth (log points) | Fit | 0.177383 | 0.707033 | +0.529649 | +18.17 |
| 96 | Midlife hours (time share) | Fit | 0.290458 | 0.499384 | +0.208926 | +79.11 |
| 96 | Late hours (time share) | Holdout | 0.235801 | 0.266159 | +0.030358 | +4.02 |

The 48-interval objective is 6,585.60. Midlife hours account for 94.9% of it. Across the evaluated 48-interval pairs, predicted midlife hours range from 0.4973 to 0.5079, compared with the survey share of 0.2905. Refining the frozen winner to 96 intervals yields an objective of 6,588.04 and preserves its schooling, training, pure work and retirement sequence (control RMS change 0.00121). The third start's alternative also ranks second after refinement, with objectives of 6,663.54 and 6,696.49 on the respective meshes.

At 96 intervals the selected path works **2,916 hours per year in midlife** against **1,696 observed**, and **1,554 hours in the held-out late window** against **1,377 observed**. The mesh check supports the numerical ranking. The large residuals and two binding bounds limit the empirical interpretation to the specified local search and fixed parameters.

## Wider empirical grid

**Widening the parameter grid brought midlife hours close to the ASEC target. Earnings growth remained high.** The best 96-interval pair among the checked points was productivity 0.46 and leisure weight 1.20. It reduced the hours gap from 1,220 to 63 hours per year. Its earnings-growth residual was still +0.496 log points, or 17.0 survey standard errors.

| Parameter pair or source | Intervals | Earnings growth, ages 26–30 to 36–40 | Annual paid hours, ages 36–55 | Objective |
|---|---:|---:|---:|---:|
| ASEC cohort | | 19.4% | 1,696 | |
| Original local fit (0.224444, 1.020201) | 96 | 102.8% | 2,916 | 6,588.04 |
| Best wider pair on 48 intervals (0.465, 1.25) | 48 | 96.6% | 1,725 | 295.83 |
| Same pair after refinement | 96 | 101.2% | 1,711 | 321.51 |
| Best wider pair on 96 intervals (0.46, 1.20) | 96 | 96.1% | 1,759 | 306.02 |
| Pair close to the survey hours target (0.48, 1.15) | 96 | 101.5% | 1,692 | 322.01 |

At (0.46, 1.20), the objective was 305.90 on 48 intervals. Both meshes selected schooling, paid training, pure work and retirement, with the last paid node near age 57. The pair with the smallest objective changed on refinement. These are finite-grid comparisons with the other economic parameters fixed.

The earnings-growth discrepancy comes from earnings per paid hour. Between ages 26–30 and 36–40, ASEC hours fell **2.4%** and real earnings per paid hour rose **22.4%**. At the best 96-interval pair, model hours fell **17.7%** and earnings per paid hour rose **138.3%**. Each window's earnings per paid hour is its mean earnings divided by its mean paid hours. This makes the two growth factors multiply to the change in mean earnings. The survey calculation uses the equal-age averages in `cells.csv` and the model calculation uses the same paid-hours convention as the fitted moments.

On the fitted model path, window hourly pay factors exactly as `(potential earnings / paid hours) × (actual earnings / potential earnings)`. Potential earnings are paid hours times human capital at each model node, integrated over the window. This values each paid hour at the wage available with zero current training while retaining the human capital generated along the solved path.

At 96 intervals, hours-weighted human capital rises from 7.527 to 20.371 model units (+0.996 log points). The fraction of potential earnings paid falls from 36.97% to 32.55% (−0.127 log points). Together they give +0.868 log points, or 138.3% growth in hourly pay. The share of paid time spent training, calculated as the window total of paid hours times the training share divided by total paid hours, rises from 70.8% to 74.6%. The 48-interval check gives contributions of +0.995 and −0.129 log points. With the project environment above, run `.venv/bin/python code/jax/decompose_hourly_pay.py` to reproduce the fine-mesh calculation. [Hourly pay decomposition](decompose_hourly_pay.py)

The annual profile shows sustained training. At the best fine-grid pair, annual training averages 2,052 hours at ages 26–30, 1,894 at 31–35 and 1,779 at 36–40. Paid hours fall faster than training hours, which explains why the share of paid time in training rises between the earnings windows. Human capital increases from 5.62 at the 26th birthday to 25.29 at the 41st. The largest single year accounts for 7.8% of this 15-year log increase. The highest birthday stock is 28.67 at age 44. Annual training then falls below the 635 hours needed to offset depreciation. The 48-interval solution gives the same peak birthday and first year below replacement.

With the same shell setup, run `.venv/bin/python code/jax/decompose_hourly_pay.py --age-profile output/figures` to produce the figure and its annual data in the same solve as the pay decomposition. Annual hours integrate the model's training time share over each birthday year and multiply by the 5,840-hour endowment. Birthday stocks use the solved log stock and its derivative, `0.46 × training time share − 0.05`, between mesh nodes. [Age profile](../../output/figures/training_by_age.png) · [Annual data](../../output/figures/training_by_age.csv)

Blinder and Weiss define the job index in equivalent schooling time. The plotted hours measure how much schooling would produce the same skill gain as learning on the job. A job can generate this learning while the worker performs productive tasks. [Definition following equation 8](../../bw_md/bw_1976.md)

**Late-career hourly pay provides a check on the 5% depreciation assumption.** The fitted path invests essentially zero in skills by age 48 and still has paid hours through age 55. With zero investment the hourly wage equals human capital, which falls at the depreciation rate. Between ages 48–51 and 52–55, model earnings per paid hour fall 17.4% on 96 intervals and 17.3% on 48. For the same windows the ASEC measure rises from $15.98 to $17.80 in 1999 dollars, up 11.4% (approximate household-clustered 95% interval +2.3% to +21.3%). Each window divides its equal-age mean earnings by its equal-age mean hours. The interval uses the same household score calculation as the fitted moments, including covariance across hours and earnings and across windows. This is a post-fit diagnostic for the 1965 synthetic cohort. Calendar wage changes and changes in the mix of workers also affect the survey comparison.

The exploratory grid varies productivity and leisure weight with all other parameters and the ASEC observation rules fixed. Each point uses the two standard starts and continuations from the known short and long working lives. The highest-utility accepted path determines its score. Only earnings growth and midlife hours enter the score and the choice of points to refine.

The first 36 pairs put the smallest distance at the highest productivity tested. The next 42 pairs extend productivity to 0.64, and another 16 fill in the neighborhood of the best pair in the extension. Of those 94 pairs, 82 had a defined 48-interval score. Six selected paths had nonpositive mean earnings in at least one window, and six pairs had no accepted solution. Within each grid, the three best eligible pairs advance to 96 intervals, along with any others within twice the original weighted mesh tolerance of the best distance. Each refinement starts from both standard guesses and the distinct 48-interval candidates.

The fine mesh covered 21 competitive pairs and one additional point chosen to check two competing work histories. At that additional pair, (0.28, 2.0), both meshes preferred the longer working life by about 0.825 utility units. The 96-interval paths devoted 34.76% and 0.43% of midlife waking hours to paid work respectively. The longer path supplied the fitted moments on both meshes.

From the repository root, use the shell environment and empirical input directory from the commands above.

```bash
grid=(.venv/bin/python code/jax/calibration_grid.py --inputs "$inputs")
wide="output/calibration/wide-$digest"
"${grid[@]}" --workers 6 --output "$wide"
"${grid[@]}" --workers 6 --output "$wide/extension" \
    --productivity 0.38 0.42 0.46 0.50 0.56 0.64 \
    --leisure-weight 0.6 0.9 1.2 1.5 1.8 2.1 2.4
"${grid[@]}" --workers 4 --output "$wide/local" \
    --productivity 0.435 0.45 0.465 0.48 --leisure-weight 1.05 1.15 1.25 1.35
"${grid[@]}" --workers 4 --output "$wide/recheck" --retry-fine \
    --productivity 0.45 0.465 --leisure-weight 1.15 1.25
"${grid[@]}" --workers 2 --output "$wide/recheck-local" --retry-fine \
    --productivity 0.45 0.465 --leisure-weight 1.05
"${grid[@]}" --output "$wide/recheck-extension" --retry-fine \
    --productivity 0.50 --leisure-weight 0.9
"${grid[@]}" --output "$wide/extension-best" --productivity 0.46 --leisure-weight 1.2
"${grid[@]}" --output "$wide/competing-paths" --productivity 0.28 --leisure-weight 2.0
```

Each run writes `grid.csv` with moments, objective, last paid age and mesh checks. The candidate JSON files retain all solver starts, failure reasons and utilities. Six of the 22 fine-mesh points initially had no accepted solution. Restarting from the stalled fine solutions with the SLSQP objective stopping tolerance set to 1e−9 produced accepted paths at all six. Each restart passed through the original acceptance checks, including the projected KKT and independent integration checks. At the fine-grid winner, the continuation from the coarse solution passed on the first attempt. The two standard guesses at that mesh failed the optimizer convergence check.

## Depreciation sensitivity

The full-budget run refit productivity and leisure weight at each fixed depreciation rate. Zero depreciation gave the smallest objective of the three and came within 10 annual hours of the midlife target. Its early earnings growth still exceeded ASEC by 35.7 percentage points (9.0 survey SEs in the fitted log-growth units).

| Depreciation | Early earnings growth | Midlife hours/year | Late hourly pay change | Fit objective on 96 intervals |
|---|---:|---:|---:|---:|
| ASEC | +19.4% | 1,696 | +11.4% | |
| 0% | +55.1% | 1,706 | +34.1% | 81.08 |
| 2.5% | +69.4% | 1,720 | −9.4% | 146.40 |
| 5% | +96.1% | 1,759 | −17.4% | 306.02 |

The zero-depreciation fit continues investing in skills at ages 48–55. Between the two four-year windows, its schooling-equivalent training averages fall from 603 to 288 hours per year. Hours-weighted human capital grows 9.2%, and the fraction of potential earnings paid rises from 70.5% to 86.6%. Those factors multiply to the 34.1% hourly-pay increase. At 2.5% depreciation, training already averages less than one equivalent hour per year in both windows, so the pay decline follows the loss of human capital.

All nine outer starts converged on 48 intervals. Refinement changed the winning pair at 0% and 5%. At 2.5% it preserved the winner but moved its earnings-growth prediction by more than the 0.01 log-point mesh tolerance. The ordering of the three depreciation rates by fit objective was the same on both meshes. The survey and model late-pay changes compare ages 48–51 with 52–55 and enter only after pair selection. [Run summary](../../output/calibration/depreciation-sensitivity/summary.csv)

Run the three-rate experiment from the repository root using the prepared ASEC targets.

```bash
LD_LIBRARY_PATH="$PWD/.devenv/profile/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python code/jax/depreciation_sensitivity.py
```

The script discovers the empirical bundle when exactly one exists. Use `--inputs DIRECTORY` to select a bundle containing `measurement_spec.json`, `targets.csv` and `cells.csv`. It runs depreciation rates of 0%, 2.5% and 5% in parallel. Use `--workers 1` to run sequentially.

Each rate gets a new bounded search over productivity (0.08–0.64) and leisure weight (0.6–4.0) on 48 intervals. The initial grid includes the benchmark and the previous wider-grid winner. Three outer starts use the original two fitted moments and their survey SEs. The script refines competitive pairs on 96 intervals and selects by the same objective. For that pair it compares the change in earnings per paid hour between ages 48–51 and 52–55 with the change calculated from `cells.csv`. A window with no paid work has an undefined pay change.

`output/calibration/depreciation-sensitivity/summary.csv` contains the ASEC comparison and one row per completed rate. Earnings and late pay changes are percentages, and midlife hours are annual hours. `bounds_hit` identifies estimates at a search limit. `outer_converged_at_pair` reports whether the selected pair came from a converged outer run. `mesh_check_unresolved` flags a failed or material mesh check or a change of winner on refinement. Per-rate directories contain the evaluation history and finalist checks. The default budget is 80 evaluations per outer start. `--max-evals 6` exercises the workflow with a small budget and can leave the optimization unconverged.

## Early-career training and pay at zero depreciation

The zero-depreciation fit predicts 55.1% earnings growth from ages 26–30 to 36–40. ASEC gives 19.4%. To test how much of the gap comes from the pay workers forgo to train, the calculation fixes productivity at 0.29138524 and leisure weight at 1.96789198. Each scenario adds `s × x × (1 − x)` to the benchmark pay share at every age, where `x` is the job's learning intensity. At `x = 0.5`, setting `s = ±0.25` changes pay by ±6.25 percentage points of potential hourly pay. Pure work pays the full value of human capital and pure schooling pays zero in all three cases.

| Pay share at half training | Earnings growth with baseline choices | Earnings growth after workers adjust | Annual paid hours, ages 36–55 | Earnings gap in survey SEs |
|---|---:|---:|---:|---:|
| ASEC | | 19.4% | 1,696 | |
| Lower (53.3%) | 56.2% | 52.6% | 1,724 | +8.4 |
| Baseline (59.5%) | 55.1% | 55.1% | 1,706 | +9.0 |
| Higher (65.8%) | 54.3% | 56.6% | 1,664 | +9.3 |

With workers in the same jobs for the same hours, increasing pay during training reduces predicted earnings growth from 55.1% to 54.3%. When workers can adjust their choices throughout life, training at paid jobs at ages 26–30 rises from 1,386 to 1,425 schooling-equivalent hours a year. Earnings growth then rises to 56.6%. The table uses 96 intervals.

In the baseline, hours-weighted human capital grows 82.1% and the fraction of potential pay received rises from 53.5% to 57.1%. Together these imply hourly pay growth of 94.5%, compared with 22.4% in ASEC. A 20.2% drop in model paid hours offsets some of that pay growth. Survey hours fall only 2.4%. Each fixed-pair comparison passed the 48-to-96 interval checks, and both meshes ranked the scenarios in the same order. The earlier depreciation search did change its preferred parameter pair on refinement, so this exercise is conditional on its selected 96-interval pair.

Run the diagnostic from the repository root after the depreciation sensitivity run.

```bash
LD_LIBRARY_PATH="$PWD/.devenv/profile/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python code/jax/training_pay_sensitivity.py
```

The script verifies the empirical input hashes and reproduces both saved baseline objectives. Under `output/calibration/training-pay-sensitivity/`, `summary.csv` contains both meshes and the log-growth decomposition, `windows.csv` gives model levels by age window, and `checks.json` records the survey window means and candidate diagnostics.

## Joint search over productivity, leisure preferences and training pay

The expanded model can match both fitted moments. At zero depreciation, productivity 0.14291640, leisure weight 1.90645579 and training-pay adjustment +0.55, the 96-interval solution gives **19.410% earnings growth** and **1,696.29 annual midlife hours**. The ASEC targets are **19.409%** and **1,696.28 hours**. At the same parameters, the 48-interval solution gives 19.401% and 1,696.29 hours. This pay curve pays 73.3% of potential pay at half training intensity. The benchmark curve pays 59.5%.

A second curve also matches the targets. With adjustment +0.25, productivity 0.14751724 and leisure weight 1.77922890, both fitted errors are within 0.013 survey standard errors. Both matching parameter pairs lie inside the previous bounds for productivity and leisure weight. The expanded search allowed these parameters to move jointly with training pay. On the original pay curve, the closest pair found still predicts 55.15% earnings growth.

| Pay share at half training | Earnings growth, ages 26–30 to 36–40 | Annual hours, ages 36–55 | Held-out annual hours, ages 56–60 |
|---|---:|---:|---:|
| ASEC | 19.41% | 1,696.3 | 1,377.1 |
| 50.8% | 50.80% | 1,707.9 | 1,170.9 |
| 53.3% | 51.23% | 1,707.2 | 1,203.2 |
| 59.5% (original) | 55.15% | 1,706.0 | 1,323.5 |
| 65.8% | 19.41% | 1,696.1 | 1,180.6 |
| 73.3% | 19.41% | 1,696.3 | 1,261.2 |

The two matching fits differ by 81 hours per year at ages 56–60. Their predictions fall 4.5 and 2.6 survey standard errors below the observed mean, respectively. The fitted moments alone therefore leave economically different training-pay curves consistent with the data.

This search keeps depreciation at zero and allows productivity (0.06–0.80) and leisure weight (0.45–5.0) to adjust together on each of five training-pay curves. The previous fixed-pair comparison held both at their zero-depreciation estimates. The two ASEC targets are earnings growth between ages 26–30 and 36–40 and mean annual paid hours at ages 36–55. Hours at ages 56–60 are held out until the best pair on each curve has been selected.

```bash
LD_LIBRARY_PATH="$PWD/.devenv/profile/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python code/jax/training_pay_search.py
```

On each curve, the runner first checks 17 pairs, including eight Sobol points spaced in log parameters. It then checks neighbors of the best pair and pairs where interpolation predicts a match. Every reported fit comes from a new lifecycle solve using the shared path checks. Two finalists per curve go to 96 intervals. The runner also follows promising parameter pairs toward lower training pay on 48 intervals, checks those candidates on 96 intervals, and directly refines the best initial screen point on 96 intervals. A fresh solve at each selected pair gives the held-out prediction. The per-curve results are in `output/calibration/training-pay-search/summary.csv`. The same directory contains the diagnostics for competing paths, mesh checks and target input hashes.

## Three-moment refit at zero depreciation

This exploratory calibration adds the change in mean annual paid hours from ages 36–45 to 46–55 to the two original targets. ASEC gives **−209.02 hours** with a **30.49-hour survey standard error**. The contrast gives each age equal weight and includes nonworkers. The R estimator forms the difference before aggregating influence contributions by household, preserving covariance between the two age windows. The contrast was chosen after comparing the previous fits with the age profile.

Of 38 initial parameter triples, 35 produced accepted paths and defined moments. Four of the seven coarse searches converged to essentially the same point near the upper limit on training pay, including starts at productivity 0.061 and 0.148. Two higher-productivity searches exhausted their budgets with objective values above 84. The results describe the best fit found in this search.

The 96-interval refit gives **productivity 0.14650**, **leisure weight 1.99956** and **training-pay adjustment +0.61803**. A job at half training intensity pays effectively 75% of potential hourly pay, the upper limit for this frontier. Compared on the three fitted moments, the objective falls from 8.077 at the previous 73.3%-pay calibration to 5.303. The largest remaining error is the decline in midlife hours.

| Moment | Role | ASEC | Model | Residual in survey SEs |
|---|---|---:|---:|---:|
| Earnings growth, ages 26–30 to 36–40 | Fit | 19.41% | 22.57% | +0.90 |
| Annual paid hours, ages 36–55 | Fit | 1,696.28 | 1,699.32 | +0.20 |
| Change in annual hours, ages 36–45 to 46–55 | Fit | −209.02 | −273.40 | −2.11 |
| Annual paid hours, ages 56–60 | Holdout | 1,377.08 | 1,290.40 | −1.96 |

The growth residual uses log points. Both fine-mesh optimizations returned nearly identical objective values, and a fresh solve reproduced the selected fit. At ages 56–60 the new calibration predicts 29 more annual hours than the previous 73.3%-pay calibration, leaving an 87-hour shortfall.

```bash
LD_LIBRARY_PATH="$PWD/.devenv/profile/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python code/jax/three_moment_fit.py
```

The command uses the existing empirical target bundle corresponding to the extract and reconstructs the third target from the same people. It searches productivity from 0.06 to 0.80, leisure weight from 0.45 to 5.0, and a continuous training-pay adjustment across the admissible quadratic family, stopping `1e-8` inside each open endpoint. A 38-point screen includes the earlier fits. The search uses up to five high-scoring, distinct starts and two additional starts from points that underpredict earnings growth. Bounded least squares minimizes the sum of squared survey-SE-scaled residuals on 48 intervals. Competitive candidates are checked and refined on 96 intervals. The objective uses diagonal weights, so its value describes fit rather than providing a joint hypothesis test. The final solve measures ages 56–60 after parameter selection.

The `output/calibration/three-moment-fit` directory contains `moments.csv` for the fitted and held-out comparisons, `result.json` for the verified parameters and coarse/fine diagnostics, and the target provenance and search history.

## Three-moment leisure curvature search

Allowing leisure curvature to vary produces a fit even on the original training-pay curve. That curve pays 59.55% of potential hourly earnings at half training intensity. With productivity 0.15159, leisure weight 0.93574 and curvature 3.76159, the model predicts a 209.13-hour decline in annual work during midlife. ASEC gives 209.02 hours. The earlier fixed-curvature fit predicted a 273.40-hour decline even at the upper limit on training pay.

| Pay share at half training | Relative leisure curvature | Earnings growth, 26–30 to 36–40 | Annual hours, 36–55 | Change in annual hours, 36–45 to 46–55 | Held-out annual hours, 56–60 |
|---|---:|---:|---:|---:|---:|
| ASEC | | 19.409% | 1,696.28 | −209.02 | 1,377.08 |
| 59.55% (original) | 3.762 | 19.410% | 1,696.18 | −209.13 | 1,419.17 |
| 65.80% | 2.989 | 19.416% | 1,696.28 | −209.02 | 1,392.85 |
| 73.30% | 2.529 | 19.415% | 1,696.28 | −209.02 | 1,389.09 |
| 75.00% | 2.464 | 19.418% | 1,696.29 | −209.05 | 1,388.32 |

All three fitted residuals are within 0.01 survey standard errors for every setting on the 96-interval mesh. The four fits predict 11 to 42 more hours per year than observed at ages 56–60 (survey SE 44.15 hours). These three targets leave multiple combinations of leisure curvature and training pay consistent with the data.

The earlier three-moment fit fixed the exponent in leisure utility at `p = −1`. For leisure share `L` and leisure weight `w`, the model uses `w L^p / p`. Its relative curvature is `1 − p`. A higher curvature makes an additional hour of leisure more valuable when leisure is already scarce, holding marginal utility at a reference level of leisure fixed.

This search keeps human-capital depreciation at zero. At each of four training-pay settings, it estimates productivity (0.06 to 0.80), leisure weight (0.45 to 5.0), and the leisure exponent (−5 to −0.05). The fitted data and survey standard errors are the same as in the preceding section. Each profile uses 48-interval starting solves, a 96-interval check and, where needed for a near match, fine-mesh refinement. To check the original pay curve, the runner also extrapolates a starting point from the fits at pay adjustments +0.25 and +0.55. It evaluates hours at ages 56–60 after fixing the three fitted parameters on each curve.

```bash
LD_LIBRARY_PATH="$PWD/.devenv/profile/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python code/jax/leisure_curvature_fit.py
```

The runner reads the saved three-moment calibration, verifies its input file hashes and writes the profiles to `output/calibration/leisure-curvature-fit/summary.csv`. The accompanying `result.json` contains the 48- and 96-interval results and the fresh solves used to calculate the held-out predictions.

## Late hourly pay growth at the four frozen fits

From ages 48–51 to 52–55, real hourly pay for high-school graduates in the 1965 ASEC cohort rises from $15.98 to $17.80 in 1999 dollars. That is **11.39% growth**, with a household-clustered standard error of **4.86 percentage points**. The original training-pay curve predicts flat pay. The other three predict growth of 4.09% to 5.34%. A 95% normal interval for the survey estimate spans 1.86% to 20.92% and contains all three positive predictions.

| Potential pay received at half training | Predicted pay growth | Gap from high-school ASEC (pp) | Gap / survey SE | Growth in hours-weighted human capital | Growth in fraction of potential pay received |
|---|---:|---:|---:|---:|---:|
| 59.55% (original) | 0.00% | −11.39 | −2.34 | 0.00% | 0.00% |
| 65.80% | 4.09% | −7.30 | −1.50 | 1.59% | 2.46% |
| 73.30% | 5.18% | −6.21 | −1.28 | 3.38% | 1.74% |
| 75.00% | 5.34% | −6.05 | −1.24 | 3.65% | 1.63% |

The final two columns explain the difference between the frozen paths. Their growth factors multiply to give growth in hourly pay. At 65.80% pay, the larger contribution comes from workers receiving a higher fraction of potential pay as they age. At 73.30% and 75.00%, human-capital growth makes the larger contribution. Each row uses its own previously estimated productivity and leisure preferences. Changing the solution mesh from 48 to 96 intervals moves each pay-growth prediction by less than 0.002 percentage points.

For an education comparison, the same age windows and survey rules give **7.07%** growth for men whose highest qualification is a bachelor's degree (EDUC=111). Their hourly pay rises from $32.14 to $34.41, with a growth SE of 8.23 percentage points. The bachelor's-minus-high-school growth difference is **−4.32 percentage points**, with a clustered SE of **9.56 points**. This cohort gives little evidence about the direction of the education gap. All four model paths are calibrated to high-school graduates.

Hourly pay divides equal-age mean real earnings by equal-age mean paid hours within each window. The two survey samples contain 2,454 and 1,477 person-years, respectively. The standard errors account jointly for earnings and hours in both windows and for repeat observations within households. The education contrast also accounts for households represented in both groups. The uncertainty comparison treats model parameters as fixed and uses household clustering as an approximation to the survey design.

Run from the repository root after the leisure-curvature search. The command verifies the frozen inputs and reproduces each fit before writing the survey and model results. [Full comparison table](../../output/calibration/late-hourly-pay/summary.csv)

```bash
LD_LIBRARY_PATH="$PWD/.devenv/profile/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python code/jax/late_hourly_pay.py
```

## Objective and numerical checks

The objective is the sum of the squared prediction-minus-target residuals for `earnings_growth` and `mean_hours`, each divided by its fixed scale before squaring. The former is measured in log points and the latter in shares of 5,840 annual waking hours. The holdout is `late_mean_hours` in the same hours unit. The shared evaluator applies the frozen Plan 2 measurement rules to the path with the highest accepted lifetime utility.

Plan 3 supports estimating both log parameters within 0.02 of (log 0.22, log 1). The bounds in levels are **[0.2156437081, 0.2244442948]** and **[0.9801986733, 1.0202013400]**. The other parameters take the Plan 3 benchmark values recorded in `settings.json`. Three distinct starts come from a 3 × 3 grid in log parameters. Bounded COBYQA refines each in coordinates rescaled to [−1, 1], with an initial trust radius of 0.5, final radius of 0.0002, at most 80 evaluations per start and an objective target of 1e−6. Set `--max-evals` to change the budget. COBYQA receives the monotone transform `log1p(objective)`, which places every finite objective below the failure penalty. Every reported objective and residual uses the original scale.

Each economic evaluation uses Hermite–Simpson collocation, variable-scaled SLSQP, the two Plan 3 standard guesses and distinct continuation guesses. The inner solver ranks fully checked paths by lifetime utility. The outer search caches exact parameter pairs and mesh within one run. It records solver failures with an empty objective and verifies each returned pair by solving again. A run with no verified feasible point exits with a diagnostic. `evaluations.jsonl` preserves the parameter pair, mesh, fitted moments, utility, optimizer status, reasons for rejection and competing candidates of each solve.

Before recovery, the absolute tolerances were fixed at **0.0005 in each log parameter, 0.0001 in growth and 0.00002 in hours**. At the Plan 3 center, distinct starts on the same path agreed within 0.0000024 in growth and 0.00000023 in hours. The recovery moment tolerances jointly span 0.0108 standardized distance units. Dividing by the weakest local scaled singular value of about 32 gives a log-parameter displacement of about 0.00034. The recovery test allows 0.0005. Generating parameters and held-out hours are used only for assessment.

The runner records bounds within 1e−5 log units, and treats a difference of at least 0.001 in either log parameter as material. It records distinct evaluated pairs with weighted distance within the recovery moment tolerance radius of the best. It refines the winner, numerically tied points and competitive outer finalists at 96 intervals, warm-starting each distinct coarse control profile and retaining both standard guesses. Potential rank reversals are screened using twice the weighted norm of Plan 3's mesh tolerances (0.01 growth, 0.005 hours). Mesh changes above either moment tolerance, one weighted distance unit, or 0.05 RMS in hours and training time on a quarterly grid are marked unresolved. A failed refinement or reversed ranking also receives that status. The report gives the observed ranges of eligible predictions, objectives and parameter pairs. Use `fit --intervals 96` with the same inputs and a new output directory for a fine-mesh search.

`settings.json` records the exact invocation, solver and outer settings, versions, input SHA-256 values, target scales and parameter domain. `result.json` gives the fresh winner, convergence status of each start, boundary flags, near-minima, and mesh comparisons. `moments.csv` gives target, prediction, raw and standardized residual and role on each checked mesh at the frozen pair.

## Synthetic evidence

The runs used Python 3.14.3, JAX and jaxlib 0.10.1 (CPU, 64-bit), SciPy 1.18.0, NumPy 2.5.1 and cyipopt 1.7.0. Both BLAS and OpenMP thread counts were one. Both estimates were interior. The six outer runs converged and their returned pairs passed fresh inner solves. Across 120 solve records for the same-mesh case and 119 for the finer-generated case, each selected path had the highest accepted utility. Independent repeat runs reproduced the estimates, objective values and residual tables exactly.

| Generation intervals | Outer start (productivity, leisure weight) | Recovered productivity | Recovered leisure weight | Verified objective | COBYQA stop |
|---:|---|---:|---:|---:|---|
| 48 | (0.220000, 0.980199) | 0.22129980 | 0.99399836 | 2.098e-08 | Target reached |
| 48 | (0.224444, 1.020201) | 0.22129970 | 0.99399784 | 1.616e-07 | Target reached |
| 48 | (0.220000, 1.000000) | 0.22129971 | 0.99399742 | 3.044e-08 | Target reached |
| 96 | (0.220000, 0.980199) | 0.22135738 | 0.99374090 | 1.269e-07 | Target reached |
| 96 | (0.224444, 1.020201) | 0.22135946 | 0.99376001 | 1.138e-06 | Trust radius |
| 96 | (0.220000, 1.000000) | 0.22135648 | 0.99373107 | 1.852e-08 | Target reached |

The generating parameters were (0.22130000, 0.99400000). Across all three same-mesh starts, the absolute log-parameter error stayed below 0.0000026. The best verified objective was **2.0983 × 10⁻⁸**. With 96-interval targets, the best 48-interval estimate was **(0.22135648, 0.99373107)**. Its log errors correspond to about **+0.0255% in productivity and −0.0271% in leisure weight**. This displacement measures the discretization bias in the recovered pair for this generating point.

The table uses the winner of each search. The 96-interval rows re-evaluate that same pair. Growth is in log points. Both hours moments are shares of the annual time endowment. The late-hours scale of 0.005 is used for reporting the frozen predictions.

| Generation intervals | Prediction intervals | Moment | Role | Target | Prediction | Raw residual | Standardized residual |
|---:|---:|---|---|---:|---:|---:|---:|
| 48 | 48 | `earnings_growth` | fit | 0.71305536 | 0.71305643 | +1.067e-06 | +0.0001067 |
| 48 | 48 | `mean_hours` | fit | 0.50469213 | 0.50469262 | +4.897e-07 | +9.793e-05 |
| 48 | 48 | `late_mean_hours` | holdout | 0.27428938 | 0.27429038 | +1.002e-06 | +0.0002004 |
| 48 | 96 | `earnings_growth` | fit | 0.71305536 | 0.71165315 | -0.001402 | -0.1402 |
| 48 | 96 | `mean_hours` | fit | 0.50469213 | 0.50474701 | +5.487e-05 | +0.01097 |
| 48 | 96 | `late_mean_hours` | holdout | 0.27428938 | 0.27430477 | +1.539e-05 | +0.003078 |
| 96 | 48 | `earnings_growth` | fit | 0.71165405 | 0.71165332 | -7.292e-07 | -7.292e-05 |
| 96 | 48 | `mean_hours` | fit | 0.50474658 | 0.50474715 | +5.746e-07 | +0.0001149 |
| 96 | 48 | `late_mean_hours` | holdout | 0.27430420 | 0.27444123 | +0.000137 | +0.02741 |
| 96 | 96 | `earnings_growth` | fit | 0.71165405 | 0.71008142 | -0.001573 | -0.1573 |
| 96 | 96 | `mean_hours` | fit | 0.50474658 | 0.50481301 | +6.643e-05 | +0.01329 |
| 96 | 96 | `late_mean_hours` | holdout | 0.27430420 | 0.27448264 | +0.0001784 | +0.03569 |

At the same-mesh winner, refinement raised the objective to 0.019782. At the cross-mesh winner it rose from 1.8523 × 10⁻⁸ to 0.024908. Both meshes selected a path progressing through schooling, on-the-job training, pure work and retirement. The RMS change in hours and training time was 0.001039 and 0.001045, respectively. The raw moment changes stayed inside Plan 3's mesh tolerances. Neither run found a materially distinct near-minimum by the stated search criterion.

The fast tests also exercised an all-failed grid, an objective with a partially infeasible domain, failed fresh verification and a material change on refinement. Changing only the held-out target left the fitted pair, objective, starts and evaluation history identical through the reporting step. In the same-mesh recovery, the frozen 48-interval late-hours error was **+0.00000100**. Fitting the finer-generated targets on 48 intervals increased that error to **+0.00013703**.

### Competing-path stress test

At leisure weight 1, the checked solver reaches both a short and a long working life near productivity 0.209. At 0.209 the short path wins by 0.328062 utility units on 48 intervals and 0.327694 on 96. On 48 intervals it predicts growth of −1.217881 and midlife hours of 0.070534. The competing long path predicts +0.955931 and 0.498211. Even though the long path is closer to the interior synthetic targets, the runner uses the utility winner.

| Productivity | 48-interval winner | Growth | Hours | 96-interval winner | Growth | Hours |
|---:|---|---:|---:|---|---:|---:|
| 0.209000 | Short | −1.217881 | 0.070534 | Short | −1.218963 | 0.070807 |
| 0.210000 | Short | −1.204279 | 0.073121 | Short | −1.204046 | 0.073399 |
| 0.210468 | Short | −1.197352 | 0.074422 | Long | +0.927647 | 0.499371 |
| 0.211000 | Long | +0.918598 | 0.500520 | Long | +0.918255 | 0.499790 |

At 0.210468 the utility advantage is 0.000216 on 48 intervals and 0.000173 for the other path on 96. Refinement moves the selected fitted vector by **+2.12500 log points and +0.42495 hours share**. Using Plan 3's absolute mesh tolerances, two distinct productivity values can give indistinguishable fits among these probes. On 48 intervals, 0.210 and 0.210468 differ by only 0.00693 in growth and 0.00130 in hours. On 96 intervals, 0.210468 and 0.211 differ by 0.00939 and 0.00042. These comparisons use selected paths only and concern the stress neighborhood outside the fitted domain.
