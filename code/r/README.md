# Blinder–Weiss empirical targets

The 1992–2026 national IPUMS CPS ASEC extract covers all 35 age cells in the cohort design. The builder writes the two calibration targets and the reserved hours target, along with their common measurement specification and the age cells used to estimate them. R and the `jq` executable suffice.

Run from the repository root with the survey extract:

```sh
Rscript code/r/build_targets.R data/cps_asec_1992_2026.csv.gz
```

Run the hand-computable example and its regression checks with:

```sh
Rscript code/r/build_targets.R --fixture
Rscript code/r/test_targets.R
```

The builder prints its output directory under `output/empirical-targets/<kind>/<spec_id>/<input_md5>/`. A fixture has its own directory, a `-fixture` specification ID and a marker in the input CSV. Only `empirical` runs supply data for calibration.

## Survey extract

Open the [Marimo ASEC notebook](request_asec.py) from the repository root.

```sh
uv run marimo edit code/r/request_asec.py
```

Set `IPUMS_API_KEY` in the repository root’s `.env` file. Click **Request or resume extract**. The notebook reads the years and variables from the frozen specification, saves the extract number for resuming, waits for completion, and downloads the verified CSV and DDI codebook into `data/`. [IPUMS API workflow](https://developer.ipums.org/docs/v2/workflows/create_extracts/microdata/)

Use the US Current Population Survey, Annual Social and Economic Supplement (Census Bureau and Bureau of Labor Statistics), harmonized by IPUMS CPS. Select **Cross-sectional → ASEC**, every survey year **1992–2026 inclusive**, in the national samples selector. Request rectangular person records in CSV format with numeric codes, standard IPUMS decimal scaling and nominal dollar variables. Keep the DDI with the original download for release provenance. The builder accepts the downloaded CSV or CSV.GZ, including extra default columns. The local filename in the command is arbitrary. [Sample selector](https://cps.ipums.org/cps-action/samples) · [IPUMS CPS citation](https://cps.ipums.org/cps/citation.shtml)

| Request these variables | Purpose |
|---|---|
| YEAR, SERIAL, PERNUM, CPSID, ASECFLAG, HFLAG | Interview year, unique person within survey, household links, ASEC membership, 2014 split sample |
| SEX, AGE, EDUC, ASECWT | Population membership, age at interview and ASEC person weight |
| WORKLY, CLASSWLY | Any work and class of the longest job in the prior year |
| INCWAGE, CPI99 | Annual employee earnings and multiplier to 1999 dollars |
| WKSWORK1, WKSWORK2, UHRSWORKLY | Exact weeks, bracketed weeks and usual weekly hours during the prior year |

Use the full person sample or restrict the extract to men aged 27–61 with EDUC=073. Keep all work statuses, zero earnings, missing values and both 2014 panels in the input. The builder selects the traditional 2014 panel (HFLAG=0). It validates the person key and records the raw work codes and counts for the selected cohort. [Educational attainment](https://cps.ipums.org/cps-action/variables/EDUC) · [2014 split sample and weights](https://cps.ipums.org/cps/three_eighths.shtml)

The original Stata script uses `data/us_profile.dta`, which is absent. Its PDFs summarize weighted **mean log** wages of full-time, full-year men. They cannot recover zeros, arithmetic earnings means or annual hours for the proposed population. The local 2000–2024 ACS wage extract lacks sex and education, and the local education extract lacks annual work hours. ASEC provides a common prior-calendar-year reference period for work, wages and hours. [Legacy script](../legacy/stata/us_profile.do) · [Legacy IPUMS USA earnings](https://usa.ipums.org/usa-action/variables/INCWAGE) · [Hours](https://usa.ipums.org/usa-action/variables/UHRSWORK) · [Weeks](https://usa.ipums.org/usa-action/variables/WKSWORK1)

## Frozen population and clock

The survey vintage starts in 1992, when CPS began asking about the highest qualification. The 35 survey years end in 2026. Covering interview ages 27 through 61 with a single annual cohort requires `1992 − 27 = 2026 − 61 = 1965`. This selection uses published survey coverage and the requested windows. The builder checks actual year-by-age support in the supplied extract before computing the contrasts. [ASEC sample coverage](https://cps.ipums.org/cps-action/samples) · [Measurement specification](measurement_spec.json)

Use `YEAR − AGE = 1965` as the birth-year proxy. Potential entry is 1983 at age 18. Model time starts at 16. Each interview reports outcomes for `YEAR − 1`, assigned to age `AGE − 1` and model year `AGE − 17`. Birthdays and work spells within the reference year are unobserved. This is a synthetic cohort of residents with the specified education at each interview. Real wage trends, business cycles, migration, mortality and changes in education or worker composition can affect the age profile. CPI-U removes price changes. [CPS age](https://cps.ipums.org/cps-action/variables/AGE) · [Prior-year work](https://cps.ipums.org/cps-action/variables/WORKLY)

| Component | Model years | Outcome ages | Outcome years | Survey years |
|---|---|---|---|---|
| Early earnings, fit | [10,15) | 26–30 | 1991–1995 | 1992–1996 |
| Later earnings, fit | [20,25) | 36–40 | 2001–2005 | 2002–2006 |
| Mean hours, fit | [20,40) | 36–55 | 2001–2020 | 2002–2021 |
| Late mean hours, holdout | [40,45) | 56–60 | 2021–2025 | 2022–2026 |

* The common population includes men with a high-school diploma or equivalent as their highest qualification (EDUC=073). Retain confirmed nonworkers with reported zero wages and wage/salary workers even when earnings are zero. From the 2019 ASEC, confirmed nonworkers fall outside the INCWAGE universe. The builder treats their explicit NIU code as a structural zero and counts these cases separately. Exclude longest-job self-employment, unpaid family work and unknown or other job classes from both measures. All-job hours can still include time in a secondary nonwage job. Paid on-the-job training counts toward work. Pure schooling without work contributes zero. [Class of longest job](https://cps.ipums.org/cps-action/variables/CLASSWLY)
* Multiply released pretax annual employee earnings by the interview record’s CPI99. Retain survey imputations and public-use topcodes, replacements and swaps. Match CPI99 to survey year because IPUMS has already aligned it with the income year. [Annual earnings](https://cps.ipums.org/cps-action/variables/INCWAGE) · [Price adjustment](https://cps.ipums.org/cps/cpi99.shtml)
* Multiply exact weeks by usual weekly hours. Where only a valid weeks bracket is available, use its midpoint and report both endpoint estimates. Workers with missing usual hours drop from both outcomes. Paid vacation and sick leave count toward weeks, and the public-use 99+ weekly hours value enters as 99. Normalize by **5,840 waking hours** (16 per day for 365 days), representing time available for work, learning and leisure. [Exact weeks](https://cps.ipums.org/cps-action/variables/WKSWORK1) · [Weeks brackets](https://cps.ipums.org/cps-action/variables/WKSWORK2) · [Usual weekly hours last year](https://cps.ipums.org/cps-action/variables/UHRSWORKLY)

## Outputs and uncertainty

* `targets.csv` has the unique key `(spec_id, moment_id)` and columns `spec_id,moment_id,role,value,se,unit,n`. The two fit IDs are `earnings_growth` and `mean_hours`. Reserve `late_mean_hours` for evaluation after fitting. The empirical spec ID is `bw-asec-entry1983-v1`.
* `measurement_spec.json` freezes the input kind, file fingerprint, survey, sample codes, clock, windows, units and formulas. The versioned definition is [measurement_spec.json](measurement_spec.json).
* `cells.csv` gives one row for **every** expected survey year and outcome age, including gaps. It records counts before and after exclusions, missing worker outcomes, genuine zeros, interval use, weight sums, household counts and arithmetic means on the common sample. `observed_codes.csv` gives annual frequencies of the observed work, class, weeks and hours codes before outcome exclusions.
* `windows.csv` records supported and expected ages, component counts, untransformed window means (1999 dollars or annual hours), signed contributions and hours-share sensitivity bounds. Each supported age contributes equally, irrespective of its cell size. Take logs only after averaging the earnings levels. Target `n` counts person-years across the moment's windows, including both earnings windows. An annual sample may re-interview a household.
* A missing required age, no complete paid-worker observations in a cell containing paid workers, or a nonpositive earnings window makes the affected estimate `NA`. The command writes the diagnostics and exits with an error for an unavailable target. Individual record exclusions remain visible. A cell containing only confirmed nonworkers can have a genuine zero mean.

The SE is a household-clustered Taylor approximation. In age cell `a`, each included person contributes `w_i (y_i − mean_a) / sum(w_a)`. Divide this by the number of ages and by the corresponding earnings window mean (for the log) or time endowment (for hours). Subtract the early earnings scores from the later scores, sum within CPSID across interviews, and take the square root of `G/(G−1) × sum(cluster_score²)` for the moment’s `G` households. This propagates both log terms and covariance from re-interviews. Missing or zero CPSID falls back to the year and household serial. Any component age with fewer than two clusters gives an unavailable SE (`NA`), even when its point estimate exists. Geographic PSU clustering, stratification and unlinked repeats remain sources of approximation. [ASEC person weights](https://cps.ipums.org/cps/sample_weights.shtml) · [Household links](https://cps.ipums.org/cps-action/variables/CPSID)

## Empirical estimates

IPUMS CPS extract #3 (`cps_asec_1992_2026.csv.gz`, MD5 `ced402afd41e7ff0e7314ccccbfd95b9`) contains 6,167,355 ASEC person records. After the demographic and 2014 panel restrictions, the 1965 cohort contains 14,122 person-years. The common outcome sample includes 10,733 wage/salary workers and 1,765 nonworkers. It excludes 1,617 self-employed and 7 unpaid family workers. Each survey year contributes 195–523 observations. All included paid workers reported exact weeks and valid hours and earnings.

| Moment | Role | Target | Household-clustered SE | Person-years |
|---|---|---:|---:|---:|
| Earnings growth (log points) | Fit | 0.177383 | 0.029149 | 4,227 |
| Midlife hours (time share) | Fit | 0.290458 | 0.002641 | 7,862 |
| Late hours (time share) | Holdout | 0.235801 | 0.007560 | 1,070 |

Equal-age mean earnings rise from 23,424.68 to 27,971.14 in 1999 dollars, a 19.4% increase. Mean annual paid hours are 1,696.28 in midlife and 1,377.08 in the held-out window. An independent calculation from the person records reproduced the counts, all three targets, and their SEs. The earnings and midlife hours samples overlap at model years 20–24.

## Fixture verification

These values are **synthetic test results**. Every requested age has two contributing people in the fixture. At model year 17, outside the target windows, the paid worker has a missing-hours code. The builder retains that coverage row and marks its means unavailable.

| Moment | Role | Value | Approx. SE | Person-years |
|---|---|---:|---:|---:|
| earnings_growth | fit | 0.762140 | 0.258210 | 20 |
| mean_hours | fit | 0.255180 | 0.020891 | 40 |
| late_mean_hours | holdout | 0.128425 | 0.021404 | 10 |

The early weighted age means are 50, 75, 75, 75 and 75. The five later means are 150 each, giving `log(150) − log(70) = 0.762140`. At model year 20, the paid worker has weight 3, 40 hours per week and a 40–47 weeks bracket. The nonworker has weight 1. This gives `3/4 × 40 × 43.5 = 1,305` annual hours. The other 19 ages average 1,500 hours each. Substituting the bracket endpoints moves the fitted share from **0.254281 to 0.256079** around the midpoint estimate of 0.255180. The holdout begins at model year 40 and averages 750 hours. [Fixture records](fixtures/asec_fixture.csv) · [Checks](test_targets.R)
