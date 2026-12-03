# Run from the repository root with Rscript code/r/test_targets.R.
source("code/r/build_targets.R")
spec <- "code/r/measurement_spec.json"
fixture <- "code/r/fixtures/asec_fixture.csv"

check_fixture <- function() {
  tmp <- tempfile("asec-test-")
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE))
  run <- function(path) build_targets(spec, path, TRUE, tmp)
  original <- run(fixture)
  targets <- read.csv(file.path(original$path, "targets.csv"))
  cells <- read.csv(file.path(original$path, "cells.csv"))
  windows <- read.csv(file.path(original$path, "windows.csv"))
  equal <- function(a, b) isTRUE(all.equal(a, b, tolerance = 1e-12, check.attributes = FALSE))
  stopifnot(identical(names(targets), c("spec_id", "moment_id", "role", "value", "se", "unit", "n")),
            !anyDuplicated(targets[c("spec_id", "moment_id")]),
            all(endsWith(targets$spec_id, "-fixture")),
            identical(targets$moment_id, c("earnings_growth", "mean_hours", "late_mean_hours")),
            identical(targets$role, c("fit", "fit", "holdout")),
            identical(targets$unit, c("log_points", "time_share", "time_share")),
            identical(targets$n, c(20L, 40L, 10L)))

  # Reconstruct the contrast from the on-disk cells independently of the builder.
  early <- subset(cells, model_year >= 10 & model_year < 15)
  later <- subset(cells, model_year >= 20 & model_year < 25)
  stopifnot(equal(early$earnings_1999, c(50, 75, 75, 75, 75)),
            equal(later$earnings_1999, rep(150, 5)),
            equal(log(mean(later$earnings_1999)) - log(mean(early$earnings_1999)), targets$value[1]),
            equal(targets$value, c(log(150 / 70), (1305 + 19 * 1500) / (20 * 5840), 750 / 5840)),
            equal(windows$hours_share_lo[3], (1200 + 19 * 1500) / (20 * 5840)),
            equal(windows$hours_share_hi[3], (1410 + 19 * 1500) / (20 * 5840)),
            identical(windows$n_supported, c(5L, 5L, 20L, 5L)),
            all(cells$n_structural_wage_niu[cells$survey_year >= 2019] == 1),
            cells$status[cells$model_year == 17] == "no_complete_paid_workers",
            is.na(cells$hours[cells$model_year == 17]))
  age20 <- subset(cells, model_year == 20)
  stopifnot(age20$outcome_age == 36, age20$survey_year == 2002, age20$outcome_year == 2001,
            age20$n_self_employed == 1, age20$n_unpaid_family == 1, age20$n_zero_nonworkers == 1,
            age20$n_paid_missing_hours == 2, age20$n_interval == 1, age20$n == 2)
  # Independent household scores for the two logs. One wage-earner household
  # appears at ages t=20 and 21, so its two positive scores must be added first.
  a <- 25 / (5 * 70)
  b <- 18.75 / (5 * 70)
  d <- 37.5 / (5 * 150)
  squared_scores <- 2 * a^2 + 8 * b^2 + (2 * d)^2 + 8 * d^2
  stopifnot(equal(targets$se[1], sqrt(19 / 18 * squared_scores)))

  raw <- read.csv(fixture)
  variant <- function(x) {
    f <- tempfile(fileext = ".csv.gz", tmpdir = tmp)
    con <- gzfile(f, "wt")
    write.csv(x, con, row.names = FALSE)
    close(con)
    run(f)
  }
  late <- raw
  late$UHRSWORKLY[late$AGE >= 57 & late$WORKLY == 2] <- 10
  changed <- variant(late)$targets
  stopifnot(equal(targets[1:2, ], changed[1:2, ]), equal(targets$value[3] / 2, changed$value[3]))

  missing_hours <- raw
  missing_hours$UHRSWORKLY[missing_hours$YEAR == 2004] <- 999
  lost <- variant(missing_hours)
  stopifnot(lost$cells$status[lost$cells$survey_year == 2004] == "no_complete_paid_workers",
            all(is.na(lost$targets$value[1:2])), all(is.na(lost$targets$se[1:2])),
            equal(lost$targets[3, ], targets[3, ]))
  gap <- variant(subset(raw, YEAR != 1994))
  stopifnot(gap$cells$status[gap$cells$survey_year == 1994] == "survey_year_absent",
            is.na(gap$targets$value[1]), equal(gap$targets[2:3, ], targets[2:3, ]))
  singleton <- variant(subset(raw, !(YEAR == 2026 & WORKLY == 2)))
  stopifnot(is.na(singleton$targets$se[3]), is.finite(singleton$targets$value[3]))
  zeros <- raw
  zeros$INCWAGE[zeros$YEAR <= 1996 & zeros$INCWAGE < 99999998] <- 0
  stopifnot(is.na(variant(zeros)$targets$value[1]))
  skips <- raw
  skips$INCWAGE[skips$YEAR == 1993 & skips$WORKLY == 1] <- 99999999
  skips$INCWAGE[skips$YEAR == 2026 & skips$WORKLY == 1] <- NA
  skip_cells <- variant(skips)$cells
  stopifnot(all(skip_cells$n_zero_nonworkers[skip_cells$survey_year %in% c(1993, 2026)] == 0))
  excluded <- raw
  excluded$EDUC <- 125
  empty <- variant(excluded)
  stopifnot(all(empty$cells$status == "cohort_age_absent"),
            all(is.na(empty$targets$value)), all(empty$targets$n == 0))

  # A CSV with the fixture marker cannot enter the empirical command.
  stopifnot(inherits(try(build_targets(spec, fixture, FALSE, tmp), silent = TRUE), "try-error"),
            inherits(try(variant(rbind(raw, raw[1, ])), silent = TRUE), "try-error"),
            inherits(try(variant(subset(raw, select = -WKSWORK1)), silent = TRUE), "try-error"))
}

check_fixture()
message("Empirical-target fixture checks passed")
