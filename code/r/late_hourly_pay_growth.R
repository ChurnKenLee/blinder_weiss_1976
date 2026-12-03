# Run from the repository root using the extract and bundle from the frozen fits.
source("code/r/build_targets.R")
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript code/r/late_hourly_pay_growth.R EXTRACT BUNDLE")
extract <- args[1]
bundle <- args[2]
stopifnot(basename(normalizePath(bundle)) == unname(tools::md5sum(extract)))
spec <- file.path(bundle, "measurement_spec.json")
design <- spec_table(spec, "[.design + {spec_id}]")
brackets <- spec_table(spec, "[.hours.week_brackets[] | {lo: .[0], hi: .[1]}]")
cohort <- read_cohort(extract, design, spec_json(spec, ".source.columns[]"), FALSE,
                      education_codes = c(73L, 111L))
people <- measure_people(cohort$people, design, brackets)
pay_window <- function(people, cells, ages, sign) {
  cells <- cells[match(ages, cells$outcome_age), ]
  obs <- people[people$included & people$t %in% cells$model_year, ]
  j <- match(obs$t, cells$model_year)
  earnings <- mean(cells$earnings_1999)
  hours <- mean(cells$hours)
  stopifnot(all(cells$status == "ok"), all(cells$n_clusters >= 2), earnings > 0, hours > 0)
  # Linearize log(mean earnings / mean hours) jointly for each person.
  score <- sign * obs$ASECWT / (cells$weight_sum[j] * length(ages)) *
    ((obs$earnings - cells$earnings_1999[j]) / earnings - (obs$hours - cells$hours[j]) / hours)
  list(pay = earnings / hours, scores = data.frame(cluster = obs$cluster, score))
}

cluster_se <- function(scores) {
  clustered <- rowsum(scores$score, scores$cluster)
  g <- nrow(clustered)
  sqrt(g / (g - 1) * sum(clustered^2))
}

pay_growth <- function(education_code) {
  group <- people[people$EDUC == education_code, ]
  cells <- age_cells(group, design, cohort$survey_n)
  if (education_code == 73L) {
    old <- read.csv(file.path(bundle, "cells.csv"))
    stopifnot(identical(as.integer(old$outcome_age), as.integer(cells$outcome_age)),
              all(old$n == cells$n),
              max(abs(old$earnings_1999 - cells$earnings_1999)) < 1e-8,
              max(abs(old$hours - cells$hours)) < 1e-8)
  }
  early <- pay_window(group, cells, 48:51, -1)
  late <- pay_window(group, cells, 52:55, 1)
  ratio <- late$pay / early$pay
  scores <- rbind(early$scores, late$scores)
  scores$score <- 100 * ratio * scores$score
  se <- cluster_se(scores)
  stopifnot(is.finite(se), se > 0)
  row <- data.frame(education_code, early_pay_1999 = early$pay, late_pay_1999 = late$pay,
                    growth_pct = 100 * (ratio - 1), se_pp = se, n = nrow(scores),
                    households = length(unique(scores$cluster)))
  list(row = row, scores = scores)
}

hs <- pay_growth(73L)
ba <- pay_growth(111L)
# Shared households can contribute to both education groups.
gap_scores <- rbind(ba$scores, transform(hs$scores, score = -score))
ba$row$gap_se_pp <- cluster_se(gap_scores)
hs$row$gap_se_pp <- NA_real_
write.csv(rbind(hs$row, ba$row), row.names = FALSE)
