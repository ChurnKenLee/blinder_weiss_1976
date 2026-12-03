# Run from the repository root with the extract used to build the empirical target bundle.
source("code/r/build_targets.R")
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Usage: Rscript code/r/midlife_hours_change.R EXTRACT BUNDLE OUTPUT.csv")
extract <- args[1]
bundle <- args[2]
stopifnot(basename(normalizePath(bundle)) == unname(tools::md5sum(extract)))
spec <- file.path(bundle, "measurement_spec.json")
design <- spec_table(spec, "[.design + {spec_id}]")
columns <- spec_json(spec, ".source.columns[]")
brackets <- spec_table(spec, "[.hours.week_brackets[] | {lo: .[0], hi: .[1]}]")
cohort <- read_cohort(extract, design, columns, FALSE)
people <- measure_people(cohort$people, design, brackets)
cells <- age_cells(people, design, cohort$survey_n)
old <- read.csv(file.path(bundle, "cells.csv"))
stopifnot(identical(as.integer(cells$outcome_age), as.integer(old$outcome_age)),
          all(cells$status == "ok"), all(cells$n == old$n),
          max(abs(cells$hours - old$hours)) < 1e-8)
windows <- data.frame(moment_id = "midlife_hours_change", role = "fit", unit = "time_share",
                      component = c("ages36_45", "ages46_55"),
                      start = c(36, 46) - design$model_origin_age,
                      end = c(46, 56) - design$model_origin_age, coefficient = c(-1, 1))
target <- estimate_moment(windows, cells, people[people$included, ], design)$target
stopifnot(is.finite(target$value), is.finite(target$se), target$se > 0)
write.csv(data.frame(spec_id = design$spec_id, target), args[3], row.names = FALSE)
