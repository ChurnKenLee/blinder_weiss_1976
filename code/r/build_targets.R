# Run from the repository root. Requires base R and jq.
spec_json <- function(path, expr, args = character()) {
  result <- system2("jq", c("-r", args, shQuote(expr), shQuote(path)), stdout = TRUE)
  if (!is.null(attr(result, "status"))) stop("Could not read measurement specification")
  result
}

spec_table <- function(path, expr) {
  # Read an array of JSON records with scalar fields as one small table.
  to_tsv <- " | (.[0] | keys_unsorted) as $k | $k, (.[] | [.[$k[]]]) | @tsv"
  read.delim(text = spec_json(path, paste0(expr, to_tsv)), check.names = FALSE)
}

read_cohort <- function(input, design, columns, fixture, education_codes = 73L) {
  con <- if (endsWith(input, ".gz")) gzfile(input, "rt") else file(input, "rt")
  on.exit(close(con))
  header <- toupper(names(read.csv(text = readLines(con, 1L), check.names = FALSE)))
  if (anyDuplicated(header)) stop("Duplicate column names in extract")
  missing <- setdiff(columns, header)
  if (length(missing)) stop("Missing extract columns: ", paste(missing, collapse = ", "))
  if (fixture != ("FIXTURE_ONLY" %in% header)) stop("Fixture input requires --fixture")

  classes <- ifelse(header %in% columns, "numeric", "NULL")
  years <- seq(design$first_survey_year, design$last_survey_year)
  survey_n <- integer(length(years))
  pieces <- list()
  repeat {
    lines <- readLines(con, n = 50000L)
    if (!length(lines)) break
    x <- read.csv(text = lines, header = FALSE, col.names = header, colClasses = classes,
                  na.strings = c("", "NA"), fill = FALSE)
    x <- x[x$ASECFLAG %in% 1 & x$YEAR %in% years, , drop = FALSE]
    survey_n <- survey_n + tabulate(match(x$YEAR, years), nbins = length(years))
    keep <- (x$YEAR - x$AGE) %in% design$birth_year_proxy &
      x$SEX %in% 1 & x$EDUC %in% education_codes & (x$YEAR != 2014 | x$HFLAG %in% 0)
    pieces[[length(pieces) + 1L]] <- x[keep, , drop = FALSE]
  }
  if (!length(pieces)) stop("Extract has no person records")
  people <- do.call(rbind, pieces)
  keys <- people[c("YEAR", "SERIAL", "PERNUM")]
  if (anyNA(keys) || anyDuplicated(keys)) stop("Missing or duplicate ASEC person-year key")
  list(people = people, survey_n = survey_n)
}

measure_people <- function(x, design, brackets) {
  x$t <- x$AGE - design$outcome_year_lag - design$model_origin_age
  x$positive_weight <- is.finite(x$ASECWT) & x$ASECWT > 0
  x$paid <- x$WORKLY %in% 2 & x$CLASSWLY %in% c(22, 25, 27, 28)
  x$no_work <- x$WORKLY %in% 1
  # From the 2019 ASEC onward a confirmed nonworker is outside the wage universe.
  no_wages <- x$INCWAGE %in% 0 | (x$YEAR >= 2019 & x$INCWAGE %in% 99999999)
  zero <- x$no_work & no_wages & x$CLASSWLY %in% c(0, NA) &
    x$WKSWORK1 %in% c(0, NA) & x$WKSWORK2 %in% c(0, NA) &
    x$UHRSWORKLY %in% c(0, 999, NA)

  # IPUMS CSV has already applied implied decimals. A fixed-width CPI99 such
  # as 1223 instead of 1.223 would invalidate all dollar means.
  cpi <- x$CPI99[is.finite(x$CPI99)]
  if (any(cpi > 2)) stop("Expected CPI99 in decimal multiplier units")
  factors_by_year <- split(x$CPI99, x$YEAR)
  if (any(vapply(factors_by_year, function(v) length(unique(v[is.finite(v) & v > 0])) > 1L,
                 logical(1)))) stop("Multiple CPI99 multipliers in one ASEC year")
  valid_wage <- is.finite(x$INCWAGE) & x$INCWAGE >= 0 & x$INCWAGE < 99999998 &
    is.finite(x$CPI99) & x$CPI99 > 0
  x$earnings <- ifelse(zero, 0, ifelse(x$paid & valid_wage, x$INCWAGE * x$CPI99, NA_real_))

  exact <- x$WKSWORK1 %in% 1:52
  has_bin <- x$WKSWORK2 %in% seq_len(nrow(brackets))
  lo <- brackets$lo[match(x$WKSWORK2, seq_len(nrow(brackets)))]
  hi <- brackets$hi[match(x$WKSWORK2, seq_len(nrow(brackets)))]
  agree <- x$WKSWORK2 %in% c(0, NA) | (has_bin & x$WKSWORK1 >= lo & x$WKSWORK1 <= hi)
  use_exact <- exact & agree
  x$use_bin <- x$paid & x$WKSWORK1 %in% c(0, NA) & has_bin
  valid_hours <- x$paid & x$UHRSWORKLY %in% 1:99
  weeks_lo <- ifelse(use_exact, x$WKSWORK1, ifelse(x$use_bin, lo, NA_real_))
  weeks_hi <- ifelse(use_exact, x$WKSWORK1, ifelse(x$use_bin, hi, NA_real_))
  x$hours_lo <- ifelse(zero, 0, ifelse(valid_hours, weeks_lo * x$UHRSWORKLY, NA_real_))
  x$hours_hi <- ifelse(zero, 0, ifelse(valid_hours, weeks_hi * x$UHRSWORKLY, NA_real_))
  x$hours <- (x$hours_lo + x$hours_hi) / 2
  x$included <- x$positive_weight & is.finite(x$earnings) & is.finite(x$hours)
  x$cluster <- ifelse(is.finite(x$CPSID) & x$CPSID > 0,
                      sprintf("linked-%.0f", x$CPSID), paste(x$YEAR, x$SERIAL, sep = "-"))
  x
}

age_cells <- function(people, design, survey_n) {
  years <- seq(design$first_survey_year, design$last_survey_year)
  cells <- lapply(seq_along(years), function(i) {
    year <- years[i]
    x <- people[people$YEAR == year, , drop = FALSE]
    obs <- x[x$included, , drop = FALSE]
    paid <- x$paid & x$positive_weight
    status <- if (!survey_n[i]) "survey_year_absent" else if (!nrow(x)) "cohort_age_absent" else
      if (any(paid) && !any(obs$paid)) "no_complete_paid_workers" else
      if (!nrow(obs)) "no_complete_records" else "ok"
    means <- vapply(obs[c("earnings", "hours", "hours_lo", "hours_hi")], function(y) {
      if (status == "ok") weighted.mean(y, obs$ASECWT) else NA_real_
    }, numeric(1))
    age <- year - design$birth_year_proxy
    data.frame(survey_year = year, outcome_year = year - design$outcome_year_lag,
               interview_age = age, outcome_age = age - design$outcome_year_lag,
               model_year = age - design$outcome_year_lag - design$model_origin_age,
               status = status, survey_rows_in_extract = survey_n[i], n_hs_men = nrow(x),
               n_self_employed = sum(x$WORKLY %in% 2 & x$CLASSWLY %in% c(10, 13, 14)),
               n_unpaid_family = sum(x$WORKLY %in% 2 & x$CLASSWLY %in% 29),
               n_invalid_weight = sum(!x$positive_weight), n_paid = sum(paid),
               n_paid_missing_hours = sum(paid & !is.finite(x$hours)),
               n_paid_missing_earnings = sum(paid & !is.finite(x$earnings)),
               n_reported_nonworkers = sum(x$no_work), n_zero_nonworkers = sum(obs$no_work),
               n_structural_wage_niu = sum(obs$no_work & obs$INCWAGE %in% 99999999),
               n = nrow(obs), n_interval = sum(obs$use_bin), n_clusters = length(unique(obs$cluster)),
               weight_sum = sum(obs$ASECWT), earnings_1999 = unname(means["earnings"]),
               hours = unname(means["hours"]), hours_lo = unname(means["hours_lo"]),
               hours_hi = unname(means["hours_hi"]))
  })
  do.call(rbind, cells)
}

estimate_window <- function(window, cells, obs, endowment) {
  years <- seq.int(window$start, window$end - 1L)
  ages <- cells[match(years, cells$model_year), ]
  supported <- ages$status %in% "ok"
  earnings <- window$moment_id == "earnings_growth"
  age_mean <- if (earnings) ages$earnings_1999 else ages$hours
  level <- mean(age_mean)
  usable <- all(supported) && is.finite(level) && (!earnings || level > 0)
  scale <- if (earnings) level else endowment
  value <- NA_real_
  influence <- data.frame(cluster = character(), score = numeric())
  if (usable) {
    value <- if (earnings) log(level) else level / endowment
    people <- obs[obs$t %in% years, ]
    j <- match(people$t, years)
    y <- if (earnings) people$earnings else people$hours
    # Linearize each weighted ratio, its equal-age average and the log, in order.
    score <- people$ASECWT / ages$weight_sum[j] * (y - age_mean[j]) *
      window$coefficient / (length(years) * scale)
    influence <- data.frame(cluster = people$cluster, score = score)
  }
  component <- data.frame(
    window, n_supported = sum(supported), n_expected = length(years),
    n = sum(ages$n[supported]), level = level, signed_value = window$coefficient * value,
    hours_share_lo = if (earnings) NA_real_ else mean(ages$hours_lo) / endowment,
    hours_share_hi = if (earnings) NA_real_ else mean(ages$hours_hi) / endowment,
    se_supported = usable && all(ages$n_clusters >= 2)
  )
  list(component = component, influence = influence)
}

estimate_moment <- function(windows, cells, obs, design) {
  parts <- lapply(seq_len(nrow(windows)), function(i) {
    estimate_window(windows[i, ], cells, obs, design$annual_endowment_hours)
  })
  components <- do.call(rbind, lapply(parts, "[[", "component"))
  se <- NA_real_
  if (all(components$se_supported)) {
    influence <- do.call(rbind, lapply(parts, "[[", "influence"))
    by_household <- rowsum(influence$score, influence$cluster, reorder = FALSE)
    g <- nrow(by_household)
    se <- sqrt(g / (g - 1) * sum(by_household^2))
  }
  target <- data.frame(windows[1, c("moment_id", "role")],
                       value = sum(components$signed_value), se = se,
                       unit = windows$unit[1], n = sum(components$n))
  list(target = target, components = components)
}

build_targets <- function(spec_path, input, fixture, output_root) {
  design <- spec_table(spec_path, "[.design + {spec_id}]")
  windows <- spec_table(spec_path, ".windows")
  columns <- spec_json(spec_path, ".source.columns[]")
  brackets <- spec_table(spec_path, "[.hours.week_brackets[] | {lo: .[0], hi: .[1]}]")
  id <- if (fixture) paste0(design$spec_id, "-fixture") else design$spec_id
  kind <- if (fixture) "fixture" else "empirical"
  if (!file.exists(input)) stop("Extract does not exist: ", input, ". See code/r/README.md.")
  fingerprint <- unname(tools::md5sum(input))
  extract <- read_cohort(input, design, columns, fixture)
  people <- measure_people(extract$people, design, brackets)
  cells <- age_cells(people, design, extract$survey_n)
  included <- people[people$included, , drop = FALSE]
  moments <- lapply(unique(windows$moment_id), function(m) {
    estimate_moment(windows[windows$moment_id == m, ], cells, included, design)
  })
  collect <- function(field) do.call(rbind, lapply(moments, "[[", field))
  targets <- data.frame(spec_id = id, collect("target"))
  components <- data.frame(spec_id = id, collect("components"))
  code_counts <- lapply(c("WORKLY", "CLASSWLY", "WKSWORK1", "WKSWORK2", "UHRSWORKLY"), function(k) {
    counts <- as.data.frame(table(survey_year = people$YEAR, code = people[[k]], useNA = "always"),
                            responseName = "n", stringsAsFactors = FALSE)
    data.frame(variable = rep(k, sum(counts$n > 0)), counts[counts$n > 0, ])
  })

  # Isolate different extracts and fixtures. Publish complete files on rebuild.
  out <- file.path(output_root, kind, id, fingerprint)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  stage <- tempfile("build-", tmpdir = out)
  if (!dir.create(stage)) stop("Cannot create output directory: ", out)
  on.exit(unlink(stage, recursive = TRUE))
  write.csv(data.frame(spec_id = id, cells), file.path(stage, "cells.csv"), row.names = FALSE)
  write.csv(components, file.path(stage, "windows.csv"), row.names = FALSE)
  write.csv(do.call(rbind, code_counts), file.path(stage, "observed_codes.csv"), row.names = FALSE)
  spec <- spec_json(spec_path,
    ".spec_id = $id | .data_kind = $kind | .input_file = $input | .input_md5 = $md5 |
     if $kind == \"fixture\" then .input_description = \"Hand-created test records using the survey schema\" else . end",
    c("--arg", "id", shQuote(id), "--arg", "kind", shQuote(kind),
      "--arg", "input", shQuote(basename(input)), "--arg", "md5", shQuote(fingerprint)))
  writeLines(spec, file.path(stage, "measurement_spec.json"))
  write.csv(targets, file.path(stage, "targets.csv"), row.names = FALSE)
  files <- c("cells.csv", "windows.csv", "observed_codes.csv", "measurement_spec.json", "targets.csv")
  if (!all(file.rename(file.path(stage, files), file.path(out, files)))) stop("Cannot publish ", out)
  list(path = out, targets = targets, cells = cells, components = components)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 1L) stop("Usage: Rscript code/r/build_targets.R --fixture | EXTRACT.csv[.gz]")
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  here <- dirname(normalizePath(script))
  fixture <- identical(args, "--fixture")
  input <- if (fixture) file.path(here, "fixtures", "asec_fixture.csv") else args[1]
  result <- build_targets(file.path(here, "measurement_spec.json"), input, fixture,
                          file.path(dirname(dirname(here)), "output", "empirical-targets"))
  message(if (fixture) "TEST FIXTURE ONLY. " else "Survey estimates. ", result$path)
  print(result$targets, row.names = FALSE)
  if (anyNA(result$targets$value)) stop("Unavailable moment. Inspect cells.csv and windows.csv.")
}
