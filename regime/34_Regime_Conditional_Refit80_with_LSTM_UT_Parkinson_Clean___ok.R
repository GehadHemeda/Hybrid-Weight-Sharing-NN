# ============================================================
# EX POST TEST-WINDOW REGIME-CONDITIONAL EVALUATION FOR ALL 10 MODELS
# 10 INDEPENDENT SEEDS FOR EACH NEURAL / HYBRID MODEL
# REFIT80: FINAL REFIT ON TRAINING PLUS VALIDATION
# Minimum regime-conditional robustness check requested by the reviewer
# ============================================================
#
# What this script does:
# 1. Reads the eight neural-model workbooks from Test_Predictions.
# 2. Keeps the 10 independent runs, Seeds 123 to 132.
# 3. Uses the common held-out test window of 368 observations.
# 4. Defines calm and volatile regimes ex post using the median
#    realized volatility within the common held-out test window.
# 5. Calculates each metric separately for every Seed.
# 6. Reports the mean, SD, and 95% CI across the 10 runs.
# 7. Reports GARCH and BL-GARCH as deterministic point estimates.
#
# IMPORTANT:
# Metrics are calculated for every Seed first and then summarized.
# Forecasts are NOT averaged before calculating the metrics.
# ============================================================

# ------------------------------------------------------------
# 0) Required packages
# ------------------------------------------------------------
required_packages <- c("readxl", "dplyr", "tidyr", "writexl")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_packages) > 0L) {
  stop(
    paste0(
      "Install the following packages first: ",
      paste(missing_packages, collapse = ", "),
      "\nRun: install.packages(c(",
      paste(sprintf("\"%s\"", missing_packages), collapse = ", "),
      "))"
    )
  )
}

suppressPackageStartupMessages({
  library(readxl)
  library(dplyr)
  library(tidyr)
  library(writexl)
})

# ------------------------------------------------------------
# 1) USER CONTROL: portable folders and fixed file names
# ------------------------------------------------------------

project_dir <- normalizePath(
  getwd(),
  winslash = "/",
  mustWork = TRUE
)

results_root <- file.path(
  project_dir,
  "results"
)

dir_path <- results_root

output_dir <- file.path(
  results_root,
  "regime_analysis"
)

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# ------------------------------------------------------------
# Fixed input file names
# ------------------------------------------------------------

neural_files <- c(
  LSTM = file.path(
    "final_evaluation",
    "LSTM_Standalone_Refit80_10Seeds.xlsx"
  ),
  
  LSTM_Parkinson = file.path(
    "final_evaluation",
    "LSTM_Parkinson_Control_Refit80_10Seeds.xlsx"
  ),
  
  LSTM_G = file.path(
    "final_evaluation",
    "LSTM_G_Refit80_10Seeds.xlsx"
  ),
  
  LSTM_BG = file.path(
    "final_evaluation",
    "LSTM_BLG_Refit80_10Seeds.xlsx"
  ),
  
  UT = file.path(
    "final_evaluation",
    "UT_Standalone_Refit80_10Seeds.xlsx"
  ),
  
  UT_Parkinson = file.path(
    "final_evaluation",
    "UT_Parkinson_Control_Refit80_10Seeds.xlsx"
  ),
  
  UT_G = file.path(
    "final_evaluation",
    "UT_G_Refit80_10Seeds.xlsx"
  ),
  
  UT_BG = file.path(
    "final_evaluation",
    "UT_BLG_Refit80_10Seeds.xlsx"
  )
)

classical_file <- file.path(
  "forecast_inputs",
  "sigma_forecasts.xlsx"
)

classical_sheet <- "Forecasts"

expected_seeds <- 123L:132L
expected_test_n <- 368L
truth_tolerance <- 1e-12

prediction_columns <- paste0(
  "Pred_Seed_",
  expected_seeds
)

model_order <- c(
  "GARCH",
  "BL_GARCH",
  "LSTM",
  "LSTM_Parkinson",
  "LSTM_G",
  "LSTM_BG",
  "UT",
  "UT_Parkinson",
  "UT_G",
  "UT_BG"
)

segment_order <- c(
  "Overall_Test",
  "Calm_Test",
  "Volatile_Test"
)

metric_order <- c(
  "RMSE",
  "MAE",
  "MAPE",
  "HMSE",
  "HMAE"
)

out_xlsx <- file.path(
  output_dir,
  "Regime_Conditional_Refit80_10Seeds_Median.xlsx"
)
# ------------------------------------------------------------
# 2) Basic file checks
# ------------------------------------------------------------
all_required_files <- c(unname(neural_files), classical_file)
missing_files <- all_required_files[
  !file.exists(file.path(dir_path, all_required_files))
]

if (length(missing_files) > 0L) {
  stop(
    paste0(
      "The following files were not found in dir_path:\n",
      paste(missing_files, collapse = "\n")
    )
  )
}

# ------------------------------------------------------------
# 3) Helper for Excel dates
# ------------------------------------------------------------
parse_excel_date <- function(x) {
  if (inherits(x, "Date")) {
    return(as.Date(x))
  }
  
  if (inherits(x, c("POSIXct", "POSIXt"))) {
    return(as.Date(x))
  }
  
  if (is.numeric(x)) {
    return(as.Date(x, origin = "1899-12-30"))
  }
  
  as.Date(as.character(x))
}

# ------------------------------------------------------------
# 4) Read and validate one neural-model workbook
# ------------------------------------------------------------
read_neural_predictions <- function(file_name, model_label) {
  
  file_path <- file.path(dir_path, file_name)
  required_sheet <- "Test_Predictions"
  
  if (!(required_sheet %in% readxl::excel_sheets(file_path))) {
    stop(
      sprintf(
        "Sheet '%s' is missing from %s.",
        required_sheet,
        file_name
      )
    )
  }
  
  dat_wide <- readxl::read_excel(
    file_path,
    sheet = required_sheet
  )
  
  required_columns <- c(
    "Index",
    "Date",
    "True_Volatility",
    prediction_columns
  )
  
  missing_columns <- setdiff(required_columns, names(dat_wide))
  
  if (length(missing_columns) > 0L) {
    stop(
      sprintf(
        "%s is missing required columns: %s",
        file_name,
        paste(missing_columns, collapse = ", ")
      )
    )
  }
  
  if (nrow(dat_wide) != expected_test_n) {
    stop(
      sprintf(
        "%s must contain exactly %d test observations.",
        file_name,
        expected_test_n
      )
    )
  }
  
  dat <- dat_wide %>%
    dplyr::transmute(
      idx = as.integer(Index),
      date = parse_excel_date(Date),
      realized = as.numeric(True_Volatility),
      dplyr::across(
        dplyr::all_of(prediction_columns),
        as.numeric
      )
    ) %>%
    tidyr::pivot_longer(
      cols = dplyr::all_of(prediction_columns),
      names_to = "Seed_Column",
      values_to = "prediction"
    ) %>%
    dplyr::mutate(
      Model = model_label,
      seed = as.integer(
        sub("Pred_Seed_", "", Seed_Column)
      )
    ) %>%
    dplyr::select(
      Model,
      seed,
      idx,
      date,
      realized,
      prediction
    ) %>%
    dplyr::arrange(seed, idx)
  
  if (any(is.na(dat$date))) {
    stop(sprintf("Invalid dates were found in %s.", file_name))
  }
  
  if (any(!is.finite(dat$idx))) {
    stop(sprintf("Non-finite Index values were found in %s.", file_name))
  }
  
  if (any(!is.finite(dat$realized))) {
    stop(sprintf("Non-finite True_Volatility values were found in %s.", file_name))
  }
  
  if (any(!is.finite(dat$prediction))) {
    stop(sprintf("Non-finite predictions were found in %s.", file_name))
  }
  
  if (any(dat$realized <= 0)) {
    stop(sprintf("Non-positive True_Volatility values were found in %s.", file_name))
  }
  
  # Raw finite forecasts are retained exactly as produced.
  # Negative neural forecasts are not clipped or removed.
  
  if (anyDuplicated(dat[c("seed", "idx", "date")]) > 0L) {
    stop(sprintf("Duplicate Seed-date rows were found in %s.", file_name))
  }
  
  observed_seeds <- sort(unique(dat$seed))
  
  if (!identical(observed_seeds, expected_seeds)) {
    stop(
      sprintf(
        paste0(
          "%s does not contain exactly Seeds 123 to 132.\n",
          "Observed Seeds: %s"
        ),
        file_name,
        paste(observed_seeds, collapse = ", ")
      )
    )
  }
  
  seed_counts <- dat %>%
    dplyr::count(seed, name = "n_test")
  
  if (
    nrow(seed_counts) != length(expected_seeds) ||
    any(seed_counts$n_test != expected_test_n)
  ) {
    stop(
      sprintf(
        "%s must contain %d test observations for every Seed.",
        file_name,
        expected_test_n
      )
    )
  }
  
  dat
}

# ------------------------------------------------------------
# 5) Read all eight neural / hybrid models
# ------------------------------------------------------------
cat("\nReading eight 10-Seed neural-model workbooks...\n")

neural_raw_list <- lapply(
  names(neural_files),
  function(model_label) {
    read_neural_predictions(
      file_name  = neural_files[[model_label]],
      model_label = model_label
    )
  }
)

names(neural_raw_list) <- names(neural_files)

# ------------------------------------------------------------
# 6) Create and verify the common 368-date test reference
# ------------------------------------------------------------
reference_test <- neural_raw_list[[1L]] %>%
  dplyr::filter(seed == expected_seeds[1L]) %>%
  dplyr::select(idx, date, realized) %>%
  dplyr::arrange(idx)

if (nrow(reference_test) != expected_test_n) {
  stop("The reference test sample does not contain exactly 368 observations.")
}

for (model_label in names(neural_raw_list)) {
  
  dat_model <- neural_raw_list[[model_label]]
  
  for (current_seed in expected_seeds) {
    
    dat_seed <- dat_model %>%
      dplyr::filter(seed == current_seed) %>%
      dplyr::arrange(idx)
    
    if (!identical(dat_seed$idx, reference_test$idx)) {
      stop(
        sprintf(
          "idx does not align for model %s, Seed %d.",
          model_label,
          current_seed
        )
      )
    }
    
    if (!identical(dat_seed$date, reference_test$date)) {
      stop(
        sprintf(
          "Dates do not align for model %s, Seed %d.",
          model_label,
          current_seed
        )
      )
    }
    
    maximum_truth_difference <- max(
      abs(dat_seed$realized - reference_test$realized)
    )
    
    if (
      !is.finite(maximum_truth_difference) ||
      maximum_truth_difference > truth_tolerance
    ) {
      stop(
        sprintf(
          "true_vol does not align for model %s, Seed %d.",
          model_label,
          current_seed
        )
      )
    }
  }
}

# ------------------------------------------------------------
# 7) Read GARCH and BL-GARCH forecasts
# ------------------------------------------------------------
cat("Reading GARCH and BL-GARCH forecasts...\n")

if (!(classical_sheet %in% readxl::excel_sheets(
  file.path(dir_path, classical_file)
))) {
  stop(
    sprintf(
      "Sheet '%s' is missing from %s.",
      classical_sheet,
      classical_file
    )
  )
}

classical_raw <- readxl::read_excel(
  file.path(dir_path, classical_file),
  sheet = classical_sheet
)

required_classical_columns <- c("GARCH", "BG")
missing_classical_columns <- setdiff(
  required_classical_columns,
  names(classical_raw)
)

if (length(missing_classical_columns) > 0L) {
  stop(
    paste0(
      "The classical workbook is missing columns: ",
      paste(missing_classical_columns, collapse = ", ")
    )
  )
}

if (nrow(classical_raw) != expected_test_n) {
  stop(
    sprintf(
      "%s contains %d rows instead of %d.",
      classical_file,
      nrow(classical_raw),
      expected_test_n
    )
  )
}

pred_garch <- as.numeric(classical_raw$GARCH)
pred_bg    <- as.numeric(classical_raw$BG)

if (any(!is.finite(pred_garch)) || any(!is.finite(pred_bg))) {
  stop("Non-finite GARCH or BL-GARCH forecasts were detected.")
}

# The classical workbook has no date column, so its verified 368 rows
# are aligned to the common test dates by row order.
classical_long <- dplyr::bind_rows(
  reference_test %>%
    dplyr::transmute(
      Model      = "GARCH",
      seed       = NA_integer_,
      idx,
      date,
      realized,
      prediction = pred_garch
    ),
  
  reference_test %>%
    dplyr::transmute(
      Model      = "BL_GARCH",
      seed       = NA_integer_,
      idx,
      date,
      realized,
      prediction = pred_bg
    )
)

# ------------------------------------------------------------
# 8) Define calm and volatile regimes in the held-out test window
# ------------------------------------------------------------
# Ex post reviewer-facing regime-conditional robustness check.
# Calm_Test: realized volatility at or below the test-window median.
# Volatile_Test: realized volatility above the test-window median.
# The regime labels are created only after forecasts have been generated.
regime_cutoff <- stats::median(reference_test$realized, na.rm = TRUE)

regime_reference <- reference_test %>%
  dplyr::mutate(
    Regime = dplyr::if_else(
      realized <= regime_cutoff,
      "Calm_Test",
      "Volatile_Test"
    ),
    Regime = factor(
      Regime,
      levels = c("Calm_Test", "Volatile_Test")
    )
  )

regime_summary <- regime_reference %>%
  dplyr::group_by(Regime) %>%
  dplyr::summarise(
    N_obs           = dplyr::n(),
    Start_Date      = min(date),
    End_Date        = max(date),
    Mean_Realized   = mean(realized),
    Median_Realized = stats::median(realized),
    Min_Realized    = min(realized),
    Max_Realized    = max(realized),
    .groups         = "drop"
  )

# Identify contiguous runs only for transparent reporting.
regime_blocks <- regime_reference %>%
  dplyr::mutate(
    Regime_Run_ID = 1L + cumsum(
      as.character(Regime) !=
        dplyr::lag(
          as.character(Regime),
          default = dplyr::first(as.character(Regime))
        )
    )
  ) %>%
  dplyr::group_by(Regime, Regime_Run_ID) %>%
  dplyr::summarise(
    Start_Date    = min(date),
    End_Date      = max(date),
    N_obs         = dplyr::n(),
    Mean_Realized = mean(realized),
    .groups       = "drop"
  ) %>%
  dplyr::arrange(Start_Date)

regime_definition <- data.frame(
  Item = c(
    "Analysis type",
    "Training protocol",
    "Evaluation sample",
    "Regime variable",
    "Regime rule",
    "Median cutoff",
    "Classification timing",
    "Effect on estimation or tuning",
    "Test start date",
    "Test end date",
    "Common test observations",
    "Neural-model runs",
    "Metric aggregation",
    "Negative neural forecasts"
  ),
  Value = c(
    "Ex post regime-conditional forecast evaluation",
    "After hyperparameter selection, models were refitted from scratch on the combined first 80% training-plus-validation sample. Evaluation uses the final untouched 20% test subset.",
    "Common held-out final 20% test observations only",
    "Realized volatility",
    "Calm_Test: realized <= median; Volatile_Test: realized > median",
    format(regime_cutoff, digits = 12),
    "After all forecasts were generated",
    "None; the regime labels do not affect scaling, hyperparameter selection, training, or forecasts",
    as.character(min(reference_test$date)),
    as.character(max(reference_test$date)),
    as.character(nrow(reference_test)),
    "10 independent runs, Seeds 123 to 132",
    paste0(
      "Metrics are calculated separately for every Seed and then ",
      "summarized using mean, sample SD, and a 95% t confidence interval."
    ),
    "Retained if finite; no clipping or deletion"
  ),
  stringsAsFactors = FALSE
)


cat(
  "Common held-out test window:",
  as.character(min(reference_test$date)),
  "to",
  as.character(max(reference_test$date)),
  "\n"
)
cat("Common test observations:", nrow(reference_test), "\n")
cat("Median realized-volatility cutoff:", regime_cutoff, "\n")

# ------------------------------------------------------------
# 9) Combine predictions and attach regime labels
# ------------------------------------------------------------
neural_long <- dplyr::bind_rows(neural_raw_list) %>%
  dplyr::select(
    Model, seed, idx, date, realized, prediction
  )

all_predictions_long <- dplyr::bind_rows(
  classical_long,
  neural_long
) %>%
  dplyr::left_join(
    regime_reference %>%
      dplyr::select(idx, date, Regime),
    by = c("idx", "date")
  ) %>%
  dplyr::mutate(
    Model = factor(Model, levels = model_order)
  ) %>%
  dplyr::arrange(Model, seed, idx) %>%
  dplyr::mutate(
    Model = as.character(Model)
  )

if (any(is.na(all_predictions_long$Regime))) {
  stop("At least one prediction row could not be assigned to a regime.")
}

# Overall sample plus the two regime-conditional samples.
prediction_segments <- dplyr::bind_rows(
  all_predictions_long %>%
    dplyr::mutate(Segment = "Overall_Test"),
  
  all_predictions_long %>%
    dplyr::mutate(Segment = as.character(Regime))
) %>%
  dplyr::mutate(
    Segment = factor(Segment, levels = segment_order)
  )

# ------------------------------------------------------------
# 10) Calculate metrics separately for every Seed
# ------------------------------------------------------------
cat("Calculating overall and regime-specific metrics...\n")

metrics_by_seed <- prediction_segments %>%
  dplyr::mutate(
    error   = realized - prediction,
    sq_err  = error^2,
    abs_err = abs(error),
    ape     = abs(error / realized) * 100,
    hse     = (error / realized)^2,
    hae     = abs(error / realized)
  ) %>%
  dplyr::group_by(Segment, Model, seed) %>%
  dplyr::summarise(
    N_obs           = dplyr::n(),
    Start_Date      = min(date),
    End_Date        = max(date),
    Mean_Realized   = mean(realized),
    Median_Realized = stats::median(realized),
    RMSE             = sqrt(mean(sq_err)),
    MAE              = mean(abs_err),
    MAPE             = mean(ape),
    HMSE             = mean(hse),
    HMAE             = mean(hae),
    .groups          = "drop"
  ) %>%
  dplyr::mutate(
    Segment = as.character(Segment),
    Run_Type = dplyr::if_else(
      is.na(seed),
      "Deterministic classical model",
      "Independent neural Seed"
    )
  ) %>%
  dplyr::arrange(
    factor(Segment, levels = segment_order),
    factor(Model, levels = model_order),
    seed
  )

# ------------------------------------------------------------
# 11) Mean, SD, and 95% CI across independent Seeds
# ------------------------------------------------------------
metrics_summary_long <- metrics_by_seed %>%
  tidyr::pivot_longer(
    cols = dplyr::all_of(metric_order),
    names_to = "Metric",
    values_to = "Value"
  ) %>%
  dplyr::group_by(Segment, Model, Metric) %>%
  dplyr::summarise(
    N_obs      = dplyr::first(N_obs),
    Start_Date = min(Start_Date),
    End_Date   = max(End_Date),
    N_Runs     = dplyr::n(),
    Mean       = mean(Value),
    SD         = if (dplyr::n() > 1L) stats::sd(Value) else NA_real_,
    .groups    = "drop"
  ) %>%
  dplyr::mutate(
    SE = dplyr::if_else(
      N_Runs > 1L,
      SD / sqrt(N_Runs),
      NA_real_
    ),
    
    # >>> MODIFIED: calculate t-value only when N_Runs > 1
    T_Critical_95 = vapply(
      N_Runs,
      function(n_run) {
        if (n_run > 1L) {
          stats::qt(
            0.975,
            df = n_run - 1L
          )
        } else {
          NA_real_
        }
      },
      numeric(1)
    ),
    
    CI_Lower_95 = dplyr::if_else(
      N_Runs > 1L,
      Mean - T_Critical_95 * SE,
      NA_real_
    ),
    
    CI_Upper_95 = dplyr::if_else(
      N_Runs > 1L,
      Mean + T_Critical_95 * SE,
      NA_real_
    )
  ) %>%
  dplyr::mutate(
    Segment = factor(Segment, levels = segment_order),
    Model   = factor(Model, levels = model_order),
    Metric  = factor(Metric, levels = metric_order)
  ) %>%
  dplyr::arrange(Segment, Metric, Mean) %>%
  dplyr::mutate(
    Segment = as.character(Segment),
    Model   = as.character(Model),
    Metric  = as.character(Metric)
  )

# ------------------------------------------------------------
# 12) Ranking within each evaluation segment
# ------------------------------------------------------------
metric_ranks_long <- metrics_summary_long %>%
  dplyr::group_by(Segment, Metric) %>%
  dplyr::mutate(
    Rank = rank(Mean, ties.method = "min", na.last = "keep")
  ) %>%
  dplyr::ungroup() %>%
  dplyr::arrange(
    factor(Segment, levels = segment_order),
    factor(Metric, levels = metric_order),
    Rank,
    factor(Model, levels = model_order)
  )

average_rank <- metric_ranks_long %>%
  dplyr::group_by(Segment, Model) %>%
  dplyr::summarise(
    Average_Rank = mean(Rank, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  dplyr::group_by(Segment) %>%
  dplyr::mutate(
    Overall_Rank = rank(Average_Rank, ties.method = "min")
  ) %>%
  dplyr::ungroup()

# ------------------------------------------------------------
# 13) Wide numerical table and formatted paper table
# ------------------------------------------------------------
metrics_summary_wide <- metrics_summary_long %>%
  dplyr::select(
    Segment, Model, Metric, N_obs, N_Runs,
    Mean, SD, CI_Lower_95, CI_Upper_95
  ) %>%
  tidyr::pivot_wider(
    id_cols = c(Segment, Model, N_obs, N_Runs),
    names_from = Metric,
    values_from = c(Mean, SD, CI_Lower_95, CI_Upper_95),
    names_glue = "{Metric}_{.value}"
  ) %>%
  dplyr::left_join(average_rank, by = c("Segment", "Model")) %>%
  dplyr::arrange(
    factor(Segment, levels = segment_order),
    Overall_Rank,
    factor(Model, levels = model_order)
  )

format_metric <- function(mean_value, sd_value, digits = 6L) {
  if (is.finite(sd_value)) {
    sprintf(
      paste0("%.", digits, "f +/- %.", digits, "f"),
      mean_value,
      sd_value
    )
  } else {
    sprintf(paste0("%.", digits, "f"), mean_value)
  }
}

format_ci <- function(lower_value, upper_value, digits = 6L) {
  if (is.finite(lower_value) && is.finite(upper_value)) {
    sprintf(
      paste0("[%.", digits, "f, %.", digits, "f]"),
      lower_value,
      upper_value
    )
  } else {
    "Not applicable"
  }
}

paper_regime_table <- metrics_summary_wide %>%
  dplyr::mutate(
    RMSE_Mean_SD = mapply(format_metric, RMSE_Mean, RMSE_SD),
    RMSE_95CI = mapply(format_ci, RMSE_CI_Lower_95, RMSE_CI_Upper_95),
    
    MAE_Mean_SD = mapply(format_metric, MAE_Mean, MAE_SD),
    MAE_95CI = mapply(format_ci, MAE_CI_Lower_95, MAE_CI_Upper_95),
    
    MAPE_Mean_SD = mapply(
      format_metric,
      MAPE_Mean,
      MAPE_SD,
      MoreArgs = list(digits = 4L)
    ),
    MAPE_95CI = mapply(
      format_ci,
      MAPE_CI_Lower_95,
      MAPE_CI_Upper_95,
      MoreArgs = list(digits = 4L)
    ),
    
    HMSE_Mean_SD = mapply(format_metric, HMSE_Mean, HMSE_SD),
    HMSE_95CI = mapply(format_ci, HMSE_CI_Lower_95, HMSE_CI_Upper_95),
    
    HMAE_Mean_SD = mapply(format_metric, HMAE_Mean, HMAE_SD),
    HMAE_95CI = mapply(format_ci, HMAE_CI_Lower_95, HMAE_CI_Upper_95)
  ) %>%
  dplyr::select(
    Segment,
    Model,
    N_obs,
    N_Runs,
    RMSE_Mean_SD,
    RMSE_95CI,
    MAE_Mean_SD,
    MAE_95CI,
    MAPE_Mean_SD,
    MAPE_95CI,
    HMSE_Mean_SD,
    HMSE_95CI,
    HMAE_Mean_SD,
    HMAE_95CI,
    Average_Rank,
    Overall_Rank
  )

# ------------------------------------------------------------
# 14) Save results
# ------------------------------------------------------------
# Main reviewer-facing sheet: Paper_Regime_Table
writexl::write_xlsx(
  list(
    Paper_Regime_Table   = paper_regime_table,
    Metrics_Summary_95CI = metrics_summary_wide,
    Metrics_By_Seed      = metrics_by_seed,
    Metric_Ranks         = metric_ranks_long,
    Regime_Definition    = regime_definition,
    Regime_Summary       = regime_summary,
    Regime_Blocks        = regime_blocks,
    Regime_Assignment    = regime_reference
  ),
  path = out_xlsx
)

cat("\n====================================================\n")
cat("Regime-conditional test evaluation completed successfully.\n")
cat("Training protocol: REFIT80: FINAL REFIT ON TRAINING PLUS VALIDATION\n")
cat("The analysis used the common 368-observation held-out test window.\n")
cat("Neural metrics were calculated per Seed, then summarized across 10 runs.\n")
cat("Use sheet: Paper_Regime_Table for the reviewer-facing results.\n")
# >>> PARKINSON CONTROLS CHANGE 5 >>>
cat("LSTM-Parkinson and UT-Parkinson are included in all regime tables.\n")
# <<< PARKINSON CONTROLS CHANGE 5 <<<
cat("Saved to:\n")
cat(normalizePath(out_xlsx, winslash = "/", mustWork = FALSE), "\n")
cat("====================================================\n")
