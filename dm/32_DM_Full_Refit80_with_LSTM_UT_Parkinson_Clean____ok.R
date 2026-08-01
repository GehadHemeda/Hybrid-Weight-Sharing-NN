# ============================================================
# FULL PAIRWISE DIEBOLD-MARIANO TESTS USING forecast::dm.test
# FINAL REFIT ON THE FIRST 80% AND EVALUATION ON THE FINAL 20% TEST
# RAW P-VALUES, TWO-SIDED TESTS, NO MULTIPLE-TESTING ADJUSTMENT
# ============================================================

library(readxl)
library(writexl)
library(forecast)

# ============================================================
# USER SETTINGS
# ============================================================

# ============================================================
# USER SETTINGS AND PORTABLE INPUT PATHS
# ============================================================

project_dir <- normalizePath(
  getwd(),
  winslash = "/",
  mustWork = TRUE
)

results_root <- file.path(
  project_dir,
  "results"
)

final_evaluation_dir <- file.path(
  results_root,
  "final_evaluation"
)

forecast_inputs_dir <- file.path(
  results_root,
  "forecast_inputs"
)

output_dir <- file.path(
  results_root,
  "statistical_tests"
)

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# ============================================================
# EXACT INPUT FILES
# ============================================================

neural_model_files <- c(
  `LSTM` = file.path(
    final_evaluation_dir,
    "LSTM_Standalone_Refit80_10Seeds.xlsx"
  ),
  `LSTM-Parkinson` = file.path(
    final_evaluation_dir,
    "LSTM_Parkinson_Control_Refit80_10Seeds.xlsx"
  ),
  `LSTM-G` = file.path(
    final_evaluation_dir,
    "LSTM_G_Refit80_10Seeds.xlsx"
  ),
  `LSTM-BLG` = file.path(
    final_evaluation_dir,
    "LSTM_BLG_Refit80_10Seeds.xlsx"
  ),
  `UT` = file.path(
    final_evaluation_dir,
    "UT_Standalone_Refit80_10Seeds.xlsx"
  ),
  `UT-Parkinson` = file.path(
    final_evaluation_dir,
    "UT_Parkinson_Control_Refit80_10Seeds.xlsx"
  ),
  `UT-G` = file.path(
    final_evaluation_dir,
    "UT_G_Refit80_10Seeds.xlsx"
  ),
  `UT-BLG` = file.path(
    final_evaluation_dir,
    "UT_BLG_Refit80_10Seeds.xlsx"
  )
)

benchmark_file <- file.path(
  forecast_inputs_dir,
  "sigma_forecasts.xlsx"
)

prediction_sheet <- "Test_Predictions"
benchmark_sheet <- "Forecasts"

expected_seeds <- 123L:132L
expected_test_n <- 368L
forecast_horizon <- 1L
alpha <- 0.05
truth_tolerance <- 1e-12

model_order <- c(
  "GARCH",
  "BL-GARCH",
  "LSTM",
  "LSTM-Parkinson",
  "LSTM-G",
  "LSTM-BLG",
  "UT",
  "UT-Parkinson",
  "UT-G",
  "UT-BLG"
)

# ============================================================
# VERIFY INPUT FILES
# ============================================================

required_input_files <- c(
  unname(neural_model_files),
  benchmark_file
)

missing_input_files <- required_input_files[
  !file.exists(required_input_files)
]

if (length(missing_input_files) > 0L) {
  stop(
    paste0(
      "The following required input files were not found:\n",
      paste(missing_input_files, collapse = "\n")
    )
  )
}

prediction_columns <- paste0(
  "Pred_Seed_",
  expected_seeds
)


# ============================================================
# READ NEURAL MODEL PREDICTIONS
# ============================================================

read_neural_model <- function(file_path, model_name) {
  dat <- readxl::read_excel(
    path = file_path,
    sheet = prediction_sheet
  )
  
  required_columns <- c(
    "Index",
    "Date",
    "True_Volatility",
    prediction_columns
  )
  
  missing_columns <- setdiff(required_columns, names(dat))
  
  if (length(missing_columns) > 0L) {
    stop(
      sprintf(
        "%s is missing columns: %s",
        basename(file_path),
        paste(missing_columns, collapse = ", ")
      )
    )
  }
  
  dat <- dat[, required_columns]
  
  index <- as.integer(dat$Index)
  date <- as.character(dat$Date)
  true_volatility <- as.numeric(dat$True_Volatility)
  
  predictions <- as.matrix(dat[, prediction_columns])
  storage.mode(predictions) <- "double"
  
  if (nrow(dat) != expected_test_n) {
    stop(
      sprintf(
        "%s must contain exactly %d test observations.",
        basename(file_path),
        expected_test_n
      )
    )
  }
  
  if (
    any(!is.finite(index)) ||
    any(!is.finite(true_volatility)) ||
    any(!is.finite(predictions))
  ) {
    stop(
      sprintf(
        "Non-finite values were found in %s.",
        basename(file_path)
      )
    )
  }
  
  if (anyDuplicated(data.frame(index, date)) > 0L) {
    stop(
      sprintf(
        "Duplicate test observations were found in %s.",
        basename(file_path)
      )
    )
  }
  
  errors <- sweep(
    predictions,
    MARGIN = 1L,
    STATS = true_volatility,
    FUN = "-"
  )
  
  daily_absolute_loss <- rowMeans(abs(errors))
  daily_squared_loss <- rowMeans(errors^2)
  
  list(
    model = model_name,
    file = file_path,
    type = "Neural model",
    runs = length(expected_seeds),
    index = index,
    date = date,
    true_volatility = true_volatility,
    daily_absolute_loss = daily_absolute_loss,
    daily_squared_loss = daily_squared_loss,
    mean_mae = mean(daily_absolute_loss),
    mean_mse = mean(daily_squared_loss),
    rmse = sqrt(mean(daily_squared_loss))
  )
}

neural_data <- lapply(
  names(neural_model_files),
  function(model_name) {
    read_neural_model(
      file_path = neural_model_files[[model_name]],
      model_name = model_name
    )
  }
)

names(neural_data) <- names(neural_model_files)

# ============================================================
# ALIGN THE COMMON TEST SAMPLE
# ============================================================

reference <- neural_data[[1L]]

for (model_name in names(neural_data)) {
  current <- neural_data[[model_name]]
  
  if (
    !identical(current$index, reference$index) ||
    !identical(current$date, reference$date)
  ) {
    stop(
      sprintf(
        "Test dates or indices do not align for %s.",
        model_name
      )
    )
  }
  
  maximum_truth_difference <- max(
    abs(
      current$true_volatility -
        reference$true_volatility
    )
  )
  
  if (
    !is.finite(maximum_truth_difference) ||
    maximum_truth_difference > truth_tolerance
  ) {
    stop(
      sprintf(
        "True volatility values do not align for %s.",
        model_name
      )
    )
  }
}

# ============================================================
# READ GARCH BENCHMARK FORECASTS
# ============================================================

read_benchmark_models <- function(
    file_path,
    true_volatility,
    index,
    date
) {
  dat <- readxl::read_excel(
    path = file_path,
    sheet = benchmark_sheet
  )
  
  required_columns <- c("GARCH", "BG")
  missing_columns <- setdiff(required_columns, names(dat))
  
  if (length(missing_columns) > 0L) {
    stop(
      sprintf(
        "%s is missing columns: %s",
        basename(file_path),
        paste(missing_columns, collapse = ", ")
      )
    )
  }
  
  dat <- dat[, required_columns]
  
  if (nrow(dat) != length(true_volatility)) {
    stop(
      sprintf(
        paste0(
          "%s contains %d forecasts, but the neural test ",
          "sample contains %d observations."
        ),
        basename(file_path),
        nrow(dat),
        length(true_volatility)
      )
    )
  }
  
  garch_forecast <- as.numeric(dat$GARCH)
  blgarch_forecast <- as.numeric(dat$BG)
  
  if (
    any(!is.finite(garch_forecast)) ||
    any(!is.finite(blgarch_forecast))
  ) {
    stop(
      sprintf(
        "Non-finite benchmark forecasts were found in %s.",
        basename(file_path)
      )
    )
  }
  
  make_benchmark <- function(model_name, forecast) {
    error <- forecast - true_volatility
    
    list(
      model = model_name,
      file = file_path,
      type = "Econometric benchmark",
      runs = 1L,
      index = index,
      date = date,
      true_volatility = true_volatility,
      daily_absolute_loss = abs(error),
      daily_squared_loss = error^2,
      mean_mae = mean(abs(error)),
      mean_mse = mean(error^2),
      rmse = sqrt(mean(error^2))
    )
  }
  
  list(
    GARCH = make_benchmark(
      model_name = "GARCH",
      forecast = garch_forecast
    ),
    `BL-GARCH` = make_benchmark(
      model_name = "BL-GARCH",
      forecast = blgarch_forecast
    )
  )
}

benchmark_data <- read_benchmark_models(
  file_path = benchmark_file,
  true_volatility = reference$true_volatility,
  index = reference$index,
  date = reference$date
)

model_data <- c(
  benchmark_data,
  neural_data
)

missing_models <- setdiff(
  model_order,
  names(model_data)
)

if (length(missing_models) > 0L) {
  stop(
    paste0(
      "Missing models: ",
      paste(missing_models, collapse = ", ")
    )
  )
}

model_data <- model_data[model_order]

# ============================================================
# PAIRWISE DM TESTS USING forecast::dm.test
# ============================================================

run_pairwise_dm <- function(
    model_data,
    loss_type = c("MAE", "MSE")
) {
  loss_type <- match.arg(loss_type)
  
  model_pairs <- utils::combn(
    names(model_data),
    2L,
    simplify = FALSE
  )
  
  results <- do.call(
    rbind,
    lapply(
      model_pairs,
      function(pair) {
        model_a <- pair[1L]
        model_b <- pair[2L]
        
        if (loss_type == "MAE") {
          daily_loss_a <-
            model_data[[model_a]]$daily_absolute_loss
          daily_loss_b <-
            model_data[[model_b]]$daily_absolute_loss
          
          dm_input_a <- daily_loss_a
          dm_input_b <- daily_loss_b
          dm_power <- 1L
          loss_label <- "Absolute error"
        } else {
          daily_loss_a <-
            model_data[[model_a]]$daily_squared_loss
          daily_loss_b <-
            model_data[[model_b]]$daily_squared_loss
          
          dm_input_a <- sqrt(daily_loss_a)
          dm_input_b <- sqrt(daily_loss_b)
          dm_power <- 2L
          loss_label <- "Squared error"
        }
        
        dm_result <- tryCatch(
          forecast::dm.test(
            e1 = dm_input_a,
            e2 = dm_input_b,
            alternative = "two.sided",
            h = forecast_horizon,
            power = dm_power,
            varestimator = "acf"
          ),
          error = function(error_object) {
            stop(
              paste0(
                "forecast::dm.test failed for ",
                model_a,
                " versus ",
                model_b,
                " under ",
                loss_type,
                ": ",
                conditionMessage(error_object)
              )
            )
          }
        )
        
        mean_difference <- mean(
          daily_loss_a -
            daily_loss_b
        )
        
        lower_loss_model <- if (
          mean_difference < 0
        ) {
          model_a
        } else if (
          mean_difference > 0
        ) {
          model_b
        } else {
          "Tie"
        }
        
        p_value <- as.numeric(dm_result$p.value)
        statistic <- as.numeric(dm_result$statistic)
        significant <- (
          is.finite(p_value) &&
            p_value < alpha
        )
        
        data.frame(
          Loss_Function = loss_label,
          Model_A = model_a,
          Model_B = model_b,
          Mean_Loss_A = mean(daily_loss_a),
          Mean_Loss_B = mean(daily_loss_b),
          Mean_Loss_Difference_A_minus_B =
            mean_difference,
          Lower_Loss_Model = lower_loss_model,
          DM_Statistic = statistic,
          P_Value_Raw = p_value,
          Significant_5pct = significant,
          Alternative = "two.sided",
          Forecast_Horizon = forecast_horizon,
          DM_Power = dm_power,
          Variance_Estimator = "acf",
          Interpretation = if (significant) {
            paste0(
              "Significant difference; lower ",
              loss_label,
              " loss for ",
              lower_loss_model
            )
          } else {
            "No significant difference at the 5% level"
          },
          stringsAsFactors = FALSE
        )
      }
    )
  )
  
  rownames(results) <- NULL
  results
}

pairwise_mae <- run_pairwise_dm(
  model_data = model_data,
  loss_type = "MAE"
)

pairwise_mse <- run_pairwise_dm(
  model_data = model_data,
  loss_type = "MSE"
)

# ============================================================
# RESULT MATRICES
# ============================================================

make_pairwise_matrix <- function(
    pairwise_results,
    value_column,
    diagonal_value,
    antisymmetric = FALSE
) {
  output <- matrix(
    NA_real_,
    nrow = length(model_order),
    ncol = length(model_order),
    dimnames = list(model_order, model_order)
  )
  
  diag(output) <- diagonal_value
  
  for (row_index in seq_len(nrow(pairwise_results))) {
    model_a <- pairwise_results$Model_A[row_index]
    model_b <- pairwise_results$Model_B[row_index]
    value <- pairwise_results[[value_column]][row_index]
    
    output[model_a, model_b] <- value
    output[model_b, model_a] <- if (antisymmetric) {
      -value
    } else {
      value
    }
  }
  
  data.frame(
    Model = rownames(output),
    as.data.frame(
      output,
      stringsAsFactors = FALSE,
      check.names = FALSE
    ),
    row.names = NULL,
    check.names = FALSE
  )
}

round_numeric_matrix <- function(matrix_df, digits = 2L) {
  output <- matrix_df
  numeric_columns <- setdiff(names(output), "Model")
  
  output[numeric_columns] <- lapply(
    output[numeric_columns],
    round,
    digits = digits
  )
  
  output
}

mae_pvalue_matrix <- make_pairwise_matrix(
  pairwise_results = pairwise_mae,
  value_column = "P_Value_Raw",
  diagonal_value = 1,
  antisymmetric = FALSE
)

mae_statistic_matrix <- make_pairwise_matrix(
  pairwise_results = pairwise_mae,
  value_column = "DM_Statistic",
  diagonal_value = 0,
  antisymmetric = TRUE
)

mse_pvalue_matrix <- make_pairwise_matrix(
  pairwise_results = pairwise_mse,
  value_column = "P_Value_Raw",
  diagonal_value = 1,
  antisymmetric = FALSE
)

mse_statistic_matrix <- make_pairwise_matrix(
  pairwise_results = pairwise_mse,
  value_column = "DM_Statistic",
  diagonal_value = 0,
  antisymmetric = TRUE
)

# ============================================================
# MODEL SUMMARY
# ============================================================

model_summary <- do.call(
  rbind,
  lapply(
    model_order,
    function(model_name) {
      current <- model_data[[model_name]]
      
      data.frame(
        Model = model_name,
        Model_Type = current$type,
        Neural_Seed_Runs = current$runs,
        Test_Observations =
          length(current$daily_absolute_loss),
        Mean_MAE = current$mean_mae,
        Mean_MSE = current$mean_mse,
        RMSE = current$rmse,
        Source_File = basename(current$file),
        stringsAsFactors = FALSE
      )
    }
  )
)

rownames(model_summary) <- NULL

model_summary <- model_summary[
  order(model_summary$Mean_MAE),
  ,
  drop = FALSE
]

# ============================================================
# DAILY LOSSES FOR AUDIT
# ============================================================

daily_losses <- data.frame(
  Index = reference$index,
  Date = reference$date,
  True_Volatility = reference$true_volatility,
  stringsAsFactors = FALSE
)

for (model_name in model_order) {
  safe_name <- gsub("-", "_", model_name)
  
  daily_losses[[paste0(safe_name, "_AE")]] <-
    model_data[[model_name]]$daily_absolute_loss
  
  daily_losses[[paste0(safe_name, "_SE")]] <-
    model_data[[model_name]]$daily_squared_loss
}

# ============================================================
# PROTOCOL
# ============================================================

protocol <- data.frame(
  Item = c(
    "Analysis",
    "Training_Protocol",
    "Models",
    "Neural_Seed_Values",
    "Neural_Daily_AE",
    "Neural_Daily_SE",
    "Forecast_Averaging",
    "DM_Function",
    "MAE_DM_Input",
    "MAE_DM_Power",
    "MSE_DM_Input",
    "MSE_DM_Power",
    "Alternative",
    "Forecast_Horizon",
    "Variance_Estimator",
    "P_Value_Adjustment",
    "Significance_Level",
    "Test_Observations",
    "Benchmark_Alignment",
    "Reference_Test_File",
    "Benchmark_File"
  ),
  Value = c(
    "Full pairwise Diebold-Mariano comparison",
    "Final refit on the first 80% and evaluation on the final 20% test",
    paste(model_order, collapse = ", "),
    paste(expected_seeds, collapse = ", "),
    "Mean absolute forecast error across the 10 seeds at each test date",
    "Mean squared forecast error across the 10 seeds at each test date",
    "Forecasts are not averaged before losses are calculated",
    "forecast::dm.test",
    "Daily mean absolute loss",
    "1",
    "Square root of daily mean squared loss",
    "2",
    "two.sided",
    as.character(forecast_horizon),
    "acf",
    "None; raw p-values only",
    as.character(alpha),
    as.character(expected_test_n),
    paste(
      "GARCH and BL-GARCH forecasts are aligned by row order",
      "to the verified common test sample"
    ),
    basename(reference$file),
    basename(benchmark_file)
  ),
  stringsAsFactors = FALSE
)

# ============================================================
# EXPORT
# ============================================================

output_file <- file.path(
  output_dir,
  "DM_Full_Refit80_forecast_dm_test_RawP.xlsx"
)

writexl::write_xlsx(
  list(
    Model_Summary = model_summary,
    Pairwise_DM_MAE = pairwise_mae,
    MAE_PValue_Matrix = mae_pvalue_matrix,
    MAE_PValue_Rounded2 =
      round_numeric_matrix(mae_pvalue_matrix, 2L),
    MAE_DMStat_Matrix = mae_statistic_matrix,
    Pairwise_DM_MSE = pairwise_mse,
    MSE_PValue_Matrix = mse_pvalue_matrix,
    MSE_PValue_Rounded2 =
      round_numeric_matrix(mse_pvalue_matrix, 2L),
    MSE_DMStat_Matrix = mse_statistic_matrix,
    Daily_Losses = daily_losses,
    Protocol = protocol
  ),
  path = output_file
)

cat("\nFull pairwise DM analysis completed with forecast::dm.test.\n")
cat("Training protocol: Final refit on the first 80% and evaluation on the final 20% test\n")
cat("Neural losses were calculated per Seed and averaged by test date.\n")
cat("Forecasts were not averaged before loss calculation.\n")
cat("All tests are two-sided with h = 1 and raw p-values.\n")
# >>> PARKINSON CONTROLS CHANGE 3 >>>
cat("LSTM-Parkinson and UT-Parkinson controls are included in all pairwise comparisons.\n\n")
# <<< PARKINSON CONTROLS CHANGE 3 <<<

cat("Model summary:\n")
print(model_summary)

cat("\nSignificant absolute-error comparisons:\n")
print(
  pairwise_mae[
    pairwise_mae$Significant_5pct,
    ,
    drop = FALSE
  ]
)

cat("\nSignificant squared-error comparisons:\n")
print(
  pairwise_mse[
    pairwise_mse$Significant_5pct,
    ,
    drop = FALSE
  ]
)

cat("\nResults saved to:\n")
cat(
  normalizePath(
    output_file,
    winslash = "/",
    mustWork = FALSE
  ),
  "\n"
)
