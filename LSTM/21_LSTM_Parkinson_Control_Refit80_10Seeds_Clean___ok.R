# ============================================================
# LSTM PARKINSON CONTROL FINAL REFIT ON 80% ACROSS 10 SEEDS
# ============================================================

Sys.setenv(
  RETICULATE_USE_UV = "0",
  PYTHONNOUSERSITE = "1",
  CUDA_VISIBLE_DEVICES = "-1",
  TF_DETERMINISTIC_OPS = "1",
  TF_CUDNN_DETERMINISTIC = "1",
  PYTHONHASHSEED = "123"
)

# Python environment can be supplied externally
python_path <- Sys.getenv(
  "RETICULATE_PYTHON",
  unset = ""
)

if (nzchar(python_path)) {
  Sys.setenv(
    RETICULATE_PYTHON = python_path
  )
}

library(reticulate)
library(writexl)
library(tensorflow)
library(keras)
library(xts)

py_config()

# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

project_dir <- normalizePath(
  getwd(),
  winslash = "/",
  mustWork = TRUE
)

out_dir <- file.path(
  project_dir,
  "results",
  "final_evaluation"
)

dir.create(
  out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

out_xlsx <- file.path(
  out_dir,
  "LSTM_Parkinson_Control_Refit80_10Seeds.xlsx"
)

tuning_train_fraction <- 0.60
tuning_validation_fraction <- 0.20
final_train_fraction <- 0.80
test_fraction <- 0.20

best_timesteps <- 10L
best_units <- 32L
best_dropout <- 0.1
best_learning_rate <- 0.001
best_batch_size <- 32L
best_epochs <- 30L

seed_values <- 123L:132L
n_seed_runs <- length(seed_values)

if (abs(final_train_fraction + test_fraction - 1) > 1e-8) {
  stop("The final training and test fractions must sum to 1.")
}

if (
  abs(
    tuning_train_fraction +
    tuning_validation_fraction -
    final_train_fraction
  ) > 1e-8
) {
  stop("The original training and validation fractions must sum to 0.80.")
}

if (n_seed_runs != 10L) {
  stop("Exactly 10 independent seeds are required.")
}

# ============================================================
# REPRODUCIBILITY
# ============================================================

np <- import("numpy")
py_random <- import("random")

set_all_seeds <- function(seed) {
  seed <- as.integer(seed)
  set.seed(seed)
  py_random$seed(seed)
  np$random$seed(seed)
  tf$keras$utils$set_random_seed(seed)
  tf$random$set_seed(seed)
}

try(tf$config$threading$set_inter_op_parallelism_threads(1L), silent = TRUE)
try(tf$config$threading$set_intra_op_parallelism_threads(1L), silent = TRUE)
try(tf$config$experimental$enable_op_determinism(), silent = TRUE)

# ============================================================
# METRICS
# ============================================================

calc_metrics_vol <- function(pred, true, eps = 1e-12) {
  pred <- as.numeric(pred)
  true <- as.numeric(true)
  
  if (length(pred) != length(true)) {
    stop("Prediction and target vectors must have the same length.")
  }
  
  if (any(!is.finite(pred)) || any(!is.finite(true))) {
    stop("Predictions and targets must contain only finite values.")
  }
  
  error <- pred - true
  relative_error <- error / pmax(abs(true), eps)
  
  data.frame(
    N = length(true),
    RMSE = sqrt(mean(error^2)),
    MAE = mean(abs(error)),
    MAPE = mean(abs(relative_error)) * 100,
    HMSE = mean(relative_error^2),
    HMAE = mean(abs(relative_error)),
    stringsAsFactors = FALSE
  )
}

summarize_metric <- function(values, prefix) {
  n <- length(values)
  mean_value <- mean(values)
  sd_value <- stats::sd(values)
  t_critical <- stats::qt(0.975, df = n - 1L)
  standard_error <- sd_value / sqrt(n)
  
  output <- c(
    mean_value,
    sd_value,
    mean_value - t_critical * standard_error,
    mean_value + t_critical * standard_error
  )
  
  names(output) <- paste0(
    prefix,
    c("_Mean", "_SD", "_CI95_Low", "_CI95_High")
  )
  
  output
}

# ============================================================
# DATA PREPARATION
# ============================================================

# >>> PARKINSON CONTROL CHANGE 1: align the third non-GARCH input >>>
extract_aligned_series <- function(rets, gk_vol, parkinson_vol) {
  returns <- as.numeric(rets)
  
  if (inherits(rets, c("xts", "zoo"))) {
    dates <- zoo::index(rets)
  } else {
    dates <- seq_along(returns)
  }
  
  if (inherits(gk_vol, c("xts", "zoo")) && inherits(rets, c("xts", "zoo"))) {
    volatility <- as.numeric(gk_vol[dates])
  } else {
    volatility <- as.numeric(gk_vol)
  }
  
  if (
    inherits(parkinson_vol, c("xts", "zoo")) &&
    inherits(rets, c("xts", "zoo"))
  ) {
    parkinson <- as.numeric(parkinson_vol[dates])
  } else {
    parkinson <- as.numeric(parkinson_vol)
  }
  
  if (
    length(returns) != length(volatility) ||
    length(returns) != length(parkinson)
  ) {
    stop(
      paste0(
        "rets, gk_vol, and parkinson_vol must have the same number ",
        "of aligned observations."
      )
    )
  }
  
  if (
    any(!is.finite(returns)) ||
    any(!is.finite(volatility)) ||
    any(!is.finite(parkinson))
  ) {
    stop(
      paste0(
        "rets, gk_vol, and parkinson_vol must contain only finite ",
        "values after alignment."
      )
    )
  }
  
  list(
    returns = returns,
    volatility = volatility,
    parkinson = parkinson,
    dates = dates
  )
}

make_final_split_indices <- function(
    n,
    timesteps,
    final_train_fraction
) {
  train_end <- floor(final_train_fraction * n)
  
  if (train_end <= timesteps) {
    stop("The final training subset is too short for the fixed sequence length.")
  }
  
  if (train_end >= n) {
    stop("The test subset must contain at least one observation.")
  }
  
  list(
    train_end = train_end,
    train_raw = seq_len(train_end),
    test_raw = seq.int(train_end + 1L, n),
    train_target = seq.int(timesteps + 1L, train_end),
    test_target = seq.int(train_end + 1L, n)
  )
}

# >>> PARKINSON CONTROL CHANGE 2: fit Parkinson scaling on training only >>>
scale_from_training <- function(
    returns,
    volatility,
    parkinson,
    train_end
) {
  train_idx <- seq_len(train_end)
  
  return_scale <- max(abs(returns[train_idx]), na.rm = TRUE)
  if (!is.finite(return_scale) || return_scale <= 0) {
    return_scale <- 1
  }
  
  vol_min <- min(volatility[train_idx], na.rm = TRUE)
  vol_max <- max(volatility[train_idx], na.rm = TRUE)
  vol_range <- vol_max - vol_min
  
  if (!is.finite(vol_range) || vol_range <= 0) {
    vol_range <- 1
  }
  
  parkinson_min <- min(parkinson[train_idx], na.rm = TRUE)
  parkinson_max <- max(parkinson[train_idx], na.rm = TRUE)
  parkinson_range <- parkinson_max - parkinson_min
  
  if (!is.finite(parkinson_range) || parkinson_range <= 0) {
    parkinson_range <- 1
  }
  
  list(
    returns_scaled = returns / return_scale,
    volatility_scaled = (volatility - vol_min) / vol_range,
    parkinson_scaled =
      (parkinson - parkinson_min) / parkinson_range,
    return_scale = return_scale,
    vol_min = vol_min,
    vol_max = vol_max,
    vol_range = vol_range,
    parkinson_min = parkinson_min,
    parkinson_max = parkinson_max,
    parkinson_range = parkinson_range
  )
}

# >>> PARKINSON CONTROL CHANGE 3: use three lagged input features >>>
make_lagged_dataset <- function(
    target_idx,
    timesteps,
    returns_scaled,
    volatility_scaled,
    parkinson_scaled
) {
  n_samples <- length(target_idx)
  n_features <- 3L
  
  x <- array(
    NA_real_,
    dim = c(n_samples, timesteps, n_features)
  )
  y <- as.numeric(volatility_scaled[target_idx])
  
  for (i in seq_along(target_idx)) {
    target_time <- target_idx[i]
    lag_idx <- seq.int(target_time - timesteps, target_time - 1L)
    
    x[i, , 1] <- returns_scaled[lag_idx]
    x[i, , 2] <- volatility_scaled[lag_idx]
    x[i, , 3] <- parkinson_scaled[lag_idx]
  }
  
  if (any(!is.finite(x)) || any(!is.finite(y))) {
    stop("Non-finite values were found in the lagged dataset.")
  }
  
  list(
    x = x,
    y = y,
    n_features = n_features,
    target_idx = target_idx
  )
}

# ============================================================
# MODEL
# ============================================================

build_lstm_model <- function(
    timesteps,
    n_features,
    units,
    dropout,
    learning_rate,
    seed
) {
  input <- layer_input(shape = c(timesteps, n_features))
  
  lstm_output <- layer_lstm(
    input,
    units = as.integer(units),
    activation = "relu"
  )
  
  dropout_output <- layer_dropout(
    lstm_output,
    rate = as.numeric(dropout),
    seed = as.integer(seed)
  )
  
  output <- layer_dense(dropout_output, units = 1L)
  model <- keras_model(inputs = input, outputs = output)
  
  compile(
    model,
    loss = "mse",
    optimizer = optimizer_adam(learning_rate = learning_rate),
    metrics = list("mae")
  )
  
  model
}

# ============================================================
# MAIN PIPELINE
# ============================================================

if (!exists("rets")) {
  stop("rets was not found. Run the data-preparation script first.")
}

if (!exists("gk_vol")) {
  stop("gk_vol was not found. Run the data-preparation script first.")
}

# >>> PARKINSON CONTROL CHANGE 4: calculate Parkinson volatility from High/Low >>>
if (!exists("GSPC")) {
  stop("GSPC was not found. Run the data-preparation script first.")
}

parkinson_var <- (
  log(quantmod::Hi(GSPC) / quantmod::Lo(GSPC))^2
) / (4 * log(2))
parkinson_vol <- sqrt(parkinson_var)
colnames(parkinson_vol) <- "Parkinson_Volatility"

series <- extract_aligned_series(rets, gk_vol, parkinson_vol)
n <- length(series$returns)

split <- make_final_split_indices(
  n = n,
  timesteps = best_timesteps,
  final_train_fraction = final_train_fraction
)

scale_info <- scale_from_training(
  returns = series$returns,
  volatility = series$volatility,
  parkinson = series$parkinson,
  train_end = split$train_end
)

train_data <- make_lagged_dataset(
  target_idx = split$train_target,
  timesteps = best_timesteps,
  returns_scaled = scale_info$returns_scaled,
  volatility_scaled = scale_info$volatility_scaled,
  parkinson_scaled = scale_info$parkinson_scaled
)

test_data <- make_lagged_dataset(
  target_idx = split$test_target,
  timesteps = best_timesteps,
  returns_scaled = scale_info$returns_scaled,
  volatility_scaled = scale_info$volatility_scaled,
  parkinson_scaled = scale_info$parkinson_scaled
)

x_train <- np$array(train_data$x, dtype = "float32")
y_train <- np$array(matrix(train_data$y, ncol = 1L), dtype = "float32")
x_test <- np$array(test_data$x, dtype = "float32")

true_test <- as.numeric(test_data$y) * scale_info$vol_range + scale_info$vol_min

metrics_list <- vector("list", n_seed_runs)
prediction_list <- vector("list", n_seed_runs)
parameter_count <- NA_integer_

pipeline_start <- Sys.time()

cat("\nLSTM Parkinson control final refit on 80% across 10 independent seeds\n")
cat(sprintf("Final training subset used for scaling: %d observations
", split$train_end))
cat(sprintf("Final training targets after lagging: %d observations
", length(split$train_target)))
cat(sprintf("Held-out test subset: %d observations

", length(split$test_raw)))

for (seed_index in seq_along(seed_values)) {
  seed <- as.integer(seed_values[seed_index])
  
  k_clear_session()
  gc()
  set_all_seeds(seed)
  
  model <- build_lstm_model(
    timesteps = best_timesteps,
    n_features = train_data$n_features,
    units = best_units,
    dropout = best_dropout,
    learning_rate = best_learning_rate,
    seed = seed
  )
  
  if (is.na(parameter_count)) {
    parameter_count <- as.integer(model$count_params())
  }
  
  elapsed <- system.time({
    history <- fit(
      model,
      x = x_train,
      y = y_train,
      epochs = best_epochs,
      batch_size = best_batch_size,
      verbose = 0,
      shuffle = FALSE
    )
  })
  
  pred_test_scaled <- as.numeric(predict(model, x_test, verbose = 0))
  pred_test <- pred_test_scaled * scale_info$vol_range + scale_info$vol_min
  
  metrics <- calc_metrics_vol(pred_test, true_test)
  final_training_loss <- tail(history$metrics$loss, 1L)
  
  metrics_list[[seed_index]] <- data.frame(
    Model = "LSTM Parkinson Control",
    Seed_Run = seed_index,
    Seed = seed,
    N = metrics$N,
    RMSE = metrics$RMSE,
    MAE = metrics$MAE,
    MAPE = metrics$MAPE,
    HMSE = metrics$HMSE,
    HMAE = metrics$HMAE,
    Final_Training_Loss = as.numeric(final_training_loss),
    Fit_Time_Sec = as.numeric(elapsed["elapsed"]),
    stringsAsFactors = FALSE
  )
  
  prediction_list[[seed_index]] <- pred_test
  
  cat(sprintf(
    paste0(
      "Run %02d/%02d | Seed %d | RMSE %.6f | MAE %.6f | ",
      "MAPE %.4f%% | Time %.2f sec\n"
    ),
    seed_index,
    n_seed_runs,
    seed,
    metrics$RMSE,
    metrics$MAE,
    metrics$MAPE,
    as.numeric(elapsed["elapsed"])
  ))
  
  rm(model, history, pred_test_scaled, pred_test)
  gc()
}

pipeline_time_sec <- as.numeric(
  difftime(Sys.time(), pipeline_start, units = "secs")
)

metrics_by_seed <- do.call(rbind, metrics_list)

summary_values <- c(
  summarize_metric(metrics_by_seed$RMSE, "RMSE"),
  summarize_metric(metrics_by_seed$MAE, "MAE"),
  summarize_metric(metrics_by_seed$MAPE, "MAPE"),
  summarize_metric(metrics_by_seed$HMSE, "HMSE"),
  summarize_metric(metrics_by_seed$HMAE, "HMAE")
)

metrics_summary <- data.frame(
  Model = "LSTM Parkinson Control",
  Seed_Runs = n_seed_runs,
  Test_Observations = length(true_test),
  as.list(summary_values),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

prediction_matrix <- do.call(cbind, prediction_list)
colnames(prediction_matrix) <- paste0("Pred_Seed_", seed_values)

predictions_df <- data.frame(
  Index = test_data$target_idx,
  Date = as.character(series$dates[test_data$target_idx]),
  True_Volatility = true_test,
  prediction_matrix,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

protocol_df <- data.frame(
  Item = c(
    "Model",
    "Evaluation_Stage",
    "Hyperparameter_Selection",
    "Seed_Values",
    "Tuning_Train_Fraction",
    "Tuning_Validation_Fraction",
    "Final_Train_Fraction",
    "Test_Fraction",
    "Validation_Merged_Into_Final_Training",
    "Scaling_Fit_Subset",
    "Test_Evaluation",
    "Prediction_Output",
    "Input_Features",
    "Timesteps",
    "Units",
    "Dropout",
    "Learning_Rate",
    "Batch_Size",
    "Epochs",
    "Optimizer",
    "Loss",
    "Shuffle",
    "Number_of_Parameters",
    "Total_Raw_Observations",
    "Final_Train_Raw_Observations",
    "Final_Train_Target_Observations",
    "Test_Raw_Observations",
    "Test_Target_Observations",
    "Final_Train_Start_Date",
    "Final_Train_End_Date",
    "Test_Start_Date",
    "Test_End_Date",
    "Return_Scale_From_Final_Training",
    "Volatility_Min_From_Final_Training",
    "Volatility_Max_From_Final_Training",
    "Parkinson_Min_From_Final_Training",
    "Parkinson_Max_From_Final_Training",
    "Confidence_Interval",
    "Total_Pipeline_Time_Sec",
    "Output_File"
  ),
  Value = c(
    "LSTM Parkinson Control",
    "Final out-of-sample evaluation after refitting on the first 80% of the sample",
    "Selected previously using the original 60% training and 20% validation subsets",
    paste(seed_values, collapse = ", "),
    as.character(tuning_train_fraction),
    as.character(tuning_validation_fraction),
    as.character(final_train_fraction),
    as.character(test_fraction),
    "TRUE",
    "Final 80% training block only",
    "Held-out final 20% test block only",
    "Linear output; negative forecasts retained without clipping or deletion",
    "Lagged returns, lagged GK volatility, and lagged Parkinson volatility",
    as.character(best_timesteps),
    as.character(best_units),
    as.character(best_dropout),
    as.character(best_learning_rate),
    as.character(best_batch_size),
    as.character(best_epochs),
    "Adam",
    "MSE",
    "FALSE",
    as.character(parameter_count),
    as.character(n),
    as.character(length(split$train_raw)),
    as.character(length(split$train_target)),
    as.character(length(split$test_raw)),
    as.character(length(split$test_target)),
    as.character(series$dates[min(split$train_raw)]),
    as.character(series$dates[max(split$train_raw)]),
    as.character(series$dates[min(split$test_raw)]),
    as.character(series$dates[max(split$test_raw)]),
    as.character(scale_info$return_scale),
    as.character(scale_info$vol_min),
    as.character(scale_info$vol_max),
    as.character(scale_info$parkinson_min),
    as.character(scale_info$parkinson_max),
    "Two-sided 95% Student t confidence interval across 10 seeds",
    as.character(pipeline_time_sec),
    "results/final_evaluation/LSTM_Parkinson_Control_Refit80_10Seeds.xlsx"
  ),
  stringsAsFactors = FALSE
)

write_xlsx(
  list(
    Test_Metrics_By_Seed = metrics_by_seed,
    Test_Summary_95CI = metrics_summary,
    Test_Predictions = predictions_df,
    Protocol = protocol_df
  ),
  path = out_xlsx
)

cat("\nFinal test summary across 10 seeds:\n")
print(metrics_summary)

cat("\nResults saved to:\n")
cat(normalizePath(out_xlsx, winslash = "/", mustWork = FALSE), "\n")
