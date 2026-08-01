Sys.setenv(
  RETICULATE_USE_UV = "0",
  RETICULATE_USE_MANAGED_VENV = "no",
  PYTHONNOUSERSITE = "1",
  CUDA_VISIBLE_DEVICES = "-1",
  PYTHONHASHSEED = "123"
)

Sys.unsetenv("VIRTUAL_ENV")

# ============================================================
# PORTABLE PROJECT PATHS
# ============================================================

project_dir <- normalizePath(
  getwd(),
  winslash = "/",
  mustWork = TRUE
)

# Use RETICULATE_PYTHON when supplied.
# Otherwise, use the existing local PyCharm environment.
local_python_path <- file.path(
  Sys.getenv("USERPROFILE"),
  "PycharmProjects",
  "PythonProject",
  ".venv",
  "Scripts",
  "python.exe"
)

python_path <- Sys.getenv(
  "RETICULATE_PYTHON",
  unset = local_python_path
)

ut_python_file <- Sys.getenv(
  "UT_PYTHON_FILE",
  unset = file.path(
    project_dir,
    "UT",
    "ut_learnedDepth_convCausal_10Seeds.py"
  )
)

library(reticulate)
library(writexl)

if (!file.exists(python_path)) {
  stop(
    paste0(
      "Python executable was not found: ",
      python_path,
      ". Set RETICULATE_PYTHON to a valid Python environment."
    )
  )
}

use_python(
  python_path,
  required = TRUE
)

py_config()

if (!py_module_available("torch")) {
  stop(
    paste0(
      "PyTorch is not available in the selected Python environment: ",
      python_path
    )
  )
}

if (!file.exists(ut_python_file)) {
  stop(
    paste0(
      "The Universal Transformer Python file was not found: ",
      ut_python_file
    )
  )
}

source_python(ut_python_file)

required_python_functions <- c(
  "run_r_interface_model_seeded",
  "get_ut_num_params"
)

missing_python_functions <- required_python_functions[
  !vapply(
    required_python_functions,
    exists,
    logical(1),
    inherits = TRUE
  )
]

if (length(missing_python_functions) > 0L) {
  stop(
    paste0(
      "Missing Python wrapper functions: ",
      paste(missing_python_functions, collapse = ", ")
    )
  )
}
# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

results_root <- file.path(
  project_dir,
  "results"
)
out_dir <- file.path(
  results_root,
  "final_evaluation"
)

dir.create(
  out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

out_xlsx <- file.path(
  out_dir,
  "UT_BLG_Final60_10Seeds.xlsx"
)

train_fraction <- 0.60
validation_fraction <- 0.20
test_fraction <- 0.20

best_timesteps <- 10L
best_hidden_size <- 32L
best_n_heads <- 8L
best_dropout <- 0.1
best_max_steps <- 4L
best_batch_size <- 32L
best_learning_rate <- 0.001
best_epochs <- 30L

seed_values <- 123L:132L
n_seed_runs <- length(seed_values)

if (
  abs(
    train_fraction +
    validation_fraction +
    test_fraction -
    1
  ) > 1e-8
) {
  stop("The train, validation, and test fractions must sum to 1.")
}

if (best_hidden_size %% best_n_heads != 0L) {
  stop("best_hidden_size must be divisible by best_n_heads.")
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
}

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
# DATA ALIGNMENT AND SPLIT
# ============================================================

extract_base_series <- function(rets, gk_vol) {
  returns <- as.numeric(rets)
  
  if (inherits(rets, c("xts", "zoo"))) {
    dates <- zoo::index(rets)
  } else {
    dates <- seq_along(returns)
  }
  
  if (
    inherits(gk_vol, c("xts", "zoo")) &&
    inherits(rets, c("xts", "zoo"))
  ) {
    volatility <- as.numeric(gk_vol[dates])
  } else {
    volatility <- as.numeric(gk_vol)
  }
  
  if (length(returns) != length(volatility)) {
    stop("rets and gk_vol must have the same number of aligned observations.")
  }
  
  if (any(!is.finite(returns)) || any(!is.finite(volatility))) {
    stop("rets and gk_vol must contain only finite values after alignment.")
  }
  
  list(
    returns = returns,
    volatility = volatility,
    dates = dates
  )
}

make_split_indices <- function(
    n,
    timesteps,
    train_fraction,
    validation_fraction
) {
  train_end <- floor(train_fraction * n)
  validation_end <- floor(
    (train_fraction + validation_fraction) * n
  )
  
  if (train_end <= timesteps) {
    stop("The training subset is too short for the fixed sequence length.")
  }
  
  if (validation_end >= n) {
    stop("The held-out test subset must contain at least one observation.")
  }
  
  list(
    train_end = train_end,
    validation_end = validation_end,
    train_raw = seq_len(train_end),
    validation_raw = seq.int(train_end + 1L, validation_end),
    test_raw = seq.int(validation_end + 1L, n),
    train_target = seq.int(timesteps + 1L, train_end),
    test_target = seq.int(validation_end + 1L, n)
  )
}

# ============================================================
# TRAINING-ONLY SCALING AND LAGGED DATA
# ============================================================

make_blgarch_series <- function(sigma_bg, sigma_fore_bg, expected_n) {
  feature_series <- c(
    as.numeric(sigma_bg),
    as.numeric(sigma_fore_bg)
  )
  
  if (length(feature_series) != expected_n) {
    stop(
      paste0(
        "The combined sigma_bg and sigma_fore_bg series must contain ",
        "one observation for every return."
      )
    )
  }
  
  if (any(!is.finite(feature_series))) {
    stop("The BL-GARCH volatility series must contain only finite values.")
  }
  
  feature_series
}

scale_from_final_training <- function(
    returns,
    volatility,
    feature_series,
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
  
  feature_min <- min(feature_series[train_idx], na.rm = TRUE)
  feature_max <- max(feature_series[train_idx], na.rm = TRUE)
  feature_range <- feature_max - feature_min
  
  if (!is.finite(feature_range) || feature_range <= 0) {
    feature_range <- 1
  }
  
  list(
    returns_scaled = returns / return_scale,
    volatility_scaled = (volatility - vol_min) / vol_range,
    feature_scaled = (feature_series - feature_min) / feature_range,
    return_scale = return_scale,
    vol_min = vol_min,
    vol_max = vol_max,
    vol_range = vol_range,
    feature_min = feature_min,
    feature_max = feature_max,
    feature_range = feature_range
  )
}

make_lagged_dataset <- function(
    target_idx,
    timesteps,
    returns_scaled,
    volatility_scaled,
    feature_scaled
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
    x[i, , 3] <- feature_scaled[lag_idx]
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
# MAIN PIPELINE
# ============================================================

required_objects <- c(
  "rets",
  "gk_vol",
  "sigma_bg",
  "sigma_fore_bg"
)

missing_objects <- required_objects[
  !vapply(required_objects, exists, logical(1), inherits = TRUE)
]

if (length(missing_objects) > 0L) {
  stop(
    paste0(
      "Missing required objects: ",
      paste(missing_objects, collapse = ", ")
    )
  )
}

base_series <- extract_base_series(rets, gk_vol)
n <- length(base_series$returns)

split <- make_split_indices(
  n = n,
  timesteps = best_timesteps,
  train_fraction = train_fraction,
  validation_fraction = validation_fraction
)

feature_series <- make_blgarch_series(
  sigma_bg = sigma_bg,
  sigma_fore_bg = sigma_fore_bg,
  expected_n = n
)

scale_info <- scale_from_final_training(
  returns = base_series$returns,
  volatility = base_series$volatility,
  feature_series = feature_series,
  
  train_end = split$train_end
)

train_data <- make_lagged_dataset(
  target_idx = split$train_target,
  timesteps = best_timesteps,
  returns_scaled = scale_info$returns_scaled,
  volatility_scaled = scale_info$volatility_scaled,
  feature_scaled = scale_info$feature_scaled
)

test_data <- make_lagged_dataset(
  target_idx = split$test_target,
  timesteps = best_timesteps,
  returns_scaled = scale_info$returns_scaled,
  volatility_scaled = scale_info$volatility_scaled,
  feature_scaled = scale_info$feature_scaled
)

x_train <- np$array(train_data$x, dtype = "float32")
y_train <- np$array(matrix(train_data$y, ncol = 1L), dtype = "float32")
x_test <- np$array(test_data$x, dtype = "float32")
y_test <- np$array(matrix(test_data$y, ncol = 1L), dtype = "float32")

true_test <- (
  as.numeric(test_data$y) *
    scale_info$vol_range +
    scale_info$vol_min
)

ut_parameters <- get_ut_num_params(
  window_size = as.integer(best_timesteps),
  input_dim = as.integer(train_data$n_features),
  hidden_size = as.integer(best_hidden_size),
  n_heads = as.integer(best_n_heads),
  max_steps = as.integer(best_max_steps),
  act_eps = 0.01,
  dropout = as.numeric(best_dropout),
  device_str = "cpu"
)

parameter_count <- as.integer(ut_parameters$total_params)

metrics_list <- vector("list", n_seed_runs)
prediction_list <- vector("list", n_seed_runs)

pipeline_start <- Sys.time()

cat("\nUT-BLG final training on 60% across 10 independent seeds\n")
cat(sprintf("Training observations used for scaling: %d\n", split$train_end))
cat(sprintf("Training targets after lagging: %d\n", length(split$train_target)))
cat(sprintf("Untouched validation observations: %d\n", length(split$validation_raw)))
cat(sprintf("Held-out test observations: %d\n\n", length(split$test_target)))

for (seed_index in seq_along(seed_values)) {
  current_seed <- as.integer(seed_values[seed_index])
  
  gc()
  set_all_seeds(current_seed)
  
  elapsed <- system.time({
    result <- run_r_interface_model_seeded(
      x_train = x_train,
      y_train = y_train,
      x_test = x_test,
      y_test = y_test,
      window_size = as.integer(best_timesteps),
      hidden_size = as.integer(best_hidden_size),
      n_heads = as.integer(best_n_heads),
      max_steps = as.integer(best_max_steps),
      epochs = as.integer(best_epochs),
      batch_size = as.integer(best_batch_size),
      dropout = as.numeric(best_dropout),
      learning_rate = as.numeric(best_learning_rate),
      device_str = "cpu",
      seed_value = current_seed
    )
  })
  
  pred_test_scaled <- as.numeric(result[[2L]])
  
  if (length(pred_test_scaled) != length(test_data$y)) {
    stop(
      sprintf(
        "Seed %d returned %d predictions for %d test targets.",
        current_seed,
        length(pred_test_scaled),
        length(test_data$y)
      )
    )
  }
  
  pred_test <- (
    pred_test_scaled *
      scale_info$vol_range +
      scale_info$vol_min
  )
  
  metrics <- calc_metrics_vol(pred_test, true_test)
  
  metrics_list[[seed_index]] <- data.frame(
    Model = "UT-BLG",
    Seed_Run = seed_index,
    Seed = current_seed,
    N = metrics$N,
    RMSE = metrics$RMSE,
    MAE = metrics$MAE,
    MAPE = metrics$MAPE,
    HMSE = metrics$HMSE,
    HMAE = metrics$HMAE,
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
    current_seed,
    metrics$RMSE,
    metrics$MAE,
    metrics$MAPE,
    as.numeric(elapsed["elapsed"])
  ))
  
  rm(result, pred_test_scaled, pred_test)
  py_run_string("import gc; gc.collect()")
  gc()
}

pipeline_time_sec <- as.numeric(
  difftime(Sys.time(), pipeline_start, units = "secs")
)

metrics_by_seed <- do.call(rbind, metrics_list)

metric_columns <- c("RMSE", "MAE", "MAPE", "HMSE", "HMAE")

if (any(!is.finite(as.matrix(metrics_by_seed[, metric_columns])))) {
  stop("At least one seed produced non-finite test metrics.")
}

summary_values <- c(
  summarize_metric(metrics_by_seed$RMSE, "RMSE"),
  summarize_metric(metrics_by_seed$MAE, "MAE"),
  summarize_metric(metrics_by_seed$MAPE, "MAPE"),
  summarize_metric(metrics_by_seed$HMSE, "HMSE"),
  summarize_metric(metrics_by_seed$HMAE, "HMAE")
)

metrics_summary <- data.frame(
  Model = "UT-BLG",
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
  Date = as.character(base_series$dates[test_data$target_idx]),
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
    "Train_Fraction",
    "Validation_Fraction",
    "Test_Fraction",
    "Scaling_Fit_Subset",
    "Validation_Use_After_Grid",
    "Test_Evaluation",
    "Prediction_Output",
    "Input_Features",
    "BLGARCH_Feature_Source",
    "Timesteps",
    "Hidden_Size",
    "Attention_Heads",
    "Dropout",
    "Maximum_Recurrent_Steps",
    "Learning_Rate",
    "Batch_Size",
    "Epochs",
    "Device",
    "Number_of_Parameters",
    "Total_Raw_Observations",
    "Train_Raw_Observations",
    "Train_Target_Observations",
    "Validation_Raw_Observations",
    "Test_Raw_Observations",
    "Test_Target_Observations",
    "Train_Start_Date",
    "Train_End_Date",
    "Validation_Start_Date",
    "Validation_End_Date",
    "Test_Start_Date",
    "Test_End_Date",
    "Return_Scale_From_Training",
    "Volatility_Min_From_Training",
    "Volatility_Max_From_Training",
    "BLGARCH_Min_From_Training",
    "BLGARCH_Max_From_Training",
    "Confidence_Interval",
    "Total_Pipeline_Time_Sec",
    "Python_File",
    "Python_Function",
    "Output_File"
  ),
  Value = c(
    "UT-BLG",
    "Final out-of-sample evaluation using the original 60% training subset",
    "Selected previously using the 60% training and 20% validation subsets",
    paste(seed_values, collapse = ", "),
    as.character(train_fraction),
    as.character(validation_fraction),
    as.character(test_fraction),
    "Training subset only",
    "Not used for training, scaling, early stopping, checkpoint selection, prediction, or metric reporting",
    "Held-out final 20% test subset only",
    "Negative finite forecasts retained without clipping or deletion",
    "Lagged returns, lagged GK volatility, and lagged BL-GARCH volatility",
    "Chronological concatenation of sigma_bg and sigma_fore_bg",
    as.character(best_timesteps),
    as.character(best_hidden_size),
    as.character(best_n_heads),
    as.character(best_dropout),
    as.character(best_max_steps),
    as.character(best_learning_rate),
    as.character(best_batch_size),
    as.character(best_epochs),
    "CPU",
    as.character(parameter_count),
    as.character(n),
    as.character(length(split$train_raw)),
    as.character(length(split$train_target)),
    as.character(length(split$validation_raw)),
    as.character(length(split$test_raw)),
    as.character(length(split$test_target)),
    as.character(base_series$dates[min(split$train_raw)]),
    as.character(base_series$dates[max(split$train_raw)]),
    as.character(base_series$dates[min(split$validation_raw)]),
    as.character(base_series$dates[max(split$validation_raw)]),
    as.character(base_series$dates[min(split$test_raw)]),
    as.character(base_series$dates[max(split$test_raw)]),
    as.character(scale_info$return_scale),
    as.character(scale_info$vol_min),
    as.character(scale_info$vol_max),
    as.character(scale_info$feature_min),
    as.character(scale_info$feature_max),
    "Two-sided 95% Student t confidence interval across 10 seeds",
    as.character(pipeline_time_sec),
    "UT/ut_learnedDepth_convCausal_10Seeds.py",
    "run_r_interface_model_seeded",
    "results/final_evaluation/UT_BLG_Final60_10Seeds.xlsx"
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

cat("\nFinal test summary after training on 60%:\n")
print(metrics_summary)

cat("\nResults saved to:\n")
cat(normalizePath(out_xlsx, winslash = "/", mustWork = FALSE), "\n")
