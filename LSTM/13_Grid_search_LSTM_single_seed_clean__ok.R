# ============================================================
# STANDALONE LSTM GRID SEARCH
# ============================================================

Sys.setenv(
  RETICULATE_USE_UV = "0",
  PYTHONNOUSERSITE = "1",
  CUDA_VISIBLE_DEVICES = "-1",
  TF_DETERMINISTIC_OPS = "1",
  TF_CUDNN_DETERMINISTIC = "1",
  PYTHONHASHSEED = "123"
)

# >>> PORTABILITY CHANGE 1: Python path is supplied externally >>>
python_path <- Sys.getenv("RETICULATE_PYTHON", unset = "")

if (nzchar(python_path)) {
  Sys.setenv(RETICULATE_PYTHON = python_path)
}


library(reticulate)
library(dplyr)
library(writexl)
library(tensorflow)
library(keras)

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
  "grid_search"
)

dir.create(
  out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# Fixed reproducible output name without timestamp
out_xlsx <- file.path(
  out_dir,
  "LSTM_Standalone_Grid_Seed123.xlsx"
)

frac_train <- 0.60
frac_val <- 0.20
frac_test <- 0.20

fixed_timesteps <- 10L
fixed_epochs <- 30L
fixed_batch_size <- 32L
fixed_learning_rate <- 0.001
grid_seed <- 123L

if (abs(frac_train + frac_val + frac_test - 1) > 1e-8) {
  stop("The train, validation, and test fractions must sum to 1.")
}

param_grid <- expand.grid(
  units = c(32L, 50L),
  dropout = c(0, 0.1),
  KEEP.OUT.ATTRS = FALSE,
  stringsAsFactors = FALSE
) %>%
  mutate(param_id = row_number())

# ============================================================
# REPRODUCIBILITY
# ============================================================

np <- import("numpy")
py_random <- import("random")

set_all_seeds <- function(seed) {
  set.seed(seed)
  py_random$seed(as.integer(seed))
  np$random$seed(as.integer(seed))
  tf$keras$utils$set_random_seed(as.integer(seed))
  tf$random$set_seed(as.integer(seed))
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
  
  keep <- is.finite(pred) & is.finite(true) & true > 0
  pred <- pred[keep]
  true <- true[keep]
  
  if (length(true) == 0L) {
    return(data.frame(
      N = 0L,
      RMSE = NA_real_,
      MAE = NA_real_,
      MAPE = NA_real_,
      HMSE = NA_real_,
      HMAE = NA_real_
    ))
  }
  
  error <- pred - true
  relative_error <- error / pmax(true, eps)
  
  data.frame(
    N = length(true),
    RMSE = sqrt(mean(error^2)),
    MAE = mean(abs(error)),
    MAPE = mean(abs(relative_error)) * 100,
    HMSE = mean(relative_error^2),
    HMAE = mean(abs(relative_error))
  )
}

# ============================================================
# DATA PREPARATION
# ============================================================

extract_aligned_series <- function(rets, gk_vol) {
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

make_split_indices <- function(n, timesteps, frac_train, frac_val) {
  train_end <- floor(frac_train * n)
  val_end <- floor((frac_train + frac_val) * n)
  
  if (train_end <= timesteps) {
    stop("The training subset is too short for the fixed sequence length.")
  }
  
  if (val_end >= n) {
    stop("The test subset must contain at least one observation.")
  }
  
  list(
    train_end = train_end,
    val_end = val_end,
    train_raw = seq_len(train_end),
    val_raw = seq.int(train_end + 1L, val_end),
    test_raw = seq.int(val_end + 1L, n),
    train_target = seq.int(timesteps + 1L, train_end),
    val_target = seq.int(train_end + 1L, val_end),
    test_target = seq.int(val_end + 1L, n)
  )
}

scale_from_training <- function(returns, volatility, train_end) {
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
  
  list(
    returns_scaled = returns / return_scale,
    volatility_scaled = (volatility - vol_min) / vol_range,
    return_scale = return_scale,
    vol_min = vol_min,
    vol_max = vol_max,
    vol_range = vol_range
  )
}

make_lagged_dataset <- function(target_idx, timesteps, returns_scaled, volatility_scaled) {
  n_samples <- length(target_idx)
  n_features <- 2L
  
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

make_split_summary <- function(split, dates) {
  get_range <- function(idx) {
    c(
      as.character(dates[min(idx)]),
      as.character(dates[max(idx)])
    )
  }
  
  train_dates <- get_range(split$train_raw)
  val_dates <- get_range(split$val_raw)
  test_dates <- get_range(split$test_raw)
  
  data.frame(
    Split = c("Train", "Validation", "Test"),
    Start_Date = c(train_dates[1], val_dates[1], test_dates[1]),
    End_Date = c(train_dates[2], val_dates[2], test_dates[2]),
    Raw_Observations = c(
      length(split$train_raw),
      length(split$val_raw),
      length(split$test_raw)
    ),
    Target_Observations = c(
      length(split$train_target),
      length(split$val_target),
      length(split$test_target)
    ),
    stringsAsFactors = FALSE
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
  
  output <- input %>%
    layer_lstm(
      units = as.integer(units),
      activation = "relu"
    ) %>%
    layer_dropout(
      rate = as.numeric(dropout),
      seed = as.integer(seed)
    ) %>%
    layer_dense(units = 1L)
  
  model <- keras_model(inputs = input, outputs = output)
  
  model %>% compile(
    loss = "mse",
    optimizer = optimizer_adam(learning_rate = learning_rate),
    metrics = list("mae")
  )
  
  model
}

# ============================================================
# GRID SEARCH
# ============================================================

run_grid_search <- function(
    param_grid,
    train_data,
    val_data,
    scale_info,
    seed
) {
  x_train <- np$array(train_data$x, dtype = "float32")
  y_train <- np$array(matrix(train_data$y, ncol = 1L), dtype = "float32")
  x_val <- np$array(val_data$x, dtype = "float32")
  
  results <- vector("list", nrow(param_grid))
  grid_start <- Sys.time()
  
  for (i in seq_len(nrow(param_grid))) {
    params <- param_grid[i, , drop = FALSE]
    
    k_clear_session()
    gc()
    set_all_seeds(seed)
    
    model <- build_lstm_model(
      timesteps = fixed_timesteps,
      n_features = train_data$n_features,
      units = params$units,
      dropout = params$dropout,
      learning_rate = fixed_learning_rate,
      seed = seed
    )
    
    elapsed <- system.time({
      history <- model %>% fit(
        x = x_train,
        y = y_train,
        epochs = fixed_epochs,
        batch_size = fixed_batch_size,
        verbose = 0,
        shuffle = FALSE
      )
    })
    
    val_pred_scaled <- as.numeric(model %>% predict(x_val, verbose = 0))
    val_true_scaled <- as.numeric(val_data$y)
    
    val_pred <- val_pred_scaled * scale_info$vol_range + scale_info$vol_min
    val_true <- val_true_scaled * scale_info$vol_range + scale_info$vol_min
    
    metrics <- calc_metrics_vol(val_pred, val_true)
    
    results[[i]] <- data.frame(
      param_id = params$param_id,
      seed = seed,
      timesteps = fixed_timesteps,
      units = params$units,
      dropout = params$dropout,
      batch_size = fixed_batch_size,
      learning_rate = fixed_learning_rate,
      epochs = fixed_epochs,
      val_N = metrics$N,
      val_RMSE = metrics$RMSE,
      val_MAE = metrics$MAE,
      val_MAPE = metrics$MAPE,
      val_HMSE = metrics$HMSE,
      val_HMAE = metrics$HMAE,
      training_time_sec = as.numeric(elapsed["elapsed"]),
      stringsAsFactors = FALSE
    )
    
    cat(sprintf(
      paste0(
        "Run %d/%d | units=%d | dropout=%.1f | ",
        "val_RMSE=%.6f | val_MAE=%.6f | time=%.2f sec\n"
      ),
      i,
      nrow(param_grid),
      params$units,
      params$dropout,
      metrics$RMSE,
      metrics$MAE,
      as.numeric(elapsed["elapsed"])
    ))
    
    rm(model, history)
  }
  
  results_df <- bind_rows(results)
  
  metric_cols <- c(
    "val_RMSE",
    "val_MAE",
    "val_MAPE",
    "val_HMSE",
    "val_HMAE"
  )
  
  if (any(!is.finite(as.matrix(results_df[, metric_cols])))) {
    stop("At least one grid-search run produced non-finite validation metrics.")
  }
  
  ranked_results <- results_df %>%
    mutate(
      rank_RMSE = min_rank(val_RMSE),
      rank_MAE = min_rank(val_MAE),
      rank_MAPE = min_rank(val_MAPE),
      rank_HMSE = min_rank(val_HMSE),
      rank_HMAE = min_rank(val_HMAE),
      Total_Rank_Score =
        rank_RMSE + rank_MAE + rank_MAPE + rank_HMSE + rank_HMAE,
      Metrics_Won =
        as.integer(rank_RMSE == 1L) +
        as.integer(rank_MAE == 1L) +
        as.integer(rank_MAPE == 1L) +
        as.integer(rank_HMSE == 1L) +
        as.integer(rank_HMAE == 1L)
    ) %>%
    arrange(
      Total_Rank_Score,
      desc(Metrics_Won),
      val_RMSE,
      val_MAE
    ) %>%
    mutate(Overall_Rank = row_number()) %>%
    select(Overall_Rank, everything())
  
  list(
    ranked_results = ranked_results,
    best_configuration = ranked_results[1, , drop = FALSE],
    total_time_sec = as.numeric(
      difftime(Sys.time(), grid_start, units = "secs")
    )
  )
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

series <- extract_aligned_series(rets, gk_vol)
n <- length(series$returns)

split <- make_split_indices(
  n = n,
  timesteps = fixed_timesteps,
  frac_train = frac_train,
  frac_val = frac_val
)

scale_info <- scale_from_training(
  returns = series$returns,
  volatility = series$volatility,
  train_end = split$train_end
)

train_data <- make_lagged_dataset(
  target_idx = split$train_target,
  timesteps = fixed_timesteps,
  returns_scaled = scale_info$returns_scaled,
  volatility_scaled = scale_info$volatility_scaled
)

val_data <- make_lagged_dataset(
  target_idx = split$val_target,
  timesteps = fixed_timesteps,
  returns_scaled = scale_info$returns_scaled,
  volatility_scaled = scale_info$volatility_scaled
)

split_summary <- make_split_summary(split, series$dates)

cat("\nStandalone LSTM grid search\n")
cat(sprintf("Training observations used for scaling: %d\n", split$train_end))
cat(sprintf("Fixed timesteps: %d\n", fixed_timesteps))
cat(sprintf("Grid seed: %d\n", grid_seed))
cat(sprintf("Parameter combinations: %d\n\n", nrow(param_grid)))

print(split_summary)
cat("\n")

grid_output <- run_grid_search(
  param_grid = param_grid,
  train_data = train_data,
  val_data = val_data,
  scale_info = scale_info,
  seed = grid_seed
)

best_configuration <- grid_output$best_configuration

protocol <- data.frame(
  Model = "Standalone LSTM",
  Grid_Seed = grid_seed,
  Grid_Combinations = nrow(param_grid),
  Train_Fraction = frac_train,
  Validation_Fraction = frac_val,
  Test_Fraction = frac_test,
  Scaling_Fit_Subset = "Training only",
  Timesteps = fixed_timesteps,
  Epochs = fixed_epochs,
  Batch_Size = fixed_batch_size,
  Learning_Rate = fixed_learning_rate,
  Optimizer = "Adam",
  Loss = "MSE",
  Shuffle = FALSE,
  Validation_Use = "Hyperparameter selection only",
  Selection_Rule = paste(
    "Lowest sum of validation-metric ranks;",
    "ties resolved by metrics won, RMSE, then MAE"
  ),
  Return_Scale = scale_info$return_scale,
  Volatility_Min_Train = scale_info$vol_min,
  Volatility_Max_Train = scale_info$vol_max,
  Total_Grid_Time_Sec = grid_output$total_time_sec,
  stringsAsFactors = FALSE
)

write_xlsx(
  list(
    Grid_Results = grid_output$ranked_results,
    Best_Configuration = best_configuration,
    Protocol = protocol,
    Split_Summary = split_summary
  ),
  path = out_xlsx
)

cat("\nBest validation-selected configuration:\n")
print(
  best_configuration %>%
    select(
      units,
      dropout,
      timesteps,
      batch_size,
      learning_rate,
      epochs,
      val_RMSE,
      val_MAE,
      val_MAPE,
      val_HMSE,
      val_HMAE,
      Total_Rank_Score
    )
)

cat("\nResults saved to:\n")
cat(normalizePath(out_xlsx, winslash = "/", mustWork = FALSE), "\n")
