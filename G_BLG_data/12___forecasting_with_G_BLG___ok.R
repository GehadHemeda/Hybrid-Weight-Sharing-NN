#==================================================forecasts============================================
sigma_sg  <- cond_sigma 
sigma_bg  <- sqrt(.last_variance)

#  Build one merged xts: realized Garman–Klass vs fitted (GARCH + BG)
vol_xts <- merge(
  Realized  = gk_vol[index(train_rets)],  # align to training dates
  GARCH     = sigma_sg[index(train_rets)],
  BG        = sigma_bg
)

colnames(vol_xts) <- c("Realized", "GARCH", "BG")
vol_xts <- na.omit(vol_xts)  # drop any rows still with NA

#Compute error metrics
errs_sg  <- as.numeric( vol_xts[ , "Realized" ] ) - vol_xts[ , "GARCH" ]
errs_bg  <- as.numeric( vol_xts[ , "Realized" ] ) - vol_xts[ , "BG" ]

# ----- ADDED: MAE (absolute) + RMSE (absolute) -----
mae_abs_sg  <- mean(abs(errs_sg))
rmse_abs_sg <- sqrt(mean(errs_sg^2))

mae_abs_bg  <- mean(abs(errs_bg))
rmse_abs_bg <- sqrt(mean(errs_bg^2))
# -----------------------------------------------

mae_sg   <- mean(abs(errs_sg/as.numeric(vol_xts$Realized)))
mse_sg   <- mean((errs_sg/as.numeric(vol_xts$Realized))^2)
mape_sg  <- mean(abs(errs_sg/as.numeric(vol_xts$Realized))) * 100

mae_bg   <- mean(abs(errs_bg/as.numeric(vol_xts$Realized)))
mse_bg   <- mean((errs_bg/as.numeric(vol_xts$Realized))^2)
mape_bg  <- mean(abs(errs_bg/as.numeric(vol_xts$Realized))) * 100

# 10. Review (GARCH + BG only)
print(data.frame(
  Model      = c("GARCH", "BG"),
  MAE_abs    = c(mae_abs_sg, mae_abs_bg),     # ADDED
  RMSE_abs   = c(rmse_abs_sg, rmse_abs_bg),   # ADDED
  HMAE       = c(mae_sg, mae_bg),
  HMSE       = c(mse_sg, mse_bg),
  MAPE_pct   = c(mape_sg, mape_bg)
))

# =========================== Forecasting on test set ===========================

## ---------------------------------------------------------------
## 0 .  Extract coefficients and in-sample end-state  GARCH------------
## ---------------------------------------------------------------

pars      <- fit$pars         
pnames <- c("ar1","ar2","ma1","ma2","omega","alpha1","beta1")
pars <- setNames(fit$pars, pnames)

phi1 <- pars["ar1"];  phi2 <- pars["ar2"]
theta1 <- pars["ma1"]; theta2 <- pars["ma2"]
omega  <- pars["omega"]
alpha1 <- pars["alpha1"]
beta1  <- pars["beta1"]

# convert once, before the loop --------------------------------------
rets_vec       <- as.numeric(rets)           # whole series, no dates
train_rets_vec <- rets_vec[1:train_size]

# last two training values, residuals, variance (numeric)
y_lag <- tail(train_rets_vec, 2)
e_lag <- as.numeric(tail(raw_resid, 2))             # residuals(fit_sg) if used
h_last <- as.numeric(tail(cond_sigma^2, 1))         # sigma(fit_sg)^2 if used

## ---------------------------------------------------------------
## 1 .  Pre-allocate test-period containers  ----------------------
## ---------------------------------------------------------------
test_n  <- length(rets) - train_size
mu_fore <- numeric(test_n)      # conditional mean forecasts
e_fore  <- numeric(test_n)      # residuals on test set
h_fore  <- numeric(test_n)      # conditional variances

## ---------------------------------------------------------------
## 2 .  One-step-ahead recursion through the test sample ----------
## ---------------------------------------------------------------
for(i in seq_len(test_n)){
  idx_ret <- train_size + i        #  numeric position
  
  y_lag1 <- if(i == 1) y_lag[2] else rets_vec[idx_ret - 1]
  y_lag2 <- if(i == 1) y_lag[1] else
    if(i == 2) y_lag[2] else rets_vec[idx_ret - 2]
  
  e_lag1 <- if(i == 1) e_lag[2] else e_fore[i - 1]
  e_lag2 <- if(i == 1) e_lag[1] else
    if(i == 2) e_lag[2] else e_fore[i - 2]
  
  h_lag1 <- if(i == 1) h_last else h_fore[i - 1]
  
  mu_fore[i] <- phi1*y_lag1 + phi2*y_lag2 +
    theta1*e_lag1 + theta2*e_lag2
  e_fore[i]  <- rets_vec[idx_ret] - mu_fore[i]
  h_fore[i]  <- omega + alpha1*e_lag1^2 + beta1*h_lag1
}
sigma_fore_sg <- sqrt(h_fore)

####################################################################
## 0 .  Extract BG parameters --------------------------------------
####################################################################
pars_bg <- fit_gosolnp_BG$par           # vector from your custom fit
phi1_bg <- pars_bg[1]
phi2_bg <- pars_bg[2]
theta1_bg <- pars_bg[3]
theta2_bg <- pars_bg[4]
alpha0_bg <- pars_bg[5]              # ω
alpha1_bg <- pars_bg[6]              # α1
beta1_bg  <- pars_bg[7]              # β1
gamma_bg  <- pars_bg[8]              # γ  (√h cross-term)

####################################################################
## 1 .  Numeric vectors (avoid xts indexing problems) --------------
####################################################################
rets_vec       <- as.numeric(rets)
train_rets_vec <- rets_vec[1:train_size]

## last two in-sample returns, residuals, variance
y_lag <- tail(train_rets_vec, 2)                    # yT , yT-1
e_lag <- as.numeric(tail(.last_residuals,  2))      # eT , eT-1
h_last <- as.numeric(tail(.last_variance,   1))     # hT

####################################################################
## 2 .  Pre-allocate containers ------------------------------------
####################################################################
test_n <- length(rets_vec) - train_size

mu_fore_bg <- numeric(test_n)
e_fore_bg  <- numeric(test_n)
h_fore_bg  <- numeric(test_n)

####################################################################
## 3 .  One-step-ahead recursion -----------------------------------
####################################################################
for(i in seq_len(test_n)) {
  
  idx_ret <- train_size + i                 # numeric index of y_t
  
  ## ---- AR(2) lags -------------------------------------------------
  y_lag1 <- if(i == 1) y_lag[2] else rets_vec[idx_ret - 1]
  y_lag2 <- if(i == 1) y_lag[1] else
    if(i == 2) y_lag[2] else rets_vec[idx_ret - 2]
  
  ## ---- MA(2) lags -------------------------------------------------
  e_lag1 <- if(i == 1) e_lag[2] else e_fore_bg[i - 1]
  e_lag2 <- if(i == 1) e_lag[1] else
    if(i == 2) e_lag[2] else e_fore_bg[i - 2]
  
  ## ---- GARCH lag --------------------------------------------------
  h_lag1 <- if(i == 1) h_last else h_fore_bg[i - 1]
  
  ## ---- conditional mean & residual -------------------------------
  mu_fore_bg[i] <- phi1_bg*y_lag1 + phi2_bg*y_lag2 +
    theta1_bg*e_lag1 + theta2_bg*e_lag2
  
  e_fore_bg[i]  <- rets_vec[idx_ret] - mu_fore_bg[i]
  
  ## ---- BG variance update  (uses e_{t-1}) ------------------------
  h_fore_bg[i]  <- alpha0_bg +
    alpha1_bg * e_lag1^2 +
    beta1_bg  * h_lag1 +
    gamma_bg  * e_lag1 * sqrt(h_lag1)   # cross term
}

sigma_fore_bg <- sqrt(h_fore_bg)        # 1-step σ_t for the BG model

####################################################################
getSymbols("^GSPC", src = "yahoo",
           from = as.Date("2018-01-01"),
           to   = as.Date("2025-04-30"))

rets_xts <- na.omit( Return.calculate( Cl(GSPC), method = "log") )
#               ^^^  this remains xts

####################################################################
## 1 .  Split sample -------------------------------------------------
####################################################################
n          <- NROW(rets_xts)
train_size <- floor(0.8 * n)

train_rets_xts <- rets_xts[1:train_size]        # still xts
test_rets_xts  <- rets_xts[(train_size+1):n]

## numeric vectors for loops
rets_vec       <- coredata(rets_xts)            # plain numeric
train_rets_vec <- rets_vec[1:train_size]

####################################################################
## 2 .  After forecasting, build the matrix -------------------------
####################################################################
test_dates <- index(test_rets_xts)              # class "Date"

fc_xts <- xts(
  cbind(
    GARCH = sigma_fore_sg,
    BG    = sigma_fore_bg
  ),
  order.by = test_dates
)

# realized vols on test dates
realized_test <- gk_vol[test_dates]
colnames(realized_test) <- "Realized"

# merge and drop NA
test_vols <- na.omit(merge(realized_test, fc_xts))

# compute forecast errors
e_sg <- test_vols$Realized - test_vols$GARCH
e_bg <- test_vols$Realized - test_vols$BG

# ----- ADDED: MAE (absolute) + RMSE (absolute) on test set -----
mae_abs_sg_test  <- mean(abs(e_sg))
rmse_abs_sg_test <- sqrt(mean(e_sg^2))

mae_abs_bg_test  <- mean(abs(e_bg))
rmse_abs_bg_test <- sqrt(mean(e_bg^2))
# ---------------------------------------------------------------

# compile forecast metrics (GARCH + BG only)
metrics <- data.frame(
  Model      = c("GARCH", "BG"),
  MAE_abs    = c(mae_abs_sg_test, mae_abs_bg_test),       # ADDED
  RMSE_abs   = c(rmse_abs_sg_test, rmse_abs_bg_test),     # ADDED
  HMAE       = c(mean(abs(e_sg/test_vols$Realized)),
                 mean(abs(e_bg/test_vols$Realized))),
  HMSE       = c(mean((e_sg/test_vols$Realized)^2),
                 mean((e_bg/test_vols$Realized)^2)),
  MAPE_pct   = c(mean(abs(e_sg/test_vols$Realized)) * 100,
                 mean(abs(e_bg/test_vols$Realized)) * 100)
)
print(metrics)

results_root <- file.path(
  Sys.getenv("USERPROFILE"),
  "Documents",
  "results"
)

out_dir <- file.path(
  results_root,
  "forecast_inputs"
)

dir.create(
  out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

sigma_forecasts_file <- file.path(
  out_dir,
  "sigma_forecasts.xlsx"
)

realized_test_file <- file.path(
  out_dir,
  "realized_test.xlsx"
)


writexl::write_xlsx(
  list(
    Forecasts = data.frame(
      GARCH = as.numeric(sigma_fore_sg),
      BG = as.numeric(sigma_fore_bg)
    )
  ),
  path = sigma_forecasts_file
)

writexl::write_xlsx(
  list(
    Realized_Test = data.frame(
      y_test = as.numeric(realized_test)
    )
  ),
  path = realized_test_file
)
