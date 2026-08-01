#============================Data===============================
library(quantmod)
library(PerformanceAnalytics)
library(rugarch)
library(fGarch) #=====> without it my estimation becomes NA
library(FinTS)     # for ArchTest()
library(lmtest)    # for gqtest()
library(knitr)
library(tseries)
library(car) 
library(xts)
library(MASS)
library(forecast)
library(dplyr)
library(Rsolnp)     # gosolnp()
library(numDeriv)   # hessian()
library(quantmod)
# --- Load market data
start_date <- as.Date("2018-01-01")
end_date   <- as.Date("2025-04-30")

getSymbols("^GSPC", src = "yahoo", from = start_date, to = end_date)

#r=log(Cl(ohlc) / Op(ohlc))
rets <- na.omit(Return.calculate(Cl(GSPC), method = "log"))
n          <- length(rets)
train_size <- floor(0.8 * n)
train_rets <- rets[1:train_size]

ohlc <- GSPC[, c("GSPC.Open", "GSPC.High", "GSPC.Low", "GSPC.Close")]

logHL  <- log(Hi(ohlc) / Lo(ohlc))
logCO  <- log(Cl(ohlc) / Op(ohlc))
gk_var <- 0.5 * logHL^2 - (2 * log(2) - 1) * logCO^2
gk_vol <- sqrt(na.omit(gk_var))

# =========================================================================
# Out-of-Sample Design Summary (For Reviewers)
# =========================================================================
total_obs <- length(rets)
train_obs <- length(train_rets)
test_obs  <- total_obs - train_obs

# Extracting In-Sample Training Dates
train_start_date <- first(index(train_rets))
train_end_date   <- last(index(train_rets))

# Extracting Out-of-Sample Test Dates
test_rets <- rets[(train_obs + 1):total_obs]
test_start_date <- first(index(test_rets))
test_end_date   <- last(index(test_rets))

cat("\n============================================================\n")
cat("               OUT-OF-SAMPLE DESIGN SUMMARY                 \n")
cat("============================================================\n")
cat("Total Observations:       ", total_obs, "\n")
cat("Training (In-Sample) Obs: ", train_obs, " (80%)\n")
cat("Test (Out-of-Sample) Obs: ", test_obs, " (20%)\n\n")

cat("Training Period Dates:    ", as.character(train_start_date), " to ", as.character(train_end_date), "\n")
cat("Test (OOS) Period Dates:  ", as.character(test_start_date), " to ", as.character(test_end_date), "\n\n")

cat("Forecasting Strategy:      Static Split (Fixed Window)\n")
cat("Re-estimation Method:      None (No expanding/rolling window used)\n")
cat("============================================================\n\n")

x <- as.numeric(train_rets)

cand <- list(
  ARMA11 = Arima(x, order=c(1,0,1)),
  ARMA12 = Arima(x, order=c(1,0,2)),
  ARMA21 = Arima(x, order=c(2,0,1)),
  ARMA22 = Arima(x, order=c(2,0,2)),
  
  ARMA23 = Arima(x, order=c(2,0,3)),
  ARMA32 = Arima(x, order=c(3,0,2))
  
)


comp <- data.frame(
  Model = names(cand),
  AIC   = sapply(cand, AIC),
  BIC   = sapply(cand, BIC)
)

comp[order(comp$AIC), ]



