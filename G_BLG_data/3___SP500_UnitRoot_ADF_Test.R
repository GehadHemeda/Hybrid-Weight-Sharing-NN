library(urca)
library(knitr)

y <- as.numeric(na.omit(rets))

lag_order <- 2L

adf_obj <- ur.df(
  y,
  type = "drift",
  lags = lag_order,
  selectlags = "Fixed"
)

tstat <- as.numeric(adf_obj@teststat[1])

# Effective observations used in the ADF regression
n_eff <- length(adf_obj@res)

# MacKinnon 2010 response-surface coefficients
# ADF regression with constant/intercept and no deterministic trend
mckinnon_2010_coef <- rbind(
  `1pct`  = c(-3.43035, -6.5393, -16.786, -79.433),
  `5pct`  = c(-2.86154, -2.8903,  -4.234, -40.040),
  `10pct` = c(-2.56677, -1.5384,  -2.809,   0.000)
)

sample_terms <- c(
  1,
  1 / n_eff,
  1 / n_eff^2,
  1 / n_eff^3
)

cvals_mck <- drop(
  mckinnon_2010_coef %*% sample_terms
)

names(cvals_mck) <- c(
  "1pct",
  "5pct",
  "10pct"
)

pval <- tryCatch(
  urca::punitroot(
    tstat,
    trend = "c",
    statistic = "t"
  ),
  error = function(e) {
    tseries::adf.test(
      y,
      k = lag_order
    )$p.value
  }
)

tab1 <- data.frame(
  Variables = "S&P 500 return",
  
  `t-statistic` = sprintf(
    "%.4f",
    tstat
  ),
  
  `1%` = sprintf(
    "%.4f",
    cvals_mck["1pct"]
  ),
  
  `5%` = sprintf(
    "%.4f",
    cvals_mck["5pct"]
  ),
  
  `10%` = sprintf(
    "%.4f",
    cvals_mck["10pct"]
  ),
  
  `p-value` = ifelse(
    pval < 1e-4,
    "<0.0001",
    sprintf("%.4f", pval)
  ),
  
  check.names = FALSE
)

kable(
  tab1,
  caption = "Table 1. Unit-Root Test Results for S&P 500 Returns",
  align = "c"
)