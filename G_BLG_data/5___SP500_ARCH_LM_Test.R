library(knitr)

train_rets <- rets[1:train_size]

arch_lm_full <- function(x, lags = 1L) {
  
  x <- as.numeric(na.omit(x))
  
  e <- x - mean(x)
  z <- e^2
  
  mat <- embed(z, lags + 1)
  
  y <- mat[, 1]
  X <- mat[, -1, drop = FALSE]
  
  fit <- lm(y ~ X)
  sm  <- summary(fit)
  
  n_reg <- nobs(fit)
  R2    <- sm$r.squared
  
  LM <- n_reg * R2
  
  LM_p <- pchisq(
    LM,
    df = lags,
    lower.tail = FALSE
  )
  
  F_stat <- unname(
    sm$fstatistic["value"]
  )
  
  df1 <- unname(
    sm$fstatistic["numdf"]
  )
  
  df2 <- unname(
    sm$fstatistic["dendf"]
  )
  
  F_p <- pf(
    F_stat,
    df1 = df1,
    df2 = df2,
    lower.tail = FALSE
  )
  
  c(
    F = F_stat,
    F_p = F_p,
    LM = LM,
    LM_p = LM_p
  )
}

arch_result <- arch_lm_full(
  train_rets,
  lags = 1
)

format_pvalue <- function(p) {
  ifelse(
    p < 2.2e-16,
    "< 2.2e-16",
    sprintf("%.4f", p)
  )
}

tab3 <- data.frame(
  F_statistic = sprintf(
    "%.3f",
    arch_result["F"]
  ),
  
  F_pvalue = format_pvalue(
    arch_result["F_p"]
  ),
  
  LM_statistic = sprintf(
    "%.4f",
    arch_result["LM"]
  ),
  
  LM_pvalue = format_pvalue(
    arch_result["LM_p"]
  ),
  
  check.names = FALSE
)

names(tab3) <- c(
  "F-statistic",
  "P-value",
  "Obs*R-squared",
  "P-value"
)

kable(
  tab3,
  caption = paste(
    "Table 3. Lagrange Multiplier (LM) Test Results",
    "for Detecting ARCH Effects"
  ),
  align = "c"
)