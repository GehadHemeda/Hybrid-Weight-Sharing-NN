library(moments)
library(tseries)
library(knitr)

x <- as.numeric(na.omit(rets))

m   <- mean(x)
mx  <- max(x)
mn  <- min(x)
sdx <- sd(x)

sk  <- moments::skewness(x)
ku  <- moments::kurtosis(x)      # Regular kurtosis, not excess kurtosis

jb <- jarque.bera.test(x)

tab2 <- data.frame(
  Mean          = sprintf("%.6f", m),
  `Max.`        = sprintf("%.5f", mx),
  `Min.`        = sprintf("%.5f", mn),
  `Std.Dev`     = sprintf("%.5f", sdx),
  Skewness      = sprintf("%.6f", sk),
  Kurtosis      = sprintf("%.3f", ku),
  `Jarque.Bera` = sprintf("%.2f", as.numeric(jb$statistic)),
  `P.value`     = ifelse(jb$p.value < 2.22e-16, "< 2.22e-16", sprintf("%.4g", jb$p.value)),
  check.names   = FALSE
)

kable(tab2, caption="Table 2. Descriptive Statistics and Jarque–Bera Test Results for S&P 500 Returns", align="c")