
#==============================================================sign-Bais test===============================
z    <- .last_stdresid  
res  <- .last_residuals 
n    <- length(z)

# 3) Build the Engle–Ng regressors exactly as in .signbiasTest()
z2      <- z^2
zminus  <- as.integer(res  <  0)
zplus   <- 1 - zminus
czminus <- zminus * res
czplus  <- zplus  * res

# align to t = 2..n by dropping the last row of cz and first of z2
cz <- cbind(
  const   = 1,
  zminus  = zminus,
  czminus = czminus,
  czplus  = czplus
)[1:(n-1), ]

y <- z2[2:n]

# 4) Create data.frame for the single LM
cm <- data.frame(
  y       = y,
  const   = cz[, "const"],
  zminus  = cz[, "zminus"],
  czminus = cz[, "czminus"],
  czplus  = cz[, "czplus"]
)

# 5) Fit the 4‐regressor LM (no intercept; const is explicit)
fitA <- lm(y ~ const + zminus + czminus + czplus - 1, data = cm)

# 6) Extract the three Sign Bias t‐statistics (absolute) and p‐values
co <- summary(fitA)$coef
sign_bias_val <- abs(co["zminus",  c("t value","Pr(>|t|)")])
neg_bias_val  <- abs(co["czminus", c("t value","Pr(>|t|)")])
pos_bias_val  <- abs(co["czplus",  c("t value","Pr(>|t|)")])

# 7) Joint Effect: χ² test of  zminus=0, czminus=0, czplus=0
lh         <- linearHypothesis(
  fitA,
  c("zminus = 0","czminus = 0","czplus = 0"),
  test = "Chisq"
)
joint_stat <- lh$Chisq[2]
joint_p    <- lh$`Pr(>Chisq)`[2]

# 8) Re‐define .stars() from rugarch source for significance stars
.stars <- function(p) {
  s <- rep("", length(p))
  s[p < 0.1  & p >= 0.05 ] <- "."
  s[p < 0.05 & p >= 0.01 ] <- "*"
  s[p < 0.01 & p >= 0.001] <- "**"
  s[p < 0.001]             <- "***"
  s
}

# 9) Assemble results into the final table
resmat <- data.frame(
  `t-value` = c(sign_bias_val[1], neg_bias_val[1], pos_bias_val[1], joint_stat),
  prob      = c(sign_bias_val[2], neg_bias_val[2], pos_bias_val[2], joint_p),
  row.names = c("Sign Bias",
                "Negative Sign Bias",
                "Positive Sign Bias",
                "Joint Effect")
)
resmat$sig <- .stars(resmat$prob)

# 10) Print exactly as rugarch’s signbias() does
print(resmat)