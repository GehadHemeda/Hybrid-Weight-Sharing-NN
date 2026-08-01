est     <- setNames(as.numeric(fit$pars), pnames)
## 2. build a spec with those parameters *fixed*
spec_fix <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = c(1,1)),
  mean.model     = list(armaOrder = c(2,2), include.mean = FALSE),
  distribution.model = "std",
  fixed.pars     = est            # <--  freezes the coefficients
)

## 3. run the Kalman/GARCH recursions
filt <- ugarchfilter(spec_fix, data = train_rets)

## 4. extract what you need
raw_resid   <- residuals(filt)                     # ε̂_t   (same length as data)
std_resid   <- residuals(filt, standardize = TRUE) # ε̂_t / σ̂_t
cond_mean   <- fitted(filt)                        # μ̂_t  (ARMA part)
cond_sigma  <- sigma(filt)  

#====LBOX

p_ar <- 2
q_ma <- 2
pq   <- p_ar + q_ma

#Weighted Ljung–Box on standardized residuals
p1  <- 1
df1 <- 0
LBSR <- rugarch:::.weightedBoxTest(std_resid, p = p1, df = df1)

rownames(LBSR) <- c(
  "Lag[1]",
  paste0("Lag[", max(2, 3*pq - 1), "]"),  
  paste0("Lag[", max(5, 5*pq - 1), "]")   
)

cat("\nWeighted Ljung–Box Test on Standardized Residuals\n")
print(LBSR)
cat("d.o.f =", df1, "\n\n")

# 3) Weighted Ljung–Box on standardized squared residuals
p2  <- 2
df2 <- 2
LBSQ <- rugarch:::.weightedBoxTest(std_resid^2, p = p2, df = df2)

rownames(LBSQ) <- c(
  "Lag[1]",
  paste0("Lag[", max(2, 3*pq - 1), "]"),  # = 11  pq=4
  paste0("Lag[", max(5, 5*pq - 1), "]")   # = 19  pq=4
)

cat("Weighted Ljung–Box Test on Standardized Squared Residuals\n")
print(LBSQ)
cat("d.o.f =", df2, "\n\n")