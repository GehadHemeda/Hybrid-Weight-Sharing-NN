#==========================BL-GARCH estimation=====================

# 1 .  Keep ONE copy of the last good llh, like rugarch --------------
.garchenv <- new.env(parent = emptyenv())
.garchenv$last_llh <- 1e10      # start with something large but finite

######################################################################
# 2 .  Core likelihood (UNCHANGED except NO guarding) ----------------
######################################################################
negllh_BLG_core <- function(params, data)
{
  ar1    <- params[1];  ar2    <- params[2]
  ma1    <- params[3];  ma2    <- params[4]
  omega  <- params[5]                    # α0
  alpha1 <- params[6];  beta1 <- params[7]; gamma1 <- params[8]
  shape  <- params[9]
  
  
  n <- length(data)
  h <- numeric(n); m <- numeric(n); e <- numeric(n)
  h[1] <- omega / (1 - (alpha1 + beta1))
  h[2] <- omega + (alpha1 + beta1) * h[1]
  e[1:2] <- 0
  
  ll <- 0
  for (t in 3:n) {
    m[t] <- ar1*data[t-1] + ar2*data[t-2] + ma1*e[t-1] + ma2*e[t-2]
    e[t] <- data[t] - m[t]
    
    h[t] <- omega + alpha1 * e[t - 1]^2 + beta1 * h[t - 1] + gamma1 * e[t - 1] * sqrt(h[t - 1])
    h[t] <- max(h[t], 1e-8)
  }
  for (t in 1:n) {
    ## *Do not* check here – let the safe wrapper decide later
    ll <- ll - dstd(data[t], mean = m[t], sd = sqrt(h[t]),
                    nu = shape,log = TRUE) #nu = shape,
  }
  .last_variance <<- h
  .last_residuals <<- e
  .last_stdresid <<- e / sqrt(h) 
  ll                                    # ← may be NaN / ±Inf
  
}

######################################################################
# 3 .  Safe wrapper (rugarch-style) ----------------------------------
######################################################################
negllh_BLG_Safe <- function(params, data, penalty = 1e10)
{
  ll <- tryCatch(
    negllh_BLG_core(params, data),
    error   = function(e) NaN,
    warning = function(w) NaN
  )
  
  if (is.finite(ll) && !is.na(ll) && !is.nan(ll)) {
    ## good value → store & return
    .garchenv$last_llh <- ll
    return(ll)
  } else {
    ## bad value → return previous + 10 %
    return(.garchenv$last_llh + 0.1 * abs(.garchenv$last_llh))
  }
}

######################################################################
# 4 .  Optimise with gosolnp ----------------------------------------
######################################################################

LB <- c(-6, -4, -3, -6,  2.2e-16, 0, 0, -1, 2 )  #T 2
UB <- c( 6,  4,  3,  6,  1.7e-1, 1, 1, 1, 30 )   #30

eps <- 1e-3  #1e-2#1e-3                      # single tolerance for both rows

ineq_ab <- function(p, ...) {
  df <- p[9] 
  kappa_B <- 3*(df-2)/(df-4) 
  a <- p[6]
  b <- p[7]
  c <- p[8]
  c( a + b,                     # g1  < 1  ⇒  finite variance
     kappa_B*a^2 + b^2 + c^2 + 2*a*b )      # g2  < 1  ⇒  finite 4-th moment
}

## 4.2  Run optimiser -----------------------------------------------
blg_fit_start_time <- Sys.time()#--------;D
fit_gosolnp_BG <- suppressWarnings(
  gosolnp(fun       = negllh_BLG_Safe,       # ← the SAFE wrapper
          ineqfun   = ineq_ab,
          ineqLB    = c(0,        0),
          ineqUB    = c(1-eps, 1-eps),  #0.999999 #0.99888 T 1-eps
          LB        = LB,
          UB        = UB,
          #n.sim     = 500,
          n.restarts= 1,
          rseed     = 123,
          control   = list(trace = 1),
          data      = as.numeric(train_rets))
)

blg_fit_end_time <- Sys.time()
blg_fit_time_sec <- as.numeric(
  difftime(blg_fit_end_time, blg_fit_start_time, units = "secs")
)

print(fit_gosolnp_BG$par)         # fitted parameters

######################################################################
# 5 .  Hessian with tiny *relative* steps only -----------------------
######################################################################
H2 <- hessian(
  f       = negllh_BLG_Safe,              # SAFE wrapper again
  x       = fit_gosolnp_BG$par,
  method  = "Richardson",
  method.args = list(
    hess.d   = 0.0001, #0,         # no absolute part
    grad.d   = 0.1, #0
    hess.eps = 1e-6,       # relative step = 1e-6 × max(|θ_i|, 1)
    grad.eps = 1e-6,
    r        = 18, v = 2
  ),
  data = as.numeric(train_rets)
)

cov_mat2 <- solve(H2) #H

ses2 <- sqrt(abs(diag(cov_mat2)))

t_vals2 <- fit_gosolnp_BG$par / ses2 

df2         <- length(train_rets) - length(fit_gosolnp_BG$par) 

p_values_t2 <- 2 * pt(-abs(t_vals2), df = df2)


results2 <- data.frame(
  Parameter = c("ar1","ar2", "ma1", "ma2","alpha0","alpha1","beta1","gamma", "shape"),
  Estimate  = round(fit_gosolnp_BG$pars,3),
  Std.Error = round(ses2,3),
  t.value   = round(t_vals2,3),
  p.value   = round(p_values_t2,3)
)
print(results2)

logLik2  <- -fit_gosolnp_BG$values[3]     # objective = –LL
K2       <- length(fit_gosolnp_BG$par)     # number of estimated parameters
T2       <- length(train_rets)        # sample size

# 2. Raw AIC and SIC
AIC_raw2 <- -logLik2 + K2

# 3. “Per-obs” (normalized) AIC and SIC as reported in the paper
AIC_perObs2 <- AIC_raw2/(0.5*T2) #from built-in experiments

# 4. Print them out
cat("Raw AIC:       ", round(AIC_raw2, 4), "\n")
cat("Per-obs AIC:   ", round(AIC_perObs2, 4), "\n")

#######################################################

alpha1 <-  fit_gosolnp_BG$par[6]      # ARCH(1)
beta1  <-  fit_gosolnp_BG$par[7]      # GARCH(1)

## --- GARCH covariance-stationarity ---------------------------------
cat("alpha1 + beta1 :", round(alpha1 + beta1, 6), "\n")