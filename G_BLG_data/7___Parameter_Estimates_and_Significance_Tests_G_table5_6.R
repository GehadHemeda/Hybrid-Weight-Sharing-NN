#=======================GARCH estimation==========================================
spec_tpl <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = c(1,1)),
  mean.model     = list(armaOrder = c(2,2), include.mean = FALSE),
  distribution.model = "std")

## Parameter order we are going to optimise:
pnames <- c("ar1","ar2","ma1","ma2","omega","alpha1","beta1", "shape")

nll <- function(par, y, spec){
  names(par) <- pnames
  setfixed(spec) <- as.list(par)          # inject current trial values
  ff <- try(ugarchfilter(spec, data = y), silent = TRUE)
  if(inherits(ff,"try-error") || !is.finite(likelihood(ff))) return(1e9)
  -likelihood(ff)                                 # gosolnp *minimises*
}

ineq <- function(par, ...){
  a <- par[6];  b <- par[7]
  df_G <- par[8]
  kappa_G <- 3 * (df_G - 2) / (df_G - 4)
  val <- c(a+b, kappa_G*a^2 + 2*a*b + b^2)
  val[!is.finite(val)] <- 1e6
  val
}

eps   <- 1e-3
LB <- c(-5, -3, -3, -5, 2.2e-16, 0, 0,2.1)     
UB <- c(5,  3,  3,    5,    1.7e-1, 1, 1,100)

garch_fit_start_time <- Sys.time()

fit <- gosolnp(
  #pars     = start,
  fun      = nll,
  y        = train_rets,
  spec     = spec_tpl,
  ineqfun  = ineq,
  ineqLB   = c(0, 0),
  ineqUB   = c(1-eps, 1-eps),
  LB       = LB,
  UB       = UB,
  rseed = 123,
  n.sim = 20000,
  n.restarts = 1,
  control  = list(trace = 1))

garch_fit_end_time <- Sys.time()
garch_fit_time_sec <- as.numeric(
  difftime(garch_fit_end_time, garch_fit_start_time, units = "secs")
)

fit$pars      # final parameter vector (satisfies both inequalities)
safe_nll <- function(par) nll(par, y = as.numeric(train_rets), spec = spec_tpl)

H_G <- numDeriv::hessian(
  f      = safe_nll,
  x      = fit$pars,
  method = "Richardson",
  method.args = list(
    hess.d   = 0.0001,         # no absolute part
    grad.d   = 0.1, 
    hess.eps = 1e-6,       # relative step = 1e-6 × max(|θ_i|, 1)
    grad.eps = 1e-6,
    r        = 10, v = 2
  )
)

eigen(H_G, symmetric = TRUE)$values

cov_mat <- solve(H_G) #H

ses <- sqrt(abs(diag(cov_mat)))

t_vals <- fit$par / ses 

df         <- length(train_rets) - length(fit$par)

p_values_t <- 2 * pt(-abs(t_vals), df = df)


results <- data.frame(
  Parameter = c("ar1","ar2", "ma1", "ma2","alpha0","alpha1","beta1","shape"),
  Estimate  = round(fit$pars, 3),
  Std.Error = round(ses,3),
  t.value   = round(t_vals,3),
  p.value   = round(p_values_t,3)
)
print(results)

logLik  <- -fit$values[3]     # objective = –LL
K       <- length(fit$par)     # number of estimated parameters
T       <- length(train_rets)        # sample size

# 2. Raw AIC and SIC
AIC_raw <- -logLik + K

# 3. “Per-obs” (normalized) AIC and SIC as reported in the paper
AIC_perObs <- AIC_raw/(0.5*T) #from built-in experiments

# 4. Print them out
cat("Raw AIC:       ", round(AIC_raw, 4), "\n")
cat("Per-obs AIC:   ", round(AIC_perObs, 4), "\n")

alpha1 <-  fit$par[6]      # ARCH(1)
beta1  <-  fit$par[7]      # GARCH(1)

cat("alpha1 + beta1 :", round(alpha1 + beta1, 6), "\n")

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
