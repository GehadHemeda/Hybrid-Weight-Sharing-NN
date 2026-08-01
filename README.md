# GARCH, BL-GARCH, and Hybrid Neural Volatility Forecasting

Reproducibility materials for the study **“A Comparative Study of GARCH, BL-GARCH, and Hybrid Weight-Sharing Neural Networks for Volatility Forecasting in the Stock Market.”**

The repository contains the R and Python code and the generated result workbooks used to evaluate GARCH, BL-GARCH, LSTM, Universal Transformer-style encoder (UT-encoder), hybrid GARCH/BL-GARCH variants, and Parkinson-volatility ablation controls for daily S&P 500 volatility forecasting.

## Repository structure

- `G_BLG_data/`: data download, descriptive tests, ARMA selection, GARCH/BL-GARCH estimation, diagnostics, and fixed-origin forecasts.
- `LSTM/`: standalone, hybrid, Parkinson-control, grid-search, Final60, and Refit80 LSTM scripts.
- `UT/`: UT-encoder Python implementation and corresponding R experiment scripts.
- `dm/`: pairwise Diebold-Mariano tests.
- `regime/`: calm-versus-volatile regime-conditional analysis.
- `results/`: generated Excel workbooks used for the reported tables and robustness analyses.
- `00_prepare_data_and_garch.R`: sources scripts 1-12 in the required order.
- `R-packages.txt` and `requirements.txt`: software dependencies.

## Data and experimental design

- Asset: S&P 500 index (`^GSPC`) downloaded through Yahoo Finance using `quantmod`.
- Observed sample: 2 January 2018 to 29 April 2025.
- Observed prices: 1,841.
- Return observations: 1,840.
- Target: Garman-Klass volatility on the standard-deviation scale.
- Econometric mean specification: ARMA(2,2).
- GARCH and BL-GARCH use a static 80/20 split.
- GARCH and BL-GARCH estimation sample: 3 January 2018 to 7 November 2023, 1,472 observations.
- Common test sample: 8 November 2023 to 29 April 2025, 368 observations.
- Econometric forecasts: fixed-origin one-step-ahead forecasts without rolling or expanding re-estimation.
- Original neural protocol: 60% training, 20% validation, and 20% untouched test.
- Refit protocol: selected hyperparameters held fixed and models refitted on the first 80%, followed by evaluation on the final 20%.
- Standalone LSTM and UT-encoder inputs: lagged returns and lagged Garman-Klass volatility.
- Hybrid and Parkinson-control inputs: the two standalone inputs plus GARCH, BL-GARCH, or Parkinson volatility.
- Grid search: Seed 123 only.
- Final neural results: 10 independent runs using Seeds 123-132.
- Training: 30 fixed epochs, batch size 32, no early stopping.
- Scaling statistics are computed from the relevant training sample only.
- Pairwise DM tests report two-sided raw p-values for MAE and MSE loss differentials.
- Regimes are assigned ex post using the median realized Garman-Klass volatility within the common test window.

## Software setup

### R

Install the packages listed in `R-packages.txt`. For example:

```r
pkgs <- readLines("R-packages.txt")
install.packages(pkgs)
```

Some packages may require compatible R, TensorFlow, Keras, Python, and PyTorch versions.

Warnings stating that a package was built under a different minor R version are not necessarily errors. Continue only if the script completes and no `Error` message is returned.

### Python

Create the required Python environment and install:

```bash
pip install -r requirements.txt
```

Before running a neural-model family, point `reticulate` to the correct Python interpreter before loading `reticulate`, TensorFlow, Keras, or PyTorch.

Example:

```r
Sys.setenv(
  RETICULATE_PYTHON = "C:/path/to/python.exe"
)
```

`reticulate` can initialize only one Python interpreter in an R session. If the LSTM and UT scripts use different Python environments, the R session must be restarted before switching from LSTM to UT.

## Reproduction order

Run all commands from the repository root. Do not run the scripts while the working directory is inside `G_BLG_data/`, `LSTM/`, `UT/`, `dm/`, or `regime/`.

On Windows:

```r
setwd("C:/path/to/Hybrid-Weight-Sharing-NN-GitHub-Upload")
getwd()
```

The returned working directory must be the repository root.

### 1. Prepare the data and econometric forecasts

Start a fresh R session and run:

```r
setwd("C:/path/to/Hybrid-Weight-Sharing-NN-GitHub-Upload")
source("00_prepare_data_and_garch.R")
```

This downloads the data, constructs returns and volatility proxies, estimates the ARMA-GARCH and ARMA-BL-GARCH models, and creates the common objects and forecast inputs required by the neural scripts.

Keep this R session open while running the LSTM scripts.

### 2. Run the LSTM scripts

Run the LSTM scripts in numerical order from scripts 13-21.

For a quick local check without rerunning all 10-Seed experiments:

```r
source("LSTM/13_Grid_search_LSTM_single_seed_clean__ok.R")
```

The grid-search workbook should be written to:

```text
results/grid_search/LSTM_Standalone_Grid_Seed123.xlsx
```

For complete reproduction, continue with scripts 14-21 in numerical order.

### 3. Restart R before running UT

After completing the LSTM scripts, restart the R session before running any UT script.

In RStudio:

```text
Session > Restart R
```

This step is required when LSTM and UT use different Python environments. A Python interpreter already initialized by TensorFlow or Keras cannot be replaced by another interpreter in the same R session.

Restarting R clears the objects created by `00_prepare_data_and_garch.R`. Therefore, after the restart, reset the repository working directory, select the UT Python interpreter, and rerun the preparation script.

```r
setwd("C:/path/to/Hybrid-Weight-Sharing-NN-GitHub-Upload")

Sys.setenv(
  RETICULATE_PYTHON = "C:/path/to/UT-python.exe"
)

source("00_prepare_data_and_garch.R")
```

Do not rely on an automatically restored `.RData` workspace. Recreating the required objects explicitly is the reproducible procedure.

### 4. Run the UT scripts

For a quick single-Seed check:

```r
source("UT/22_Grid_search_UT_single_seed_clean.___ok.R")
```

The grid-search workbook should be written to:

```text
results/grid_search/UT_Standalone_Grid_Seed123.xlsx
```

For complete reproduction, continue with scripts 23-30 in numerical order.

The file `UT/ut_learnedDepth_convCausal_10Seeds.py` is sourced automatically by the UT R scripts.

### 5. Run the statistical tests

After all required neural workbooks are available under `results/final_evaluation/`, run:

```r
source("dm/31_DM_Full_Final60_with_LSTM_UT_Parkinson_Clean___ok.R")
source("dm/32_DM_Full_Refit80_with_LSTM_UT_Parkinson_Clean____ok.R")
```

The outputs are written to:

```text
results/statistical_tests/
```

### 6. Run the regime analyses

```r
source("regime/33_Regime_Conditional_Final60_with_LSTM_UT_Parkinson_Clean___ok.R")
source("regime/34_Regime_Conditional_Refit80_with_LSTM_UT_Parkinson_Clean___ok.R")
```

The outputs are written to:

```text
results/regime_analysis/
```

## Output locations

Generated files are written under the repository-level `results/` directory:

```text
results/
├── final_evaluation/
├── forecast_inputs/
├── grid_search/
├── regime_analysis/
└── statistical_tests/
```

All scripts must be run from the repository root because the project paths are based on:

```r
project_dir <- normalizePath(getwd())
```

Running a script from another working directory can redirect its outputs to an unintended `results/` folder.

The repository also includes the generated workbooks used in the revised manuscript so that the reported tables can be inspected without rerunning the computationally intensive 10-Seed neural experiments.

## Notes

- GARCH and BL-GARCH forecasts are generated using a fixed-origin one-step-ahead recursion from a single 80% estimation fit, without rolling or expanding re-estimation.
- All forecasts and evaluation metrics are on the standard-deviation scale, not the variance scale.
- The Parkinson variants provide non-GARCH ablation controls with an equivalent third volatility feature.
- Final60 and Refit80 are separate evaluation protocols and should not be mixed.
- Scripts 13 and 22 are single-Seed grid-search scripts. Scripts 14-21 and 23-30 run the final 10-Seed experiments.
- Do not change Seeds, hyperparameters, data splits, scaling rules, model equations, or output names when reproducing the reported results.
- Minor numerical differences can arise across operating systems or library versions despite fixed Seeds and deterministic settings.

## Authors

Gehad Gamal Mohamed Ahmed, Mahmoud Mohamed Hassan Gabr, and Osama Abdelaziz Hussein.
