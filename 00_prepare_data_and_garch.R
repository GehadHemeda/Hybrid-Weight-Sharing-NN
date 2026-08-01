# Run the data preparation and GARCH/BL-GARCH scripts in their required order.
# Execute this file from the repository root in a fresh R session.

scripts <- c(
  "G_BLG_data/1__sp500_volatility_and_arma.R",
  "G_BLG_data/2___sp500_price_return_plot.R",
  "G_BLG_data/3___SP500_UnitRoot_ADF_Test.R",
  "G_BLG_data/4___table2_discriptive.R",
  "G_BLG_data/5___SP500_ARCH_LM_Test.R",
  "G_BLG_data/6___Parameter_Estimates_and_Significance_Tests_BLG_table5_6.R",
  "G_BLG_data/7___Parameter_Estimates_and_Significance_Tests_G_table5_6.R",
  "G_BLG_data/8___Table7_Weighted_Ljung_Box_Test_G.R",
  "G_BLG_data/9___Table7_Weighted_Ljung_Box_Test_BLG.R",
  "G_BLG_data/10___Table_8_Sign_Bias_G.R",
  "G_BLG_data/11___Table_8_Sign_Bias_BLG.R",
  "G_BLG_data/12___forecasting_with_G_BLG___ok.R"
)

for (script in scripts) {
  message("Running: ", script)
  source(script, local = .GlobalEnv)
}
