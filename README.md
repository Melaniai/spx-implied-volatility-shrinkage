# S&P 500 Implied Volatility: Conditional Out-of-Sample Shrinkage

A reproducible research implementation comparing four estimators of the relationship between contemporaneous S&P 500 log returns and changes in implied volatility across a 13-point strike-to-spot grid.

## Estimators

- Separate OLS slopes with moneyness-specific intercepts
- Pooled OLS slope with moneyness-specific intercepts
- Rolling historical cross-validation (one common shrinkage weight)
- Adaptive moment-based empirical-Bayes shrinkage

Three diagnostic alternatives are also exported: a frozen common weight, covariance-adjusted EB and full-covariance plug-in EB.

## Method

- Primary tenor: 3 months
- Rolling training window: 500 trading days
- Refit frequency: every 20 trading days
- Conditional evaluation: *observed same-day index returns* are explanatory inputs
- Loss: pooled lagged Black–Scholes–Merton vega-squared-weighted mean squared error
- Inference: paired Newey–West/HAC tests, 20-day circular block-bootstrap confidence intervals, Holm correction for two main hypothesis tests
- Robustness: matched test dates **and** model-refit dates across training windows of 250, 500 and 750 trading days and tenors of 1, 3, 6 and 12 months

## Setup

Requires Python 3.10+ and an authorized copy of the `AllData*.xlsx` dataset, located next to `shrinkage.py` or specified with `--input`.

```powershell
python -m pip install -r requirements.txt
python .\shrinkage.py
```

Optional commands:

```powershell
python .\shrinkage.py --self-test
python .\shrinkage.py --input "AllData(2).xlsx" --output results
```

## Output

Seven publication-oriented white-background charts are exported in PDF, PNG and SVG formats. Eight CSV tables and `run_manifest.json` document the model losses, paired tests, regimes, matched robustness, daily loss numerators, and descriptive interval estimates.

## Interpretation

This analysis evaluates out-of-sample *conditional relationships*, not ex-ante implied-volatility forecasts or trading profitability. Vega weighting approximates theoretical price sensitivity; it is not realized P&L. Confidence intervals across individual strikes and regimes are exploratory, and the 2008–2009 observations represent one historical stress episode. The analysis and its model choices were not preregistered. The supplied dataset is not redistributed in this repository.
