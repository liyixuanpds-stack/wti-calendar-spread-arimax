# Methodology

## 1. Target

The target is the one-week-ahead WTI calendar spread between the second and first nearby futures contracts:

```text
CL2_CL1_spread_forward
```

A positive / widening value corresponds to a different term-structure state than a negative / narrowing value, so the target is economically relevant for roll timing and spread-risk management.

## 2. Frequency

The original project compared daily, weekly and monthly signal strength and chose **weekly frequency** as a balance between sample size and economic predictability.

## 3. Models

### Linear HAC

A predictive regression:

\[
y_t = \beta_0 + \beta^\prime X_t + \varepsilon_t
\]

with Newey–West/HAC covariance estimates.

### ARIMAX(1,0,1)

\[
y_t = \alpha + \phi y_{t-1} + \theta \varepsilon_{t-1}
      + \beta^\prime X_t + \varepsilon_t
\]

The AR and MA terms capture persistence in the spread while the exogenous regressors allow macro and oil-market fundamentals to tilt the forecast.

## 4. Rolling out-of-sample design

The original coursework used an **800-week rolling estimation window**. For each OOS date, only historical observations were used to estimate the model and generate a one-step-ahead forecast.

The public code preserves that temporal ordering and fits the feature scaler only on each training window.

## 5. Forecast evaluation

The original analysis reported:

- out-of-sample R²
- MAE
- RMSE
- overall directional accuracy
- directional accuracy for the largest 10% of spread moves

The naïve benchmark is:

\[
\widehat{y}^{naive}_t = y_{t-1}
\]

## 6. Trading rule

The strategy uses the forecasted change relative to the last observed spread and normalises it by recent spread volatility.

The public implementation includes:

- long / short entries from the z-score signal;
- a high-volatility regime filter;
- minimum and maximum holding periods;
- signal-based exits;
- stop-loss and take-profit rules;
- cooldown after exit;
- drawdown and summary metrics.

## 7. Caveats

The original coursework explicitly noted that the backtest did not fully model:

- transaction costs;
- margin constraints;
- contract rollover;
- a dedicated volatility model.

In addition, strategy parameters were selected via grid search on the historical backtest, which can overstate expected out-of-sample performance. A production-grade extension would use a nested train/validation/test design and explicit execution-cost modelling.
