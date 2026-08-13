# WTI Calendar Spread Forecasting with ARIMAX

A portfolio reconstruction of an Imperial College Business School **Financial Econometrics** group project on forecasting the weekly WTI **CL2–CL1 calendar spread** and translating forecasts into a rule-based spread-trading framework.

> **Authorship note**
>
> The original coursework was completed by **Group 4 (five students, including Yixuan Li)**. This repository is a cleaned portfolio presentation/reconstruction and **does not imply sole authorship of the original group submission**. The original coursework PDF, student IDs, and raw course dataset are intentionally not redistributed here.

## Project question

Can economically interpretable macro and oil-market variables improve one-week-ahead forecasts of the WTI CL2–CL1 spread relative to a simple persistence benchmark?

The original project compared:

- a static **Linear HAC predictive regression**;
- an **ARIMAX(1,0,1)** model using the same exogenous drivers; and
- a naïve benchmark that carries forward the previous week's spread.

Both econometric models were estimated using an **800-week rolling window**, generating genuine one-step-ahead out-of-sample forecasts from 2015 onward.

## Economic features

The original analysis considered indicators linked to oil storage, supply/demand and risk appetite, including:

- CPI inflation
- weekly change in crude inventories
- rig-count changes
- 3–2–1 crack spread
- industrial-production growth
- VIX
- a crisis indicator

The broader source dataset also contained rates, Brent–WTI differentials, production, hedging pressure, the dollar and equity-market variables.

## Main findings from the original coursework

| Metric | ARIMAX | Naïve benchmark |
|---|---:|---:|
| OOS R² | 0.804 | 0.814 |
| MAE | 0.2190 | 0.2047 |
| RMSE | 0.4273 | 0.4162 |
| Overall directional hit rate | 47.3% | 40.7% |
| Extreme-move hit rate | 57.1% | 53.1% |

The static HAC model was materially weaker for level forecasts, but achieved a higher overall directional hit rate. ARIMAX therefore served as a compromise: it nearly matched the naïve benchmark on level accuracy while retaining links to interpretable fundamentals.

## Trading framework

The original project converted ARIMAX forecasts into a volatility-normalised signal:

\[
z_t = \frac{\widehat{\Delta y_t}}{\widehat{\sigma_t}}
\]

A position was opened when the forecast signal exceeded an entry threshold and a volatility-regime filter permitted trading. Positions were closed when the signal weakened, the maximum holding period was reached, or stop-loss / take-profit rules were triggered.

The best parameter set reported in the original coursework output was:

```text
entry_z      = 1.0
exit_z       = 0.4
vol_lookback = 15
min_hold     = 3
max_hold     = 20
stop_mult    = 1.5
tp_mult      = 3.0
```

Reported strategy statistics for 2015–2024:

| Metric | Reported value |
|---|---:|
| Total return | 12.64% |
| Annualised return | 1.25% |
| Maximum drawdown | -1.15% |
| Calmar ratio | 1.09 |

These figures are **coursework backtest results, not live performance**.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── README.md
├── docs/
│   └── methodology.md
└── src/
    ├── __init__.py
    ├── models.py
    ├── rolling_forecast.py
    └── strategy.py
```

## Important limitations

This public version deliberately does not include the original course dataset or raw group submission. The reported trading results also exclude several real-world implementation frictions, including **transaction costs, margin constraints and contract-roll effects**. The original project selected strategy parameters by grid search over the backtest period, so the results should not be interpreted as independently validated production performance.

## Running the code

Install the dependencies:

```bash
pip install -r requirements.txt
```

Then provide a weekly dataset matching the schema described in `data/README.md`. The modules in `src/` contain the cleaned modelling and strategy framework.

## Why this project matters

Calendar spreads are central to commodity-market structure because they reflect storage economics, inventory pressure, near-term scarcity and expectations about future supply and demand. The project combines interpretable econometrics, rolling out-of-sample testing and systematic trading logic in a setting directly relevant to commodity markets and sales & trading.
