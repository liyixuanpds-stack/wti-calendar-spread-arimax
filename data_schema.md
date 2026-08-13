# Data

The original Imperial coursework dataset is **not redistributed** in this public portfolio package.

To run the forecasting framework, provide a weekly `pandas.DataFrame` indexed by date. The original target was:

```text
CL2_CL1_spread_forward
```

A representative ARIMAX feature set from the project was:

```text
CPI YOY %
Weekly change in Crude Stock
d_RigCount
CRKS321C Index
d_log_IndustrialProduction
VIX
```

The broader research pipeline also considered transformed macro / oil variables such as rates, Brent–WTI spreads, production, Baltic Dry Index, gasoline, hedging pressure, DXY and equity-market returns.

Before running the model:

1. align all source series to weekly frequency;
2. preserve chronological order;
3. transform non-stationary variables as appropriate;
4. avoid using future information in feature construction;
5. keep the final target and regressors free of missing observations for each rolling window.

Do not commit licensed or course-provided datasets to a public repository unless you have explicit permission.
