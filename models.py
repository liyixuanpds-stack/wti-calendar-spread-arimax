"""Forecasting models used in the WTI calendar-spread portfolio reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX


@dataclass
class LinearHACModel:
    """OLS predictive regression with Newey-West/HAC covariance."""

    hac_lags: int = 4
    result: Any = None

    def fit(self, y_train: pd.Series, X_train: pd.DataFrame) -> "LinearHACModel":
        X_const = sm.add_constant(X_train, has_constant="add")
        model = sm.OLS(y_train, X_const)
        self.result = model.fit(
            cov_type="HAC",
            cov_kwds={"maxlags": self.hac_lags},
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.result is None:
            raise RuntimeError("Model must be fit before prediction.")
        X_const = sm.add_constant(X, has_constant="add")
        return self.result.predict(X_const)


@dataclass
class ARIMAXModel:
    """ARIMAX implemented through statsmodels SARIMAX."""

    order: tuple[int, int, int] = (1, 0, 1)
    result: Any = None

    def fit(self, y_train: pd.Series, X_train: pd.DataFrame) -> "ARIMAXModel":
        model = SARIMAX(
            endog=y_train,
            exog=X_train,
            order=self.order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.result = model.fit(disp=False)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.result is None:
            raise RuntimeError("Model must be fit before prediction.")
        forecast = self.result.get_forecast(steps=len(X), exog=X)
        return forecast.predicted_mean
