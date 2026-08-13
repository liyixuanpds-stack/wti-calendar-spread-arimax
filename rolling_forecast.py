"""Rolling-window out-of-sample forecasting utilities."""

from __future__ import annotations

from typing import Type

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .models import ARIMAXModel, LinearHACModel


def rolling_forecast(
    df: pd.DataFrame,
    y_var: str,
    x_vars: list[str],
    start_oos_date: str,
    window: int = 800,
    model_class: Type = ARIMAXModel,
    model_kwargs: dict | None = None,
    scale_X: bool = True,
) -> dict:
    """
    Generate one-step-ahead forecasts using only information available
    before each forecast date.

    The scaler is re-fit inside every rolling training window, avoiding
    leakage from future feature distributions.
    """
    model_kwargs = model_kwargs or {}
    data = df[[y_var] + x_vars].dropna().sort_index()

    all_dates = data.index
    oos_dates = all_dates[all_dates >= pd.Timestamp(start_oos_date)]

    predictions: list[tuple[pd.Timestamp, float]] = []
    actuals: list[tuple[pd.Timestamp, float]] = []

    for current_date in oos_dates:
        idx = all_dates.get_loc(current_date)
        end_idx = idx - 1
        if end_idx < 0:
            continue

        start_idx = max(0, end_idx - window + 1)
        train_dates = all_dates[start_idx : end_idx + 1]

        train = data.loc[train_dates]
        X_train = train[x_vars]
        y_train = train[y_var]

        X_test = data.loc[[current_date], x_vars]
        y_true = float(data.loc[current_date, y_var])

        if scale_X:
            scaler = StandardScaler()
            X_train_used = pd.DataFrame(
                scaler.fit_transform(X_train),
                index=X_train.index,
                columns=X_train.columns,
            )
            X_test_used = pd.DataFrame(
                scaler.transform(X_test),
                index=X_test.index,
                columns=X_test.columns,
            )
        else:
            X_train_used = X_train
            X_test_used = X_test

        model = model_class(**model_kwargs).fit(y_train, X_train_used)
        y_hat = model.predict(X_test_used)
        y_hat_value = float(np.asarray(y_hat)[0])

        predictions.append((current_date, y_hat_value))
        actuals.append((current_date, y_true))

    y_pred = pd.Series(
        [value for _, value in predictions],
        index=[date for date, _ in predictions],
        name="y_pred",
    )
    y_true = pd.Series(
        [value for _, value in actuals],
        index=[date for date, _ in actuals],
        name="y_true",
    )

    y_naive_full = data[y_var].shift(1)
    eval_idx = (
        y_pred.dropna().index
        .intersection(y_true.dropna().index)
        .intersection(y_naive_full.dropna().index)
    )
    y_true_eval = y_true.loc[eval_idx]
    y_pred_eval = y_pred.loc[eval_idx]
    y_naive_eval = y_naive_full.loc[eval_idx]

    performance = {
        "n_oos": len(eval_idx),
        "model": {
            "r2": r2_score(y_true_eval, y_pred_eval),
            "mae": mean_absolute_error(y_true_eval, y_pred_eval),
            "rmse": np.sqrt(mean_squared_error(y_true_eval, y_pred_eval)),
        },
        "naive": {
            "r2": r2_score(y_true_eval, y_naive_eval),
            "mae": mean_absolute_error(y_true_eval, y_naive_eval),
            "rmse": np.sqrt(mean_squared_error(y_true_eval, y_naive_eval)),
        },
    }

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_pred_naive": y_naive_full,
        "performance": performance,
    }


def directional_accuracy(
    y_true: pd.Series,
    y_pred: pd.Series,
    naive: pd.Series,
    extreme_quantile: float = 0.90,
) -> dict:
    """Evaluate the sign of one-period spread changes."""
    idx = y_true.index.intersection(y_pred.index).intersection(naive.dropna().index)
    actual_change = y_true.loc[idx].diff()
    pred_change = y_pred.loc[idx] - y_true.loc[idx].shift(1)
    naive_change = naive.loc[idx] - y_true.loc[idx].shift(1)

    valid = actual_change.dropna().index
    actual_change = actual_change.loc[valid]
    pred_change = pred_change.loc[valid]
    naive_change = naive_change.loc[valid]

    model_hit = (np.sign(pred_change) == np.sign(actual_change))
    naive_hit = (np.sign(naive_change) == np.sign(actual_change))

    threshold = actual_change.abs().quantile(extreme_quantile)
    extreme = actual_change.abs() >= threshold

    return {
        "n": int(len(actual_change)),
        "model_hit_rate": float(model_hit.mean()),
        "naive_hit_rate": float(naive_hit.mean()),
        "extreme_threshold": float(threshold),
        "extreme_n": int(extreme.sum()),
        "model_extreme_hit_rate": float(model_hit[extreme].mean()),
        "naive_extreme_hit_rate": float(naive_hit[extreme].mean()),
    }
