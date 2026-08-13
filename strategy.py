"""Rule-based spread-trading framework used with ARIMAX forecasts."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd


REPORTED_BEST_PARAMS = {
    "entry_z": 1.0,
    "exit_z": 0.4,
    "vol_lookback": 15,
    "min_hold": 3,
    "max_hold": 20,
    "stop_mult": 1.5,
    "tp_mult": 3.0,
}


def compute_drawdown(equity: pd.Series) -> tuple[pd.Series, float]:
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    return drawdown, float(drawdown.min())


def run_strategy(
    y_true: pd.Series,
    y_pred: pd.Series,
    entry_z: float = 1.0,
    exit_z: float = 0.3,
    vol_lookback: int = 20,
    vol_regime_lookback: int = 52,
    vol_regime_pct: float = 0.95,
    min_hold: int = 2,
    max_hold: int = 26,
    stop_mult: float = 2.0,
    tp_mult: float = 3.0,
    cooldown_bars: int = 2,
    initial_index: float = 100.0,
    periods_per_year: int = 52,
) -> dict:
    """
    Long/short CL2-CL1 based on the volatility-normalised forecasted move.

    Notes
    -----
    - y_pred[t] must be generated using information available through t-1.
    - Returns are expressed in spread units, matching the original coursework logic.
    - No transaction costs, margin or rollover effects are included.
    """
    idx = y_true.index.intersection(y_pred.index)
    y_true = y_true.loc[idx].copy()
    y_pred = y_pred.loc[idx].copy()

    spread_change = y_true.diff()
    spread_vol = spread_change.rolling(vol_lookback).std()

    regime_vol = spread_change.rolling(vol_regime_lookback).std()
    regime_threshold = regime_vol.quantile(vol_regime_pct)

    expected_change = y_pred - y_true.shift(1)
    signal_z = expected_change / spread_vol

    n = len(idx)
    positions = [None] * n
    long_entry = [False] * n
    short_entry = [False] * n
    exit_mark = [False] * n

    in_position = False
    current_position = None
    holding_period = 0
    entry_price = None
    entry_vol = None
    cooldown = 0

    for i in range(1, n):
        sig_i = signal_z.iloc[i]
        vol_i = spread_vol.iloc[i]
        reg_vol_i = regime_vol.iloc[i]
        price_i = y_true.iloc[i]

        if cooldown > 0:
            cooldown -= 1

        if in_position:
            holding_period += 1
            exit_trade = False

            if current_position == "Long":
                pnl = price_i - entry_price
                if pnl >= tp_mult * entry_vol:
                    exit_trade = True
                if pnl <= -stop_mult * entry_vol:
                    exit_trade = True
                if pd.notna(sig_i) and sig_i < exit_z:
                    exit_trade = True

            elif current_position == "Short":
                pnl = entry_price - price_i
                if pnl >= tp_mult * entry_vol:
                    exit_trade = True
                if pnl <= -stop_mult * entry_vol:
                    exit_trade = True
                if pd.notna(sig_i) and sig_i > -exit_z:
                    exit_trade = True
            else:
                raise ValueError(f"Unexpected position: {current_position}")

            if holding_period >= max_hold:
                exit_trade = True

            if exit_trade and holding_period >= min_hold:
                exit_mark[i] = True
                current_position = None
                in_position = False
                holding_period = 0
                entry_price = None
                entry_vol = None
                cooldown = cooldown_bars

        if not in_position and cooldown == 0:
            can_trade = (
                pd.notna(sig_i)
                and pd.notna(vol_i)
                and vol_i > 0
                and pd.notna(reg_vol_i)
                and reg_vol_i <= regime_threshold
            )

            if can_trade and sig_i > entry_z:
                in_position = True
                current_position = "Long"
                entry_price = price_i
                entry_vol = vol_i
                long_entry[i] = True

            elif can_trade and sig_i < -entry_z:
                in_position = True
                current_position = "Short"
                entry_price = price_i
                entry_vol = vol_i
                short_entry[i] = True

        positions[i] = current_position

    positions_series = pd.Series(positions, index=idx, name="position")

    strategy_returns = []
    for i in range(1, n):
        previous_position = positions[i - 1]
        if previous_position == "Long":
            pnl = y_true.iloc[i] - y_true.iloc[i - 1]
        elif previous_position == "Short":
            pnl = y_true.iloc[i - 1] - y_true.iloc[i]
        else:
            pnl = 0.0
        strategy_returns.append(pnl)

    ret_index = idx[1:]
    strategy_returns = pd.Series(
        strategy_returns, index=ret_index, name="strategy_returns"
    )
    buy_hold_returns = y_true.diff().iloc[1:].rename("buy_hold_returns")

    equity_strategy = initial_index + strategy_returns.cumsum()
    equity_buy_hold = initial_index + buy_hold_returns.cumsum()

    total_return = float(equity_strategy.iloc[-1] / initial_index - 1.0)
    n_periods = len(strategy_returns)
    annual_return = (
        (1.0 + total_return) ** (periods_per_year / n_periods) - 1.0
        if n_periods > 0
        else 0.0
    )
    annual_vol = float(strategy_returns.std() * np.sqrt(periods_per_year))
    drawdown, max_drawdown = compute_drawdown(equity_strategy)
    calmar = (
        annual_return / abs(max_drawdown)
        if max_drawdown < 0
        else np.nan
    )

    return {
        "positions": positions_series,
        "strategy_returns": strategy_returns,
        "buy_hold_returns": buy_hold_returns,
        "equity_strategy": equity_strategy,
        "equity_buy_hold": equity_buy_hold,
        "drawdown": drawdown,
        "signal_z": signal_z,
        "long_entries": pd.Series(long_entry, index=idx),
        "short_entries": pd.Series(short_entry, index=idx),
        "exits": pd.Series(exit_mark, index=idx),
        "metrics": {
            "total_return": total_return,
            "annual_return": annual_return,
            "annual_vol": annual_vol,
            "max_drawdown": max_drawdown,
            "calmar": calmar,
        },
    }


def grid_search_strategy(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> tuple[dict, dict]:
    """
    Reproduce the parameter grid documented in the coursework code.

    Warning: selecting parameters on the same historical period used to report
    performance can overfit. Use a separate validation/test design for serious
    research or live deployment.
    """
    entry_z_grid = [0.7, 1.0, 1.3, 1.6]
    exit_z_grid = [0.1, 0.25, 0.4]
    vol_lookback_grid = [15, 20, 30]
    min_hold_grid = [1, 2, 3]
    max_hold_grid = [20, 26, 40]
    stop_grid = [1.5, 2.0, 2.5]
    take_profit_grid = [2.0, 3.0, 4.0]

    best_score = -np.inf
    best_params = {}
    best_result = {}

    for params in product(
        entry_z_grid,
        exit_z_grid,
        vol_lookback_grid,
        min_hold_grid,
        max_hold_grid,
        stop_grid,
        take_profit_grid,
    ):
        entry_z, exit_z, vol_lb, min_hold, max_hold, stop_mult, tp_mult = params
        if max_hold <= min_hold:
            continue

        result = run_strategy(
            y_true,
            y_pred,
            entry_z=entry_z,
            exit_z=exit_z,
            vol_lookback=vol_lb,
            min_hold=min_hold,
            max_hold=max_hold,
            stop_mult=stop_mult,
            tp_mult=tp_mult,
        )

        m = result["metrics"]
        # Mirrors the original coursework objective:
        score = m["annual_return"] - 0.5 * abs(m["max_drawdown"])

        if score > best_score:
            best_score = score
            best_params = {
                "entry_z": entry_z,
                "exit_z": exit_z,
                "vol_lookback": vol_lb,
                "min_hold": min_hold,
                "max_hold": max_hold,
                "stop_mult": stop_mult,
                "tp_mult": tp_mult,
            }
            best_result = result

    return best_params, best_result
