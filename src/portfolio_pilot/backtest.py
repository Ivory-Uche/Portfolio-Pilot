"""Drift-aware portfolio backtest (strictly no look-ahead) and performance metrics."""
import numpy as np
import pandas as pd


def rebalance_dates(index, schedule="quarterly"):
    """Return the sorted DatetimeIndex of rebalance dates within `index`.

    `schedule` may be `"monthly"`, `"quarterly"`, `"annual"`, or an explicit iterable of dates.
    The first date in `index` is always included so the portfolio is initialised on day 0.
    """
    idx = pd.DatetimeIndex(index).sort_values()
    if len(idx) == 0:
        raise ValueError("index must be non-empty.")

    if isinstance(schedule, str):
        if schedule == "monthly":
            keys = pd.Index(zip(idx.year, idx.month))
        elif schedule == "quarterly":
            keys = pd.Index(zip(idx.year, (idx.month - 1) // 3))
        elif schedule == "annual":
            keys = pd.Index(idx.year)
        else:
            raise ValueError(f"Unknown rebalance schedule: {schedule!r}")
        first_mask = ~keys.duplicated(keep="first")
        return idx[first_mask]

    chosen = pd.DatetimeIndex(schedule).intersection(idx)
    return chosen.union(idx[:1]).sort_values()


def history_window(returns, as_of_date, window="expanding", window_days=None):
    """Return strictly prior rows (`index < as_of_date`) using an expanding or rolling window."""
    past = returns.loc[returns.index < pd.Timestamp(as_of_date)]
    if window == "expanding":
        return past
    if window == "rolling":
        if window_days is None or window_days < 2:
            raise ValueError("window_days >= 2 is required when window='rolling'.")
        return past.iloc[-int(window_days):]
    raise ValueError(f"Unknown estimation window: {window!r}")


def run_backtest(
    weight_rule,
    returns,
    eval_start=None,
    eval_end=None,
    schedule="quarterly",
    window="expanding",
    min_history_days=252,
    window_days=None,
    cost_bps=0.0,
    fallback_rule=None,
):
    """Simulate a portfolio over `[eval_start, eval_end]` using `returns` (daily simple returns).

    - No look-ahead: weights on rebalance date `t` see only `returns.loc[returns.index < t]`.
    - Drift: between rebalances, weights drift with asset returns and reset on the next rebalance date.
    - Costs: on rebalance dates after initial formation, `cost_bps` is charged per unit of traded weight
      (`sum_i |w_target_i - w_drifted_i|`); one-way turnover is `0.5 * sum_i |w_target_i - w_drifted_i|`.
    """
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a non-empty DataFrame of daily simple returns.")
    if cost_bps < 0:
        raise ValueError("cost_bps must be non-negative.")

    ret = returns.sort_index()
    eval_slice = ret.loc[eval_start:eval_end]
    if eval_slice.empty:
        raise ValueError("Evaluation slice is empty; check eval_start and eval_end.")

    reb_set = set(rebalance_dates(eval_slice.index, schedule=schedule))
    cols = list(ret.columns)
    n_days, n_assets = len(eval_slice), len(cols)

    port_ret = np.zeros(n_days, dtype=float)
    one_way_turnover = np.zeros(n_days, dtype=float)
    daily_w = np.zeros((n_days, n_assets), dtype=float)
    reb_records = []
    reb_idx = []

    drifted = None
    eff_window_days = min_history_days if (window == "rolling" and window_days is None) else window_days

    for i, (dt, r_day_series) in enumerate(eval_slice.iterrows()):
        if dt in reb_set or drifted is None:
            past = history_window(ret, dt, window=window, window_days=eff_window_days)
            if len(past) < min_history_days:
                if fallback_rule is None:
                    raise ValueError(
                        f"Rebalance on {dt.date()} has {len(past)} prior days, fewer than min_history_days={min_history_days}."
                    )
                target_s = fallback_rule(past)
            else:
                target_s = weight_rule(past)

            target = target_s.reindex(cols).to_numpy(dtype=float)
            if (target < -1e-9).any() or not np.isclose(target.sum(), 1.0, atol=1e-6):
                raise ValueError(f"Invalid target weights on {dt.date()}: sum={target.sum():.8f}")
            target = np.clip(target, 0.0, None)
            target /= target.sum()

            if drifted is None:
                traded = 0.0
            else:
                traded = float(np.abs(target - drifted).sum())
            one_way_turnover[i] = 0.5 * traded
            cost_drag = (cost_bps / 10_000.0) * traded
            w_start = target
            reb_idx.append(dt)
            reb_records.append(w_start.copy())
        else:
            w_start = drifted
            cost_drag = 0.0

        daily_w[i] = w_start
        r_vec = r_day_series.to_numpy(dtype=float)
        gross = float(w_start @ r_vec)
        port_ret[i] = (1.0 - cost_drag) * (1.0 + gross) - 1.0
        drifted = w_start * (1.0 + r_vec) / (1.0 + gross)

    ret_series = pd.Series(port_ret, index=eval_slice.index, name="portfolio_return")
    wealth = (1.0 + ret_series).cumprod().rename("wealth")
    return {
        "returns": ret_series,
        "wealth": wealth,
        "rebalance_weights": pd.DataFrame(reb_records, index=pd.DatetimeIndex(reb_idx, name="date"), columns=cols),
        "daily_weights": pd.DataFrame(daily_w, index=eval_slice.index, columns=cols),
        "turnover": pd.Series(one_way_turnover, index=eval_slice.index, name="one_way_turnover"),
    }


def max_drawdown(daily_returns):
    """Worst peak-to-trough drop of cumulative portfolio value (starting from 1.0 at t=0)."""
    r = np.asarray(daily_returns, dtype=float)
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + r)))
    peaks = np.maximum.accumulate(wealth)
    drawdowns = wealth / peaks - 1.0
    return float(drawdowns.min())


def portfolio_metrics(daily_returns, turnover=None, risk_free_rate=0.0, trading_days_per_year=252):
    """Compute compounded annualised return, annualised vol, Sharpe, max drawdown, and annualised turnover."""
    r = pd.Series(daily_returns).dropna().to_numpy(dtype=float)
    n = len(r)
    if n == 0:
        raise ValueError("daily_returns must contain at least 1 observation.")

    total_growth = float(np.prod(1.0 + r))
    ann_return = total_growth ** (trading_days_per_year / n) - 1.0
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(trading_days_per_year)) if n > 1 else 0.0
    sharpe = float((ann_return - risk_free_rate) / ann_vol) if ann_vol > 0 else np.nan
    mdd = max_drawdown(r)

    if turnover is None:
        ann_turnover = np.nan
    else:
        t_arr = np.asarray(turnover, dtype=float)
        ann_turnover = float(t_arr.sum() * (trading_days_per_year / n))

    return {
        "ann_return": float(ann_return),
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "ann_turnover": ann_turnover,
        "end_value_100": round(100.0 * total_growth, 4),
    }
