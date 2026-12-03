"""Tests for the portfolio backtest engine and performance metrics (backtest.py)."""
import numpy as np
import pandas as pd
import pytest

from portfolio_pilot import clean, features, split
from portfolio_pilot.backtest import (
    history_window,
    max_drawdown,
    portfolio_metrics,
    rebalance_dates,
    run_backtest,
)
from portfolio_pilot.config import load_config
from portfolio_pilot.hrp import log_to_simple_returns
from portfolio_pilot.sleeves import check_sleeve_constraints, make_weight_rule


@pytest.fixture(scope="module")
def synthetic_market():
    cfg = load_config()
    tickers = cfg["etf"]["tickers"]
    rng = np.random.default_rng(7275)
    dates = pd.bdate_range("2018-01-02", "2023-12-29")
    n = len(dates)
    eq = rng.normal(0.0003, 0.011, size=(n, 1))
    bd = rng.normal(0.0001, 0.004, size=(n, 1))
    rl = rng.normal(0.0002, 0.008, size=(n, 1))
    mat = np.hstack([
        eq @ np.array([[1.0, 0.9, 1.1]]) + rng.normal(0.0, 0.004, size=(n, 3)),
        bd @ np.array([[0.7, 1.7, 0.8]]) + rng.normal(0.0, 0.003, size=(n, 3)),
        rl @ np.array([[1.2, 0.2, 1.0]]) + rng.normal(0.0, 0.006, size=(n, 3)),
    ])
    return cfg, pd.DataFrame(mat, index=dates, columns=tickers)


def test_no_look_ahead_changing_future_returns_does_not_change_weights(synthetic_market):
    """Core leakage check: mutating returns on or after a rebalance date cannot alter weights on that date."""
    cfg, ret = synthetic_market
    p = cfg["portfolio"]
    mix = p["archetypes"][0]
    rule = make_weight_rule("hrp", sleeves=p["sleeves"], sleeve_shares=mix, linkage_method=p["linkage"])

    orig = run_backtest(rule, ret, eval_start="2022-01-03", eval_end="2023-12-29", schedule="quarterly")
    reb_dates = orig["rebalance_weights"].index
    pivot_reb = reb_dates[len(reb_dates) // 2]  # mid-validation rebalance date

    mutated = ret.copy()
    # Corrupt returns on and after pivot_reb
    mutated.loc[pivot_reb:] = -3.0 * mutated.loc[pivot_reb:] + 0.025

    after = run_backtest(rule, mutated, eval_start="2022-01-03", eval_end="2023-12-29", schedule="quarterly")

    # Weights ON pivot_reb (and every earlier rebalance date) must be bit-for-bit identical
    assert np.allclose(
        orig["rebalance_weights"].loc[:pivot_reb],
        after["rebalance_weights"].loc[:pivot_reb],
        atol=0.0,
        rtol=1e-15,
    )
    # Daily returns strictly before pivot_reb must also be identical
    before_mask = orig["returns"].index < pivot_reb
    assert np.allclose(orig["returns"].loc[before_mask], after["returns"].loc[before_mask], atol=0.0, rtol=1e-15)
    # Later rebalance weights DO change once the mutated returns enter the history
    assert not np.allclose(orig["rebalance_weights"].iloc[-1], after["rebalance_weights"].iloc[-1])


def test_drift_matches_exact_share_unit_accounting():
    dates = pd.bdate_range("2021-01-04", periods=300)
    rng = np.random.default_rng(11)
    ret = pd.DataFrame(rng.normal(0.0004, [0.012, 0.005], size=(300, 2)), index=dates, columns=["SPY", "AGG"])
    prices = 100.0 * (1.0 + ret).cumprod()
    # Prepend day-0 base price of 100 on the business day before eval_start so simple returns match prices.pct_change()
    eval_start = dates[260]
    eval_ret = ret.loc[eval_start:]
    reb_set = set(rebalance_dates(eval_ret.index, "quarterly"))

    target = np.array([0.60, 0.40])
    rule = lambda _hist: pd.Series(target, index=["SPY", "AGG"])
    bt = run_backtest(rule, ret, eval_start=eval_start, schedule="quarterly", min_history_days=252, cost_bps=0.0)

    # Explicit unit (share-count) simulation using prices
    base_px = prices.loc[ret.index[ret.index < eval_start][-1]].to_numpy()
    units = None
    prev_val = 100.0
    unit_returns = []
    px_prev = base_px
    for dt in eval_ret.index:
        if dt in reb_set or units is None:
            units = (prev_val * target) / px_prev
        px_now = prices.loc[dt].to_numpy()
        val_now = float(units @ px_now)
        unit_returns.append(val_now / prev_val - 1.0)
        prev_val = val_now
        px_prev = px_now

    assert np.allclose(bt["returns"].to_numpy(), unit_returns, atol=1e-13)
    # Between rebalance dates, weights drift away from 60/40
    non_reb = [d for d in eval_ret.index if d not in reb_set]
    assert not np.isclose(bt["daily_weights"].loc[non_reb[3], "SPY"], 0.60)


def test_rebalance_weights_obey_archetype_constraints_throughout_backtest(synthetic_market):
    cfg, ret = synthetic_market
    p = cfg["portfolio"]
    mix = p["archetypes"][3]
    tol = p["success"]["sleeve_tolerance"]
    rule = make_weight_rule("hrp", sleeves=p["sleeves"], sleeve_shares=mix, linkage_method=p["linkage"], tol=tol)

    bt = run_backtest(rule, ret, eval_start="2022-01-03", eval_end="2023-12-29", schedule="quarterly")
    for _, row in bt["rebalance_weights"].iterrows():
        check_sleeve_constraints(row, p["sleeves"], mix, tol=tol)

    assert (bt["daily_weights"].to_numpy() >= 0.0).all()
    assert np.allclose(bt["daily_weights"].sum(axis=1), 1.0, atol=tol)


def test_transaction_costs_apply_on_rebalances_after_initial_day(synthetic_market):
    cfg, ret = synthetic_market
    p = cfg["portfolio"]
    rule = make_weight_rule("sixty_forty", fixed=p["baselines"]["sixty_forty"]["weights"])

    free = run_backtest(rule, ret, eval_start="2022-01-03", eval_end="2023-12-29", schedule="quarterly", cost_bps=0.0)
    costly = run_backtest(rule, ret, eval_start="2022-01-03", eval_end="2023-12-29", schedule="quarterly", cost_bps=25.0)

    # Day 0 has zero turnover; subsequent rebalance days have positive turnover and lower net return
    reb_after_start = list(free["rebalance_weights"].index[1:])
    non_reb = [d for d in free["returns"].index if d not in set(reb_after_start)]
    assert np.allclose(free["returns"].loc[non_reb], costly["returns"].loc[non_reb], atol=1e-15)
    assert (costly["returns"].loc[reb_after_start] < free["returns"].loc[reb_after_start]).all()


def test_portfolio_metrics_and_drawdown_formulas():
    # Day 1 drops 10% (wealth 0.90), Day 2 gains 20% (wealth 1.08), Day 3 drops 5% (wealth 1.026)
    r = pd.Series([-0.10, 0.20, -0.05], index=pd.bdate_range("2022-01-03", periods=3))
    turn = pd.Series([0.0, 0.03, 0.0], index=r.index)
    m = portfolio_metrics(r, turnover=turn, risk_free_rate=0.02, trading_days_per_year=252)

    expected_growth = 0.90 * 1.20 * 0.95
    expected_ann_ret = expected_growth ** (252 / 3) - 1.0
    expected_ann_vol = float(np.std(r.to_numpy(), ddof=1) * np.sqrt(252))
    assert np.isclose(m["ann_return"], expected_ann_ret)
    assert np.isclose(m["ann_vol"], expected_ann_vol)
    assert np.isclose(m["sharpe"], (expected_ann_ret - 0.02) / expected_ann_vol)
    # Worst peak-to-trough drop is the initial -10% drop from 1.0 to 0.90
    assert np.isclose(m["max_drawdown"], -0.10)
    assert np.isclose(m["ann_turnover"], 0.03 * (252 / 3))
    assert np.isclose(max_drawdown([0.01, 0.02, 0.03]), 0.0)


def test_rolling_window_and_min_history_guard(synthetic_market):
    _, ret = synthetic_market
    sub = history_window(ret, "2022-01-03", window="rolling", window_days=100)
    assert len(sub) == 100 and sub.index.max() < pd.Timestamp("2022-01-03")

    rule = lambda hist: pd.Series(1.0 / hist.shape[1], index=hist.columns)
    with pytest.raises(ValueError, match="fewer than min_history_days"):
        run_backtest(rule, ret, eval_start="2018-03-01", eval_end="2018-06-01", min_history_days=252)


def test_validation_backtest_on_real_etfs_never_touches_test_period():
    cfg = load_config()
    path = cfg["paths"]["etf_prices_file"]
    if not path.exists():
        pytest.skip("ETF prices file not downloaded")

    wide = clean.load_etf_prices(path, cfg["etf"]["tickers"])
    prices = clean.clean_etf_prices(clean.etf_wide_to_long(wide), cfg["etf"]["tickers"])
    parts = split.split_returns_by_time(features.daily_log_returns(prices), cfg["etf"]["train_end"], cfg["etf"]["val_end"])
    parts.pop("test")  # test set dropped immediately
    dev_ret = log_to_simple_returns(pd.concat([parts["train"], parts["val"]]))

    assert dev_ret.index.max() <= pd.Timestamp(cfg["etf"]["val_end"])

    p = cfg["portfolio"]
    bt_cfg = p["backtest"]
    rule = make_weight_rule("hrp", sleeves=p["sleeves"], sleeve_shares=p["archetypes"][0], linkage_method=p["linkage"])
    res = run_backtest(
        rule,
        dev_ret,
        eval_start=parts["val"].index.min(),
        eval_end=parts["val"].index.max(),
        schedule=bt_cfg["rebalance"],
        window=bt_cfg["window"],
        min_history_days=bt_cfg["min_history_days"],
        cost_bps=bt_cfg["cost_bps"],
    )
    m = portfolio_metrics(res["returns"], res["turnover"], bt_cfg["risk_free_rate"], bt_cfg["trading_days_per_year"])
    assert len(res["returns"]) == len(parts["val"])
    assert m["ann_vol"] > 0 and m["max_drawdown"] < 0
