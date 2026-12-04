"""Tests for the archetype sleeve allocator and baselines (sleeves.py)."""
import numpy as np
import pandas as pd
import pytest

from portfolio_pilot import clean, features
from portfolio_pilot.config import load_config
from portfolio_pilot.hrp import log_to_simple_returns
from portfolio_pilot.sleeves import (
    archetype_weight_table,
    check_sleeve_constraints,
    fixed_weights,
    make_weight_rule,
    sleeved_weights,
)


@pytest.fixture(scope="module")
def synthetic_nine():
    cfg = load_config()
    tickers = cfg["etf"]["tickers"]
    rng = np.random.default_rng(7275)
    n = 800
    eq_f = rng.normal(0.0, 0.010, size=(n, 1))
    bd_f = rng.normal(0.0, 0.004, size=(n, 1))
    rl_f = rng.normal(0.0, 0.008, size=(n, 1))
    stocks = eq_f @ np.array([[1.0, 0.95, 1.1]]) + rng.normal(0.0, [0.003, 0.003, 0.009], size=(n, 3))
    bonds = bd_f @ np.array([[0.6, 1.8, 0.7]]) + rng.normal(0.0, [0.002, 0.007, 0.0025], size=(n, 3))
    reals = rl_f @ np.array([[1.3, 0.1, 1.1]]) + rng.normal(0.0, [0.009, 0.007, 0.008], size=(n, 3))
    data = np.hstack([stocks, bonds, reals])
    return cfg, pd.DataFrame(data, columns=tickers)


@pytest.mark.parametrize("aid", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("method", ["hrp", "equal_weight", "inverse_vol"])
def test_sleeved_weights_are_nonnegative_sum_to_one_and_match_archetype_shares(synthetic_nine, aid, method):
    cfg, ret = synthetic_nine
    p = cfg["portfolio"]
    mix = p["archetypes"][aid]
    tol = p["success"]["sleeve_tolerance"]

    rule = make_weight_rule(method, sleeves=p["sleeves"], sleeve_shares=mix, linkage_method=p["linkage"], tol=tol)
    w = rule(ret)

    assert list(w.index) == list(ret.columns)
    assert (w > 0).all()
    assert np.isclose(w.sum(), 1.0, atol=tol)
    for sleeve_name, tickers in p["sleeves"].items():
        assert np.isclose(w[tickers].sum(), mix[sleeve_name], atol=tol)


def test_equal_weight_and_inverse_vol_within_sleeve_behavior(synthetic_nine):
    cfg, ret = synthetic_nine
    p = cfg["portfolio"]
    mix = p["archetypes"][4]  # 65 / 25 / 10

    w_eq = sleeved_weights(ret, p["sleeves"], mix, within_rule="equal_weight")
    for sleeve_name, tickers in p["sleeves"].items():
        for t in tickers:
            assert np.isclose(w_eq[t], mix[sleeve_name] / 3.0)

    w_iv = sleeved_weights(ret, p["sleeves"], mix, within_rule="inverse_vol")
    # TLT was generated with ~3x higher volatility than AGG in bonds, so inverse-vol must weight AGG > TLT
    assert w_iv["AGG"] > w_iv["TLT"]

    w_hrp = sleeved_weights(ret, p["sleeves"], mix, within_rule="hrp")
    # SPY and VEA move tightly together, so HRP gives VWO a larger share of stocks than correlation-blind inverse-vol
    assert w_hrp["VWO"] > w_iv["VWO"]


def test_sixty_forty_reference_rule(synthetic_nine):
    cfg, ret = synthetic_nine
    p = cfg["portfolio"]
    rule = make_weight_rule("sixty_forty", fixed=p["baselines"]["sixty_forty"]["weights"])
    w = rule(ret)

    assert (w >= 0).all()
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose(w["SPY"], 0.60) and np.isclose(w["AGG"], 0.40)
    other = [c for c in ret.columns if c not in ("SPY", "AGG")]
    assert np.allclose(w[other], 0.0)


def test_check_sleeve_constraints_catches_bad_weights(synthetic_nine):
    cfg, ret = synthetic_nine
    p = cfg["portfolio"]
    mix = p["archetypes"][0]
    good = sleeved_weights(ret, p["sleeves"], mix, within_rule="equal_weight")

    drifted = good.copy()
    drifted["SPY"] += 0.01
    drifted["AGG"] -= 0.01
    with pytest.raises(ValueError, match="Sleeve 'stock' total"):
        check_sleeve_constraints(drifted, p["sleeves"], mix, tol=1e-6)

    unnorm = good * 0.99
    with pytest.raises(ValueError, match="Weights sum to"):
        check_sleeve_constraints(unnorm, p["sleeves"], mix, tol=1e-6)

    neg = good.copy()
    neg["SPY"] = -0.01
    neg["VEA"] += 0.01
    with pytest.raises(ValueError, match="Negative weights"):
        check_sleeve_constraints(neg, p["sleeves"], mix, tol=1e-6)

    with pytest.raises(ValueError, match="Reference tickers not in returns"):
        fixed_weights(ret.columns, {"SPY": 0.6, "QQQ": 0.4})


def test_archetype_weight_table_on_real_training_etfs():
    cfg = load_config()
    path = cfg["paths"]["etf_prices_file"]
    if not path.exists():
        pytest.skip("ETF prices file not downloaded")

    wide = clean.load_etf_prices(path, cfg["etf"]["tickers"])
    prices = clean.clean_etf_prices(clean.etf_wide_to_long(wide), cfg["etf"]["tickers"])
    train_ret = log_to_simple_returns(features.daily_log_returns(prices).loc[:cfg["etf"]["train_end"]])

    table = archetype_weight_table(train_ret, cfg["portfolio"])
    assert len(table) == 5 * 3 + 1  # 5 archetypes x 3 rules + 60/40 reference

    tickers = cfg["etf"]["tickers"]
    assert (table[tickers].to_numpy() >= 0.0).all()
    assert np.allclose(table[tickers].sum(axis=1), 1.0)
