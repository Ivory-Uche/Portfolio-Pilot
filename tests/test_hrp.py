"""Tests for Hierarchical Risk Parity (hrp.py)."""
import numpy as np
import pandas as pd
import pytest

from portfolio_pilot import clean, features
from portfolio_pilot.config import load_config
from portfolio_pilot.hrp import (
    correlation_distance,
    hrp_weights,
    log_to_simple_returns,
    quasi_diagonalize,
)


def _inverse_variance_weights(returns):
    var = returns.var(ddof=1)
    inv = 1.0 / var
    return inv / inv.sum()


def test_correlation_distance_bounds_and_symmetry():
    corr = pd.DataFrame(
        [[1.0, 0.0, -1.0], [0.0, 1.0, 0.5], [-1.0, 0.5, 1.0]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    dist = correlation_distance(corr)
    assert np.allclose(np.diag(dist), 0.0)
    assert np.allclose(dist, dist.T)
    assert np.isclose(dist.loc["A", "B"], np.sqrt(0.5))
    assert np.isclose(dist.loc["A", "C"], 1.0)
    assert np.isclose(dist.loc["B", "C"], 0.5)


def test_log_to_simple_returns_aggregates_linearly_across_assets():
    prices = pd.DataFrame({"A": [100.0, 110.0], "B": [100.0, 90.0]},
                          index=pd.date_range("2020-01-01", periods=2))
    log_ret = features.daily_log_returns(prices)
    simple_ret = log_to_simple_returns(log_ret)
    # $50 in +10% and $50 in -10% ends at $100 (0% return); averaging log returns would be negative
    port_simple = float((simple_ret @ np.array([0.5, 0.5])).iloc[0])
    assert np.isclose(port_simple, 0.0)


@pytest.mark.parametrize("n_assets", [1, 3, 5, 9])
def test_hrp_weights_are_positive_and_sum_to_one(n_assets):
    rng = np.random.default_rng(7275 + n_assets)
    factor = rng.normal(0.0, 0.01, size=(600, 1))
    loadings = rng.uniform(0.2, 1.2, size=(1, n_assets))
    noise = rng.normal(0.0, 0.008, size=(600, n_assets))
    cols = [f"E{i}" for i in range(n_assets)]
    ret = pd.DataFrame(factor @ loadings + noise, columns=cols)

    w = hrp_weights(ret, linkage_method="single")
    assert list(w.index) == cols
    assert (w > 0).all()
    assert np.isclose(w.sum(), 1.0)


def test_hrp_matches_inverse_variance_when_assets_are_uncorrelated():
    """Sanity check: when correlations are zero, HRP reduces to inverse-variance weights."""
    rng = np.random.default_rng(7275)
    # 1. Exact zero-correlation sample (orthogonalized columns scaled to distinct volatilities)
    raw = rng.normal(size=(1000, 4))
    raw -= raw.mean(axis=0)
    q, _ = np.linalg.qr(raw)
    vols = np.array([0.005, 0.010, 0.020, 0.030])
    exact_uncorr = pd.DataFrame(q * vols * np.sqrt(len(raw) - 1), columns=["A", "B", "C", "D"])
    assert np.allclose(hrp_weights(exact_uncorr), _inverse_variance_weights(exact_uncorr), atol=1e-12)

    # 2. Simulated independent return series (finite-sample correlations near zero)
    sim = pd.DataFrame(rng.normal(0.0, vols, size=(5000, 4)), columns=["A", "B", "C", "D"])
    assert np.allclose(hrp_weights(sim), _inverse_variance_weights(sim), atol=0.015)


def test_hrp_penalizes_correlated_pair_in_three_asset_sleeve():
    """In a 3-ETF sleeve with two near-duplicates and one diversifier of equal vol,
    equal-weight and inverse-vol both give 1/3 each, whereas HRP gives ~1/2 to the diversifier.
    """
    rng = np.random.default_rng(7275)
    n = 4000
    common = rng.normal(0.0, 0.01, size=n)
    a = common + rng.normal(0.0, 0.002, size=n)
    b = common + rng.normal(0.0, 0.002, size=n)
    c = rng.normal(0.0, np.std(a, ddof=1), size=n)
    ret = pd.DataFrame({"A": a, "B": b, "C": c})

    order, _ = quasi_diagonalize(correlation_distance(ret.corr()), method="single")
    assert order[0] == "C" and set(order[1:]) == {"A", "B"}

    w = hrp_weights(ret)
    assert w["C"] > 0.47
    assert w["A"] < 0.27 and w["B"] < 0.27
    # Order of columns in a 3-ETF sleeve does not change the weights
    w_perm = hrp_weights(ret[["B", "C", "A"]]).reindex(["A", "B", "C"])
    assert np.allclose(w, w_perm)


def test_hrp_on_real_training_etfs_without_reading_val_or_test():
    cfg = load_config()
    path = cfg["paths"]["etf_prices_file"]
    if not path.exists():
        pytest.skip("ETF prices file not downloaded")

    wide = clean.load_etf_prices(path, cfg["etf"]["tickers"])
    prices = clean.clean_etf_prices(clean.etf_wide_to_long(wide), cfg["etf"]["tickers"])
    # Slice strictly up to train_end (2021-12-31): validation and test are untouched
    train_simple = log_to_simple_returns(features.daily_log_returns(prices).loc[:cfg["etf"]["train_end"]])

    w_all = hrp_weights(train_simple, linkage_method=cfg["portfolio"]["linkage"])
    assert (w_all > 0).all() and np.isclose(w_all.sum(), 1.0)

    for sleeve_tickers in cfg["portfolio"]["sleeves"].values():
        w_sleeve = hrp_weights(train_simple[sleeve_tickers], linkage_method=cfg["portfolio"]["linkage"])
        assert (w_sleeve > 0).all() and np.isclose(w_sleeve.sum(), 1.0)


def test_hrp_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="non-empty DataFrame"):
        hrp_weights(pd.DataFrame())
    with pytest.raises(ValueError, match="at least 2"):
        hrp_weights(pd.DataFrame({"A": [0.01], "B": [0.02]}))
    with pytest.raises(ValueError, match="missing or non-finite"):
        hrp_weights(pd.DataFrame({"A": [0.01, np.nan], "B": [0.02, -0.01]}))
    with pytest.raises(ValueError, match="strictly positive"):
        hrp_weights(pd.DataFrame({"A": [0.0, 0.0, 0.0], "B": [0.01, -0.01, 0.02]}))
