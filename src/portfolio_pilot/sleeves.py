"""Sleeve-constrained ETF allocations (HRP and baselines) for the five archetypes."""
import numpy as np
import pandas as pd

from .hrp import hrp_weights


def equal_sleeve_weights(returns):
    """Equal weight (1 / N) across the ETFs in a sleeve."""
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] == 0:
        raise ValueError("returns must be a non-empty DataFrame.")
    n = returns.shape[1]
    return pd.Series(1.0 / n, index=returns.columns, dtype=float)


def inverse_vol_sleeve_weights(returns):
    """Inverse-volatility weights (1 / sigma_i, normalised to 1) inside a sleeve."""
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] == 0:
        raise ValueError("returns must be a non-empty DataFrame.")
    if len(returns) < 2:
        raise ValueError("returns must contain at least 2 observations to estimate volatility.")
    if returns.isna().any().any() or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns contains missing or non-finite values.")
    sd = returns.std(ddof=1)
    if (sd <= 0).any():
        raise ValueError("Every asset must have strictly positive return volatility.")
    inv = 1.0 / sd
    return inv / inv.sum()


def check_sleeve_constraints(weights, sleeves, sleeve_shares, tol=1e-6):
    """Raise ValueError unless weights are non-negative, sum to 1, and match every sleeve share."""
    if (weights < -tol).any():
        bad = weights[weights < -tol].to_dict()
        raise ValueError(f"Negative weights are not allowed: {bad}")
    if not np.isclose(weights.sum(), 1.0, atol=tol, rtol=0.0):
        raise ValueError(f"Weights sum to {weights.sum():.8f}, expected 1.0.")

    target_sum = sum(float(sleeve_shares[s]) for s in sleeves)
    if not np.isclose(target_sum, 1.0, atol=tol, rtol=0.0):
        raise ValueError(f"Target sleeve shares sum to {target_sum:.8f}, expected 1.0.")

    for sleeve_name, tickers in sleeves.items():
        actual = float(weights.reindex(tickers).sum())
        expected = float(sleeve_shares[sleeve_name])
        if not np.isclose(actual, expected, atol=tol, rtol=0.0):
            raise ValueError(
                f"Sleeve '{sleeve_name}' total is {actual:.8f}, expected {expected:.8f}."
            )


def sleeved_weights(returns, sleeves, sleeve_shares, within_rule="hrp", linkage_method="single", tol=1e-6):
    """Compute within-sleeve weights for each sleeve, scale by the archetype's shares, and verify constraints."""
    all_sleeve_tickers = [t for tickers in sleeves.values() for t in tickers]
    missing = sorted(set(all_sleeve_tickers) - set(returns.columns))
    if missing:
        raise ValueError(f"Missing sleeve tickers in returns: {missing}")

    weights = pd.Series(0.0, index=returns.columns, dtype=float)
    for sleeve_name, tickers in sleeves.items():
        share = float(sleeve_shares[sleeve_name])
        if share < 0:
            raise ValueError(f"Negative share {share} for sleeve '{sleeve_name}'.")
        if share == 0.0:
            continue
        sub = returns[list(tickers)]
        if callable(within_rule):
            w_in = within_rule(sub)
        elif within_rule == "hrp":
            w_in = hrp_weights(sub, linkage_method=linkage_method)
        elif within_rule == "equal_weight":
            w_in = equal_sleeve_weights(sub)
        elif within_rule == "inverse_vol":
            w_in = inverse_vol_sleeve_weights(sub)
        else:
            raise ValueError(f"Unknown within-sleeve rule: {within_rule!r}")
        weights.loc[list(tickers)] = share * w_in.reindex(tickers)

    weights = weights.clip(lower=0.0)
    check_sleeve_constraints(weights, sleeves, sleeve_shares, tol=tol)
    return weights


def fixed_weights(columns, target_weights, tol=1e-6):
    """Fixed reference weights (such as 60/40 SPY/AGG) across `columns`, zero elsewhere."""
    cols = list(columns)
    unknown = sorted(set(target_weights) - set(cols))
    if unknown:
        raise ValueError(f"Reference tickers not in returns columns: {unknown}")
    weights = pd.Series(0.0, index=cols, dtype=float)
    for ticker, w in target_weights.items():
        if w < 0:
            raise ValueError(f"Negative weight {w} for {ticker}.")
        weights.loc[ticker] = float(w)
    if not np.isclose(weights.sum(), 1.0, atol=tol, rtol=0.0):
        raise ValueError(f"Fixed reference weights sum to {weights.sum():.8f}, expected 1.0.")
    return weights


def make_weight_rule(method, sleeves=None, sleeve_shares=None, linkage_method="single", fixed=None, tol=1e-6):
    """Return a callable `rule(history_returns) -> pd.Series` for backtesting."""
    if method == "sixty_forty":
        spec = {"SPY": 0.60, "AGG": 0.40} if fixed is None else dict(fixed)
        return lambda history: fixed_weights(history.columns, spec, tol=tol)
    if method in {"hrp", "equal_weight", "inverse_vol"} or callable(method):
        if sleeves is None or sleeve_shares is None:
            raise ValueError(f"sleeves and sleeve_shares are required for method={method!r}.")
        shares = {s: float(sleeve_shares[s]) for s in sleeves}
        return lambda history: sleeved_weights(
            history, sleeves, shares, within_rule=method, linkage_method=linkage_method, tol=tol
        )
    raise ValueError(f"Unknown weight rule method: {method!r}")


def archetype_weight_table(returns, portfolio_cfg):
    """Build a table of ETF weights for every archetype (HRP + sleeved baselines) and 60/40."""
    sleeves = portfolio_cfg["sleeves"]
    linkage_method = portfolio_cfg["linkage"]
    tol = portfolio_cfg["success"]["sleeve_tolerance"]
    tickers = list(returns.columns)
    rows = []

    for aid, mix in portfolio_cfg["archetypes"].items():
        for method in ("hrp", "equal_weight", "inverse_vol"):
            w = sleeved_weights(returns, sleeves, mix, within_rule=method, linkage_method=linkage_method, tol=tol)
            rows.append({
                "archetype": f"A{aid}",
                "name": mix["name"],
                "method": method,
                **{t: float(w[t]) for t in tickers},
                **{f"{s}_total": float(w[sleeves[s]].sum()) for s in sleeves},
            })

    w60 = fixed_weights(tickers, portfolio_cfg["baselines"]["sixty_forty"]["weights"], tol=tol)
    rows.append({
        "archetype": "ref",
        "name": portfolio_cfg["baselines"]["sixty_forty"]["label"],
        "method": "sixty_forty",
        **{t: float(w60[t]) for t in tickers},
        **{f"{s}_total": float(w60[sleeves[s]].sum()) for s in sleeves},
    })
    return pd.DataFrame(rows)
