"""Check the Stage 2 portfolio config and keep it in sync with app/data/groups.json."""
import json

import numpy as np

from portfolio_pilot.config import PROJECT_ROOT, load_config


def test_portfolio_config_is_valid_and_locks_test_set():
    cfg = load_config()
    p = cfg["portfolio"]
    assert p["use_test"] is False
    assert p["linkage"] in {"single", "complete", "average", "ward"}

    sleeve_tickers = [t for tickers in p["sleeves"].values() for t in tickers]
    assert len(sleeve_tickers) == len(set(sleeve_tickers)) == 9
    assert set(sleeve_tickers) == set(cfg["etf"]["tickers"])

    for aid, mix in p["archetypes"].items():
        shares = [mix[s] for s in p["sleeves"]]
        assert all(x >= 0 for x in shares), f"Negative sleeve share in archetype {aid}"
        assert np.isclose(sum(shares), 1.0), f"Archetype {aid} shares sum to {sum(shares)}"

    w60 = p["baselines"]["sixty_forty"]["weights"]
    assert set(w60).issubset(cfg["etf"]["tickers"])
    assert np.isclose(sum(w60.values()), 1.0)

    bt = p["backtest"]
    assert bt["rebalance"] in {"monthly", "quarterly", "annual"}
    assert bt["window"] in {"expanding", "rolling"}
    assert bt["min_history_days"] >= 60
    assert bt["cost_bps"] >= 0.0
    assert bt["trading_days_per_year"] == 252


def test_portfolio_config_matches_app_groups_json():
    """Single source of truth check between config.yaml and app/data/groups.json."""
    cfg = load_config()
    p = cfg["portfolio"]
    groups_path = PROJECT_ROOT / "app" / "data" / "groups.json"
    app_data = json.loads(groups_path.read_text(encoding="utf-8"))

    assert p["sleeves"] == app_data["sleeves"]
    app_groups = {int(g["id"]): g for g in app_data["groups"]}
    assert set(p["archetypes"].keys()) == set(app_groups.keys()) == {0, 1, 2, 3, 4}

    for aid, mix in p["archetypes"].items():
        g = app_groups[aid]
        assert mix["name"] == g["name"]
        for sleeve in ("stock", "bond", "real"):
            assert np.isclose(mix[sleeve] * 100.0, g[sleeve]), (
                f"Archetype {aid} {sleeve} mismatch: config.yaml has {mix[sleeve]}, groups.json has {g[sleeve]}"
            )

def test_stock_share_rises_with_archetype():
    """A0 is the most conservative archetype and A4 the most growth-oriented, so the stock share
    must rise with the archetype number; the decision rule's 'safer neighbour' depends on it."""
    archetypes = load_config()["portfolio"]["archetypes"]
    stock = [archetypes[a]["stock"] for a in sorted(archetypes)]
    assert all(lo < hi for lo, hi in zip(stock, stock[1:])), f"Stock shares not increasing: {stock}"
