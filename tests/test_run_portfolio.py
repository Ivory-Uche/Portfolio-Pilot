"""End-to-end and no-test-leakage checks for run_portfolio.py."""
import json

import numpy as np
import pandas as pd
import pytest

from portfolio_pilot import run_portfolio
from portfolio_pilot.config import load_config


def test_load_dev_etf_data_locks_out_test_period():
    cfg = load_config()
    if not cfg["paths"]["etf_prices_file"].exists():
        pytest.skip("ETF prices file not downloaded")

    etf_data = run_portfolio.load_dev_etf_data(cfg)
    val_end = pd.Timestamp(cfg["etf"]["val_end"])
    assert etf_data["partitions_kept"] == ["train", "val"]
    assert etf_data["dev"].index.max() <= val_end
    assert etf_data["prices_dev"].index.max() <= val_end
    # Alignment check: first return day has all 9 ETFs with finite returns
    assert list(etf_data["dev"].columns) == cfg["etf"]["tickers"]
    assert not etf_data["dev"].isna().any().any()


def test_run_portfolio_writes_tables_figures_and_group_history(tmp_path):
    cfg = load_config()
    if not cfg["paths"]["etf_prices_file"].exists():
        pytest.skip("ETF prices file not downloaded")

    out_dir = tmp_path / "results"
    hist_file = tmp_path / "group_history.json"
    info = run_portfolio.main(results_dir=out_dir, group_history_path=hist_file)

    assert info["use_test_setting"] is False
    assert info["partitions_kept"] == ["train", "val"]
    assert info["success_evaluation"]["constraints_compliant"] is True

    expected_files = [
        out_dir / "portfolio_weights_train.csv",
        out_dir / "portfolio_rebalance_weights_val.csv",
        out_dir / "portfolio_val_metrics.csv",
        out_dir / "portfolio_results_table.csv",
        out_dir / "portfolio_val_daily_returns.csv",
        out_dir / "portfolio_run_info.json",
        out_dir / "figures" / "portfolio_fig1_weights.png",
        out_dir / "figures" / "portfolio_fig2_val_wealth_drawdown.png",
        out_dir / "figures" / "portfolio_fig3_val_risk_comparison.png",
        hist_file,
    ]
    for f in expected_files:
        assert f.exists() and f.stat().st_size > 0, f"Missing output file: {f}"

    w_train = pd.read_csv(out_dir / "portfolio_weights_train.csv")
    tickers = cfg["etf"]["tickers"]
    assert (w_train[tickers].to_numpy() >= 0.0).all()
    assert np.allclose(w_train[tickers].sum(axis=1), 1.0)

    hist = json.loads(hist_file.read_text(encoding="utf-8"))
    assert hist["end"] <= cfg["etf"]["val_end"]
    assert set(hist["groups"].keys()) == {"0", "1", "2", "3", "4"}
