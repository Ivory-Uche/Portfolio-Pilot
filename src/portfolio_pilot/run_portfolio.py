"""Reproduce every Stage 2 ETF portfolio result with one command (from the project root):

    python -m portfolio_pilot.run_portfolio

Writes to results/:
    portfolio_weights_train.csv          ETF weights estimated on training (2016-2021) for all archetypes & baselines
    portfolio_rebalance_weights_val.csv  weights chosen at every validation rebalance date (no look-ahead)
    portfolio_val_metrics.csv            validation (2022-2023) metrics for HRP, sleeved baselines and 60/40
    portfolio_results_table.csv          formatted comparison table for the report
    portfolio_val_daily_returns.csv      daily validation simple returns of every portfolio
    portfolio_run_info.json              settings, library versions, date checks and success-criterion evaluation
    figures/portfolio_fig*.png           training weights, validation wealth/drawdowns, and risk comparison

Also regenerates app/data/group_history.json from the HRP backtest up to val_end (2024-2025 is never loaded).
"""
from datetime import date
import json
import platform
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn

from . import backtest, clean, features, hrp, portfolio_plots, sleeves, split
from .config import PROJECT_ROOT, load_config

APP_GROUPS_FILE = PROJECT_ROOT / "app" / "data" / "groups.json"
APP_HISTORY_FILE = PROJECT_ROOT / "app" / "data" / "group_history.json"

METHOD_LABELS = {
    "hrp": "HRP within sleeves",
    "equal_weight": "Equal weight within sleeves",
    "inverse_vol": "Inverse volatility within sleeves",
    "sixty_forty": "Reference: 60/40 (SPY/AGG)",
}


def load_dev_etf_data(cfg):
    """Load, clean, align, and split ETF returns, dropping 2024-2025 immediately when use_test is false."""
    tickers = cfg["etf"]["tickers"]
    wide = clean.load_etf_prices(cfg["paths"]["etf_prices_file"], tickers)
    prices = clean.clean_etf_prices(clean.etf_wide_to_long(wide), tickers)

    # Alignment guard: every day kept must have valid positive prices for all 9 ETFs
    if prices.isna().any().any() or (prices <= 0).any().any():
        raise ValueError("Cleaned ETF prices still contain missing or non-positive values.")

    log_ret = features.daily_log_returns(prices)
    parts = split.split_returns_by_time(log_ret, cfg["etf"]["train_end"], cfg["etf"]["val_end"])
    if not cfg["portfolio"]["use_test"]:
        parts.pop("test")

    val_end_ts = pd.Timestamp(cfg["etf"]["val_end"])
    prices_dev = prices.loc[:val_end_ts]
    train_simple = hrp.log_to_simple_returns(parts["train"])
    val_simple = hrp.log_to_simple_returns(parts["val"])
    dev_simple = pd.concat([train_simple, val_simple])
    return {
        "prices_dev": prices_dev,
        "train": train_simple,
        "val": val_simple,
        "dev": dev_simple,
        "partitions_kept": list(parts.keys()),
    }


def format_results_table(df, rf):
    """Human-readable validation metrics table for the report."""
    pct2 = lambda x: f"{x * 100.0:.2f}%"
    return pd.DataFrame({
        "Archetype": df["archetype"],
        "Group": df["name"],
        "Method": df["label"],
        "Ann. return": df["ann_return"].map(pct2),
        "Ann. volatility": df["ann_vol"].map(pct2),
        f"Sharpe (rf={rf * 100:.1f}%)": df["sharpe"].map(lambda x: f"{x:.2f}"),
        "Max drawdown": df["max_drawdown"].map(pct2),
        "Ann. turnover": df["ann_turnover"].map(pct2),
        "$100 end value": df["end_value_100"].map(lambda x: f"${x:.2f}"),
    })


def evaluate_success(val_metrics, reb_df, portfolio_cfg):
    """Evaluate the pre-registered Stage 2 validation success criterion."""
    succ = portfolio_cfg["success"]
    tol = succ["sleeve_tolerance"]
    s_map = portfolio_cfg["sleeves"]
    tickers = [t for ts in s_map.values() for t in ts]

    constraints_ok = True
    for _, row in reb_df.iterrows():
        w = row[tickers].astype(float)
        if (w < -tol).any() or not np.isclose(w.sum(), 1.0, atol=tol):
            constraints_ok = False
            break
        if row["archetype"] != "ref":
            aid = int(str(row["archetype"]).lstrip("A"))
            mix = portfolio_cfg["archetypes"][aid]
            for s_name, s_tickers in s_map.items():
                if not np.isclose(w[s_tickers].sum(), mix[s_name], atol=tol):
                    constraints_ok = False
                    break

    hrp_vol = val_metrics[val_metrics["method"] == "hrp"].set_index("archetype")["ann_vol"]
    eq_vol = val_metrics[val_metrics["method"] == "equal_weight"].set_index("archetype")["ann_vol"]
    n_lower_vol = int((hrp_vol < eq_vol).sum())
    vol_order_ok = bool(hrp_vol["A1"] < hrp_vol["A4"])

    meets = (
        constraints_ok
        and (vol_order_ok if succ["conservative_below_aggressive_vol"] else True)
        and (n_lower_vol >= succ["min_archetypes_lower_vol_vs_equal_weight"])
    )
    return {
        "constraints_compliant": constraints_ok,
        "a1_vol_below_a4_vol": vol_order_ok,
        "a1_ann_vol": round(float(hrp_vol["A1"]), 6),
        "a4_ann_vol": round(float(hrp_vol["A4"]), 6),
        "archetypes_lower_vol_vs_equal_weight": n_lower_vol,
        "required_archetypes_lower_vol": int(succ["min_archetypes_lower_vol_vs_equal_weight"]),
        "meets_success_criterion": bool(meets),
    }


def _weekly_points(start_date, wealth_series_100):
    """Downsample a daily $100 wealth curve to weekly points (preserving start and end dates) for the web app."""
    all_dates = [pd.Timestamp(start_date), *wealth_series_100.index]
    all_vals = [100.0, *wealth_series_100.to_numpy(dtype=float)]

    def week_key(ts):
        jan1 = pd.Timestamp(year=ts.year, month=1, day=1)
        return f"{ts.year}-{(ts - jan1).days // 7}"

    points = []
    for i, (ts, val) in enumerate(zip(all_dates, all_vals)):
        is_last = i == len(all_dates) - 1
        if i == 0 or is_last or week_key(all_dates[i + 1]) != week_key(ts):
            points.append({"date": str(ts.date()), "value": round(float(val), 2)})
    return points


def build_app_group_history(etf_data, cfg, groups_path=APP_GROUPS_FILE, out_path=APP_HISTORY_FILE):
    """Regenerate app/data/group_history.json from the HRP backtest up to val_end (never using 2024-2025)."""
    app_groups = json.loads(groups_path.read_text(encoding="utf-8"))
    p_cfg = cfg["portfolio"]
    bt_cfg = p_cfg["backtest"]
    dev_ret = etf_data["dev"]
    start_date = str(etf_data["prices_dev"].index.min().date())
    end_date = str(etf_data["prices_dev"].index.max().date())

    mixes_out = {}
    groups_out = {}
    for g in app_groups["groups"]:
        gid = int(g["id"])
        mix = p_cfg["archetypes"][gid]
        hrp_rule = sleeves.make_weight_rule(
            "hrp", sleeves=p_cfg["sleeves"], sleeve_shares=mix,
            linkage_method=p_cfg["linkage"], tol=p_cfg["success"]["sleeve_tolerance"],
        )
        # During the initial 252-day warm-up in 2016 (before 1 year of history exists), fall back to equal weight
        warmup_rule = sleeves.make_weight_rule(
            "equal_weight", sleeves=p_cfg["sleeves"], sleeve_shares=mix,
            tol=p_cfg["success"]["sleeve_tolerance"],
        )
        res = backtest.run_backtest(
            hrp_rule,
            dev_ret,
            eval_start=dev_ret.index.min(),
            eval_end=dev_ret.index.max(),
            schedule=bt_cfg["rebalance"],
            window=bt_cfg["window"],
            min_history_days=bt_cfg["min_history_days"],
            cost_bps=bt_cfg["cost_bps"],
            fallback_rule=warmup_rule,
        )
        wealth_100 = 100.0 * res["wealth"]
        pts = _weekly_points(start_date, wealth_100)
        worst_drop = round(backtest.max_drawdown(res["returns"]) * 100.0, 1)
        mixes_out[str(gid)] = {
            "stock": g["stock"],
            "bond": g["bond"],
            "real": g["real"],
            "etfs": g["etfs"],
        }
        groups_out[str(gid)] = {
            "points": pts,
            "end_value": pts[-1]["value"],
            "worst_drop": worst_drop,
        }

    payload = {
        "start": start_date,
        "end": end_date,
        "source": str(cfg["paths"]["etf_prices_file"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "built": str(date.today()),
        "assumptions": (
            "Growth of $100 in the group's sample mix using Hierarchical Risk Parity (HRP) within stocks, "
            "within bonds and within real assets (equal weight during the initial 252-day warm-up), rebalanced "
            f"{bt_cfg['rebalance']} with an {bt_cfg['window']} estimation window and no look-ahead. "
            "Cash is not included. Hypothetical backtest, not the group's actual returns."
        ),
        "mixes": mixes_out,
        "groups": groups_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def main(results_dir=None, group_history_path=APP_HISTORY_FILE):
    cfg = load_config()
    p_cfg = cfg["portfolio"]
    bt_cfg = p_cfg["backtest"]
    tickers = cfg["etf"]["tickers"]

    out = cfg["paths"]["results_dir"] if results_dir is None else results_dir
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning ETF prices (2024-2025 test period locked) ...")
    etf_data = load_dev_etf_data(cfg)
    train_ret, val_ret, dev_ret = etf_data["train"], etf_data["val"], etf_data["dev"]
    print(
        f"Training days: {len(train_ret)} ({train_ret.index.min().date()} to {train_ret.index.max().date()}) | "
        f"Validation days: {len(val_ret)} ({val_ret.index.min().date()} to {val_ret.index.max().date()}) | "
        f"Partitions kept: {etf_data['partitions_kept']}"
    )

    # 1. Training weights table (initial weights entering validation)
    train_weights = sleeves.archetype_weight_table(train_ret, p_cfg)
    train_weights.to_csv(out / "portfolio_weights_train.csv", index=False)

    # 2. Validation backtest across all 5 archetypes (HRP + 2 sleeved baselines) and 60/40
    eval_start, eval_end = val_ret.index.min(), val_ret.index.max()
    val_runs = {}
    metric_rows = []
    reb_frames = []
    daily_ret_cols = {}

    for aid, mix in p_cfg["archetypes"].items():
        a_key = f"A{aid}"
        for method in ("hrp", "equal_weight", "inverse_vol"):
            rule = sleeves.make_weight_rule(
                method, sleeves=p_cfg["sleeves"], sleeve_shares=mix,
                linkage_method=p_cfg["linkage"], tol=p_cfg["success"]["sleeve_tolerance"],
            )
            res = backtest.run_backtest(
                rule, dev_ret, eval_start=eval_start, eval_end=eval_end,
                schedule=bt_cfg["rebalance"], window=bt_cfg["window"],
                min_history_days=bt_cfg["min_history_days"], cost_bps=bt_cfg["cost_bps"],
            )
            val_runs[(a_key, method)] = res
            daily_ret_cols[f"{a_key}_{method}"] = res["returns"]
            m = backtest.portfolio_metrics(
                res["returns"], res["turnover"], bt_cfg["risk_free_rate"], bt_cfg["trading_days_per_year"]
            )
            metric_rows.append({
                "archetype": a_key,
                "name": mix["name"],
                "stock_share": mix["stock"],
                "bond_share": mix["bond"],
                "real_share": mix["real"],
                "method": method,
                "label": METHOD_LABELS[method],
                **m,
            })
            rw = res["rebalance_weights"].reset_index()
            rw.insert(0, "method", method)
            rw.insert(0, "archetype", a_key)
            reb_frames.append(rw)

    rule_60 = sleeves.make_weight_rule("sixty_forty", fixed=p_cfg["baselines"]["sixty_forty"]["weights"])
    res_60 = backtest.run_backtest(
        rule_60, dev_ret, eval_start=eval_start, eval_end=eval_end,
        schedule=bt_cfg["rebalance"], window=bt_cfg["window"],
        min_history_days=bt_cfg["min_history_days"], cost_bps=bt_cfg["cost_bps"],
    )
    val_runs[("ref", "sixty_forty")] = res_60
    daily_ret_cols["ref_sixty_forty"] = res_60["returns"]
    m60 = backtest.portfolio_metrics(
        res_60["returns"], res_60["turnover"], bt_cfg["risk_free_rate"], bt_cfg["trading_days_per_year"]
    )
    metric_rows.append({
        "archetype": "ref",
        "name": p_cfg["baselines"]["sixty_forty"]["label"],
        "stock_share": 0.60,
        "bond_share": 0.40,
        "real_share": 0.00,
        "method": "sixty_forty",
        "label": METHOD_LABELS["sixty_forty"],
        **m60,
    })
    rw60 = res_60["rebalance_weights"].reset_index()
    rw60.insert(0, "method", "sixty_forty")
    rw60.insert(0, "archetype", "ref")
    reb_frames.append(rw60)

    val_metrics = pd.DataFrame(metric_rows)
    reb_df = pd.concat(reb_frames, ignore_index=True)
    daily_df = pd.DataFrame(daily_ret_cols)
    daily_df.index.name = "date"

    val_metrics.to_csv(out / "portfolio_val_metrics.csv", index=False)
    format_results_table(val_metrics, bt_cfg["risk_free_rate"]).to_csv(out / "portfolio_results_table.csv", index=False)
    reb_df.to_csv(out / "portfolio_rebalance_weights_val.csv", index=False)
    daily_df.to_csv(out / "portfolio_val_daily_returns.csv")

    for _, r in val_metrics[val_metrics["method"].isin(["hrp", "sixty_forty"])].iterrows():
        print(
            f"  {r['archetype']:4s} {r['method']:12s} | ret {r['ann_return']*100:6.2f}% | "
            f"vol {r['ann_vol']*100:5.2f}% | Sharpe {r['sharpe']:5.2f} | maxDD {r['max_drawdown']*100:6.2f}%"
        )

    # 3. Figures
    portfolio_plots.plot_weights(train_weights, p_cfg["sleeves"], tickers, figs / "portfolio_fig1_weights.png")
    portfolio_plots.plot_val_wealth_and_drawdown(val_runs, figs / "portfolio_fig2_val_wealth_drawdown.png")
    portfolio_plots.plot_val_risk_comparison(val_metrics, figs / "portfolio_fig3_val_risk_comparison.png")

    # 4. Success check + run metadata
    succ_eval = evaluate_success(val_metrics, reb_df, p_cfg)
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "linkage": p_cfg["linkage"],
        "backtest": bt_cfg,
        "train_days": len(train_ret),
        "train_range": [str(train_ret.index.min().date()), str(train_ret.index.max().date())],
        "val_days": len(val_ret),
        "val_range": [str(val_ret.index.min().date()), str(val_ret.index.max().date())],
        "partitions_kept": etf_data["partitions_kept"],
        "use_test_setting": bool(p_cfg["use_test"]),
        "success_evaluation": succ_eval,
    }
    (out / "portfolio_run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # 5. Regenerate app/data/group_history.json from the HRP output (up to val_end)
    if group_history_path is not None and APP_GROUPS_FILE.exists():
        hist = build_app_group_history(etf_data, cfg, groups_path=APP_GROUPS_FILE, out_path=group_history_path)
        print(f"Updated {group_history_path} ({hist['start']} to {hist['end']})")

    print(
        f"Validation criterion met: {succ_eval['meets_success_criterion']} "
        f"(HRP lower vol than equal_weight on {succ_eval['archetypes_lower_vol_vs_equal_weight']}/5 archetypes)"
    )
    print("Saved Stage 2 portfolio results to", out)
    return info


if __name__ == "__main__":
    main()
