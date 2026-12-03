"""Figures for Stage 2 ETF portfolio construction and validation evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ARCHETYPE_ORDER = ["A1", "A2", "A0", "A3", "A4"]


def plot_weights(weight_table, sleeves, tickers, out_path):
    """Panel A: stacked HRP ETF weights by archetype. Panel B: within-sleeve rule comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    hrp_df = (
        weight_table[weight_table["method"] == "hrp"]
        .set_index("archetype")
        .loc[ARCHETYPE_ORDER, list(tickers)]
        * 100.0
    )
    hrp_df.plot(kind="bar", stacked=True, ax=axes[0], colormap="tab10", width=0.72)
    axes[0].set_title("Training HRP ETF weights by archetype (rising stock share)")
    axes[0].set_ylabel("Portfolio weight (%)")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0, 105)
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.02), fontsize=8, frameon=False)

    # Within-sleeve percentages (independent of archetype share; derive from A0 rows / A0 sleeve totals)
    a0 = weight_table[weight_table["archetype"] == "A0"].set_index("method")
    within_rows = []
    for sleeve_name, s_tickers in sleeves.items():
        for t in s_tickers:
            within_rows.append({
                "ETF": f"{t}\n({sleeve_name})",
                "Equal weight": 100.0 * a0.loc["equal_weight", t] / a0.loc["equal_weight", f"{sleeve_name}_total"],
                "Inverse-vol": 100.0 * a0.loc["inverse_vol", t] / a0.loc["inverse_vol", f"{sleeve_name}_total"],
                "HRP": 100.0 * a0.loc["hrp", t] / a0.loc["hrp", f"{sleeve_name}_total"],
            })
    within_df = pd.DataFrame(within_rows).set_index("ETF")
    within_df.plot(kind="bar", ax=axes[1], width=0.78)
    axes[1].set_title("Within-sleeve allocation by rule (training 2016–2021)")
    axes[1].set_ylabel("Share inside sleeve (%)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=0, labelsize=8)
    axes[1].legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_val_wealth_and_drawdown(val_runs, out_path):
    """Cumulative $100 growth and drawdown curves over the validation window (2022–2023)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharex=True)

    for aid in ARCHETYPE_ORDER:
        wealth = 100.0 * val_runs[(aid, "hrp")]["wealth"]
        peaks = np.maximum.accumulate(np.concatenate(([100.0], wealth.to_numpy())))[1:]
        dd = (wealth.to_numpy() / peaks - 1.0) * 100.0
        axes[0].plot(wealth.index, wealth.to_numpy(), linewidth=1.6, label=f"{aid} (HRP)")
        axes[1].plot(wealth.index, dd, linewidth=1.4, label=f"{aid} (HRP)")

    w60 = 100.0 * val_runs[("ref", "sixty_forty")]["wealth"]
    p60 = np.maximum.accumulate(np.concatenate(([100.0], w60.to_numpy())))[1:]
    dd60 = (w60.to_numpy() / p60 - 1.0) * 100.0
    axes[0].plot(w60.index, w60.to_numpy(), "--", color="black", alpha=0.8, linewidth=1.5, label="60/40 (SPY/AGG)")
    axes[1].plot(w60.index, dd60, "--", color="black", alpha=0.8, linewidth=1.4, label="60/40 (SPY/AGG)")

    axes[0].axhline(100.0, color="grey", linestyle=":", linewidth=0.9)
    axes[0].set_title("Validation growth of $100 (2022–2023)")
    axes[0].set_ylabel("Portfolio value ($)")
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].axhline(0.0, color="grey", linestyle=":", linewidth=0.9)
    axes[1].set_title("Validation drawdowns during 2022–2023 rate shock")
    axes[1].set_ylabel("Drawdown from peak (%)")

    for ax in axes:
        ax.tick_params(axis="x", rotation=25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_val_risk_comparison(val_metrics, out_path):
    """Compare validation annualised volatility and max drawdown across within-sleeve rules."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))
    sleeved = val_metrics[val_metrics["archetype"].isin(ARCHETYPE_ORDER)].copy()
    ref_row = val_metrics[val_metrics["method"] == "sixty_forty"].iloc[0]

    vol_piv = (
        sleeved.pivot(index="archetype", columns="method", values="ann_vol")
        .loc[ARCHETYPE_ORDER, ["equal_weight", "inverse_vol", "hrp"]]
        * 100.0
    )
    vol_piv.columns = ["Equal weight", "Inverse-vol", "HRP"]
    vol_piv.plot(kind="bar", ax=axes[0], width=0.76)
    axes[0].axhline(ref_row["ann_vol"] * 100.0, color="black", linestyle="--", linewidth=1.0, label="60/40 vol")
    axes[0].set_title("Validation annualised volatility (2022–2023)")
    axes[0].set_ylabel("Annualised volatility (%)")
    axes[0].set_xlabel("Archetype (ordered by rising stock share)")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(frameon=False, fontsize=8.5)

    dd_piv = (
        sleeved.pivot(index="archetype", columns="method", values="max_drawdown")
        .loc[ARCHETYPE_ORDER, ["equal_weight", "inverse_vol", "hrp"]]
        .abs()
        * 100.0
    )
    dd_piv.columns = ["Equal weight", "Inverse-vol", "HRP"]
    dd_piv.plot(kind="bar", ax=axes[1], width=0.76)
    axes[1].axhline(abs(ref_row["max_drawdown"]) * 100.0, color="black", linestyle="--", linewidth=1.0, label="60/40 drawdown")
    axes[1].set_title("Validation worst drawdown magnitude (2022–2023)")
    axes[1].set_ylabel("Max drawdown magnitude (%)")
    axes[1].set_xlabel("Archetype (ordered by rising stock share)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
