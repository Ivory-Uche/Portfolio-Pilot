# PortfolioPilot: Design Note

How a household's group becomes a sample ETF mix, and the example households used to test it.
`config.yaml` (`portfolio:`) and `data/groups.json` are the data versions of this note. If they disagree, fix them together.

## Constraints
- Exactly five groups, with the names and mixes below.
- Tickers come only from: SPY, VEA, VWO, AGG, TLT, TIP, VNQ, GLD, DBC.
- Each mix adds to 100 and covers the invested part only. Cash is not part of the mix (see "Cash").
- The group label comes from the trained model in `portfolio_pilot`, not from hard-coded rules.
- Every result screen says: "Educational example, not financial advice."

## How a mix is built
The group sets the split between three sleeves. Hierarchical Risk Parity (HRP) then chooses the weight of each ETF inside its sleeve.

| Sleeve | ETFs |
|---|---|
| Stocks | SPY, VEA, VWO |
| Bonds | AGG, TLT, TIP |
| Real assets | VNQ, GLD, DBC |

Real assets are a fixed 10% for every group to provide inflation and real-asset diversification without dominating risk; this share is locked before running any backtest and is not changed after seeing results.

Inside each 3-ETF sleeve, HRP clusters on correlation distance $d = \sqrt{0.5(1 - \rho)}$ using **single linkage** (López de Prado, 2016), which joins the closest correlated pair first, orders the leaves, and splits risk by recursive bisection using inverse-variance cluster variances. Against equal weight within sleeves, HRP gave lower annualized volatility and a smaller maximum drawdown in all five archetypes; against inverse volatility within sleeves, it also gave lower volatility and a smaller drawdown in all five archetypes, while annualized returns were about the same. All of these differences come from one two-year validation window (2022–2023).

## Cash
Cash is not one of the nine ETFs and has no price history, so it is not in the backtested mix. The app only tells the user to keep a cash buffer separate from the invested money.

## The five groups
Mixes are shares of the invested money, in percent. Stock share rises with the group number: 0, 1, 2, 3, 4 (25, 30, 40, 55, 65%).

| # | Group name | Description | Stocks / Bonds / Real assets % | Why it fits |
|---|---|---|---|---|
| 0 | Young and Stretched | Around 39, with more debt than they have built up in assets. | 25 / 65 / 10 | Long horizon, but debt and almost no savings mean little capacity to absorb losses, so a safer mix fits until savings build up. |
| 1 | Cautious Near-Retirees | Around 60, modest income, very little cash, and no appetite for risk. | 30 / 60 / 10 | Protects what they have and guards against inflation. |
| 2 | Established Retirees | Around 70, wealthy, lots of cash, and no debt. | 40 / 50 / 10 | Preserves wealth and takes income from bonds. |
| 3 | Growing While Paying Debt | Around 50, high income, mostly stocks, and heavy debt. | 55 / 35 / 10 | Already growth-heavy, but heavy debt lowers how much risk they can carry. |
| 4 | Ready but Uninvested | Around 45, solid income, willing to take risk, but almost none of it in stocks. | 65 / 25 / 10 | Highest comfort with risk and less debt, so a stock-heavy start fits. |

## How the mixes were chosen
The mixes are normative target allocations chosen from each archetype's training-set financial profile (`reports/tables/archetype_profile_train.csv`), not the group's current holdings. Specifically, sleeve shares were set from four profile dimensions—median `age` (investment horizon), mean `risk_willingness` (stated comfort with financial risk), median debt-to-income (`dti`), and median liquid-assets-to-income (`liq_to_income`)—while inspecting current `equity_share` only to understand starting habits:
- **Group 0 (25 / 65 / 10):** Youngest median age (39) gives a long horizon, but high debt-to-income (0.69, negative median net worth) and thin liquidity (0.02 of income) leave little capacity to absorb losses, so stock exposure is held at 25%. This is the safest mix, which also makes the decision rule's step down to group 0 a step to a safer mix.
- **Group 1 (30 / 60 / 10):** Near retirement (median age 60) with zero risk willingness (0.00) and modest liquid cushions (0.04 of income), calling for a defensive 30% stock / 60% bond split.
- **Group 2 (40 / 50 / 10):** Oldest group (median age 70), debt-free (`dti` 0.00) with substantial liquid reserves (1.41× income), suited to wealth preservation and bond income (40% stocks / 50% bonds).
- **Group 3 (55 / 35 / 10):** Working-age (median age 50) with high risk comfort (0.93) and a 74% current stock share, moderated to 55% stocks because heavy debt (`dti` 1.17) limits safe portfolio volatility.
- **Group 4 (65 / 25 / 10):** Working-age (median age 45) with the highest risk willingness (1.06) and moderate debt (`dti` 0.41), supporting the highest stock allocation (65%).

Groups 0, 1, and 4 hold almost no stock today (median `equity_share` of 0%, 0%, and 3%), which is why copying observed holdings would leave risk-tolerant savers in Group 4 uninvested. All five mixes were fixed from the training profiles before any backtest result was seen.

## Backtest and evaluation decisions (fixed before any backtest)
- **Baselines:** (1) *Equal weight within sleeves* ($1/3$ per ETF inside each sleeve, scaled by the archetype's sleeve shares); (2) *Inverse-volatility within sleeves* ($1/\sigma_i$ normalized inside each sleeve from past returns only, ignoring correlations); and (3) *Fixed 60/40* (`SPY` / `AGG`, no archetype split) as a standard market reference.
- **Windows and return aggregation:** Training (`2016-01-05` to `2021-12-31`) provides the initial covariance estimation history, and validation (`2022-01-03` to `2023-12-29`) is the evaluation window (note that stocks and bonds fell together during the 2022 rate-hiking shock, weakening stock–bond diversification across all rules). Daily log returns from `features.daily_log_returns` are converted to simple returns ($e^r - 1$) before combining across assets. On each rebalance date, weights use an **expanding window** from 2016 containing strictly prior returns (minimum 252 trading days; no look-ahead).
- **Rebalancing, drift, costs, and risk-free rate:** Portfolios rebalance **quarterly** (first trading day of each calendar quarter) and drift with market prices between rebalances. Transaction costs are **0 bps** (commission-free liquid US ETFs; annualized turnover is reported alongside returns, and the backtest engine supports non-zero basis-point costs). The annualized risk-free rate for Sharpe ratios is **0.0%**, consistent with excluding cash from the nine-ETF dataset.
- **Metrics and success criterion:** Evaluated on validation (2022–2023) using compounded annualized return, annualized volatility ($\text{SD}_{\text{daily}} \times \sqrt{252}$), Sharpe ratio, maximum drawdown, and annualized turnover. Because HRP targets risk diversification without forecasting returns, success requires: (1) full constraint compliance on every rebalance date (non-negative weights summing to 1 and matching each archetype's sleeve shares within $10^{-6}$), (2) preserved risk ordering between the extremes (`A1` annualized volatility strictly below `A4`), and (3) lower validation annualized volatility than within-sleeve equal weight for at least 4 of the 5 archetypes.
- **Locked test period (2024–2025):** Kept strictly unloaded during development and validation (`portfolio.use_test: false` in `config.yaml`). It is reserved to be evaluated **once** for the final out-of-sample M6 report.

## Example households (medians of each group, for demo and testing)
| Household | Age | Income | Liquid assets | Debt (approx.) | Risk comfort | Expected group |
|---|---|---|---|---|---|---|
| A | 39 | $49,000 | $1,000 | $34,000 | low | 0 |
| B | 60 | $44,000 | $1,900 | $6,000 | low | 1 |
| C | 70 | $110,000 | $170,000 | $0 | average | 2 |
| D | 50 | $146,000 | $17,000 | $170,000 | average | 3 |
| E | 45 | $93,000 | $10,000 | $38,000 | average | 4 |
