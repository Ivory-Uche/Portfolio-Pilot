# PortfolioPilot: Design Note

How a household's group becomes a sample ETF mix, and the example households used to test it.
`data/groups.json` is the data version of this note. If the two disagree, fix them together.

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

Real assets are a fixed 10% for every group (placeholder: confirm before the backtest, and do not change it after seeing results).

## Cash
Cash is not one of the nine ETFs and has no price history, so it is not in the backtested mix. The app only tells the user to keep a cash buffer separate from the invested money.

## The five groups
Mixes are shares of the invested money, in percent. Stock share rises in the order 1, 2, 0, 3, 4.

| # | Group name | Description | Stocks / Bonds / Real assets % | Why it fits |
|---|---|---|---|---|
| 0 | Young and Stretched | Around 39, with more debt than they have built up in assets. | 50 / 40 / 10 | Long horizon, but debt and almost no savings limit how much risk they can carry. |
| 1 | Cautious Near-Retirees | Around 60, modest income, very little cash, and no appetite for risk. | 30 / 60 / 10 | Protects what they have and guards against inflation. |
| 2 | Established Retirees | Around 70, wealthy, lots of cash, and no debt. | 40 / 50 / 10 | Preserves wealth and takes income from bonds. |
| 3 | Growing While Paying Debt | Around 50, high income, mostly stocks, and heavy debt. | 55 / 35 / 10 | Already growth-heavy, but heavy debt lowers how much risk they can carry. |
| 4 | Ready but Uninvested | Around 45, solid income, willing to take risk, but almost none of it in stocks. | 65 / 25 / 10 | Highest comfort with risk and less debt, so a stock-heavy start fits. |

## How the mixes were chosen
TODO (team to write): the mixes are target allocations chosen from each group's profile, not the group's current holdings. Name the profile variables used (age, risk willingness, debt-to-income, liquid assets to income; see `reports/tables/archetype_profile_train.csv`), note that groups 0, 1 and 4 hold little stock today, and state that the mixes were fixed before any backtest result was seen.

## Still to decide (before any backtest)
- Baselines to compare against (for example equal weight, 60/40, minimum-variance).
- Success metrics and thresholds (return, volatility, Sharpe, maximum drawdown, constraint compliance).
- Backtest windows, covariance estimation window, rebalancing frequency and transaction costs.
- What the locked test period (2024-2025) is used for, and that it is used once.

## Example households (medians of each group, for demo and testing)
| Household | Age | Income | Liquid assets | Debt (approx.) | Risk comfort | Expected group |
|---|---|---|---|---|---|---|
| A | 39 | $49,000 | $1,000 | $34,000 | low | 0 |
| B | 60 | $44,000 | $1,900 | $6,000 | low | 1 |
| C | 70 | $110,000 | $170,000 | $0 | average | 2 |
| D | 50 | $146,000 | $17,000 | $170,000 | average | 3 |
| E | 45 | $93,000 | $10,000 | $38,000 | average | 4 |
