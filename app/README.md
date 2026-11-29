# Portfolio Pilot (prototype)

Answer five questions, see which household group you resemble and a sample stock/bond/real-asset mix.
Educational example, not financial advice.

## Run it
```
npm install
npm run dev      # http://localhost:3000
npm run build    # type-check and production build
```

## Update the chart from the repository
From the repository root (the parent of `app/`):
```
python -m portfolio_pilot.run_portfolio
```
This reads `config.yaml` and the ETF prices up to `val_end` (the 2024–2025 test period is never loaded), writes the Stage 2 portfolio results to `results/`, and regenerates `app/data/group_history.json` from the HRP backtest. Re-run `python -m portfolio_pilot.run_portfolio` whenever the prices, the mixes in `config.yaml` / `data/groups.json`, or `val_end` change, then rebuild the app.

That run also writes the HRP fund weights and the 2022–2023 validation results to `results/`. Copy them into the app with (from `app/`):
```
npm run update-results
```
This writes `data/hrp_results.json`, which the funds card (HRP weights) and the history card (2022–2023 table) read. The app only shows what is in that file, so Vercel needs no Python.

To check the data is still in sync (mixes add to 100, funds exist in the prices file, history starts and ends
on the right dates and stops at `val_end`):
```
npm run check-data
```
It fails if the history is stale (re-run `python -m portfolio_pilot.run_portfolio` from the repo root to refresh it). The prices file is gitignored, so without it only the checks between `groups.json` and `group_history.json` run.

## Where things live
- `data/groups.json`: the five groups and their mixes (kept in sync with `config.yaml`).
- `data/hrp_results.json`: HRP fund weights and 2022–2023 validation results (copied from `results/` by `npm run update-results`).
- `lib/hrp.ts`: reads `hrp_results.json` for the components.
- `components/history-chart.tsx`: the history chart and the 2022–2023 table on the result screen.
- `lib/groups.ts`: the five groups, their mixes and the example households (from `PRD.md` / `DESIGN.md`).
- `data/model_m5.json`: the trained M5 random forest (200 trees) with its decision threshold, written by `python -m portfolio_pilot.export_model` from the repo root.
- `lib/forest.ts`: runs the forest in the browser (no Python needed): the model inputs, the trees and the decision rule.
- `lib/model.ts`: turns the quiz answers into a group with `predictGroup`.
- `app/profile-flow.tsx`: the form, result and compare screens.

## The trained model
The group comes from the M5 random forest. The quiz answers become the model's seven inputs (age, risk comfort, income, net worth, savings, savings relative to income, and a flag for zero income), the 200 trees vote, and the decision rule steps down to the safer neighbouring group when the vote is close. The quiz has no debt question: net worth already has debt subtracted.

After re-exporting the model, check the app still gives the same answers as Python:
```
npm run check-model
```
This confirms the quiz answers become the same inputs as the Python function, and that every validation household gets the saved M5 prediction (`results/m5_val_predictions.csv`). It needs Node 22.6 or newer. Without the repo's `data/processed/` and `results/` folders only the input check runs. `scripts/model-cases.json` holds the input cases made with the Python function `featurize_intake`.

## Known limits
- Results are shown as a "rough guess" when the model gives its chosen group less than a 50% chance.
- The example households on the first question do not always land in their own group. The decision rule moves example E from group 4 to group 3.
- Education only, not advice.
