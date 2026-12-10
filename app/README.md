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
The Stage 2 portfolio results (the HRP backtest) are produced by `python -m portfolio_pilot.run_portfolio`, run from the repo root. It writes the `results/portfolio_*` files and regenerates `app/data/group_history.json`. The app reads only these small files:

- `data/group_history.json`: the growth-of-$100 history for each group, up to `val_end` (the 2024–2025 test period is never used).
- `results/portfolio_weights_train.csv`, `results/portfolio_val_metrics.csv`, `results/portfolio_run_info.json`: the HRP fund weights and the 2022–2023 validation results, copied as they were produced.

To copy the results into the app (from `app/`):
```
npm run update-results
```
This writes `data/hrp_results.json`, which the funds card (HRP weights) and the history card (2022–2023 table) read. The app only shows what is in that file, so Vercel needs no Python.

To check the data is still in sync (mixes add to 100, funds exist in the prices file, history starts and ends
on the right dates and stops at `val_end`):
```
npm run check-data
```
It fails if `hrp_results.json` no longer matches the files in `results/`. The prices file is gitignored, so without it only the checks between `groups.json` and `group_history.json` run.

## Where things live
- `data/groups.json`: the five groups and their mixes (kept in sync with `config.yaml`).
- `data/hrp_results.json`: HRP fund weights and 2022–2023 validation results (copied from `results/` by `npm run update-results`).
- `lib/hrp.ts`: reads `hrp_results.json` for the components.
- `components/history-chart.tsx`: the history chart and the 2022–2023 table on the result screen.
- `lib/groups.ts`: the five groups, their mixes and the example households (from `PRD.md` / `DESIGN.md`).
- `data/model_final.json`: the final random forest (200 trees, refitted on training + validation) with its
  decision threshold: the same fitted forest as the evaluated pipeline `artifacts final_pipeline.joblib`,
  written by `python -m portfolio_pilot.final_eval` from the repo root. (`data/model_m5.json` is the M5
  version, kept for the record.)
- `lib/forest.ts`: runs the forest in the browser (no Python needed): the model inputs, the trees and the decision rule.
- `lib/model.ts`: turns the quiz answers into a group with `predictGroup`.
- `app/profile-flow.tsx`: the form, result and compare screens.

## The trained model
The group comes from the M5 random forest. The quiz answers become the model's seven inputs (age, risk comfort, income, net worth, savings, savings relative to income, and a flag for zero income), the 200 trees vote, and the decision rule steps down to the safer neighbouring group when the vote is close. The quiz has no debt question: net worth already has debt subtracted.

After the final evaluation, check the app still gives exactly the saved pipeline's answers:
    npm run check-model
This confirms the quiz answers become the same inputs as the Python function, and that for the fixed records in
`scripts/final-cases.json` (written by `final_eval` from the saved pipeline) the browser code gives the same
probabilities, the same group, and the same group after the decision rule. It needs Node 22.6 or newer.

## Known limits
- Results are shown as a "rough guess" when the model gives its chosen group less than a 50% chance.
- The example households on the first question do not always land in their own group. The decision rule moves example E from group 4 to group 3.
- Education only, not advice.
