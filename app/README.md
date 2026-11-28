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
- `lib/match.ts`: the matcher. Today it picks the nearest example household (a stand-in).
  Replace `matchHousehold` with a call to the trained model from `portfolio_pilot` when it is ready.
- `app/profile-flow.tsx`: the form, result and compare screens.

## Known limits
- The group comes from the stand-in matcher, not the trained model.
- Answers far from every example show a "rough guess" warning.
