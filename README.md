# PortfolioPilot

Data-driven investor profiling and diversified ETF allocation for self-directed retail investors
(IE 7275, Fall 2026, group Top Research: Juan P. Beltran B. and Onyinyechi Ivory Uche).

**Problem.** Questionnaire-based robo-advisor risk scores rely on platform-set thresholds. We learn
investor archetypes from household survey data, predict a new user's archetype from five intake answers
(age, risk willingness, income, net worth, liquid assets), and build an archetype-constrained portfolio
with Hierarchical Risk Parity.
**Intended user.** Self-directed retail investors who want an educational view of their risk profile.
The project gives no personalised financial or tax advice and places no trades.

## Data

| Data | Source | Version / date | License | How to obtain |
|---|---|---|---|---|
| Survey of Consumer Finances 2025, summary extract | Board of Governors of the Federal Reserve System | 2025 survey, file `SCFP2025.csv`, downloaded 2026-10-20 | Public-domain U.S. government data | Download the "Summary Extract Public Data" (CSV) for 2025 from https://www.federalreserve.gov/econres/scfindex.htm, unzip, save as `data/raw/SCFP2025.csv` |
| Daily adjusted ETF prices (SPY, VEA, VWO, AGG, TLT, TIP, VNQ, GLD, DBC), 2016-01-01 to 2025-12-31 | Yahoo Finance via `yfinance` | download date recorded in `data/raw/etf_download_meta.json` | Yahoo terms of use: personal/research use, not redistributed here | `python -m portfolio_pilot.download_etf` |

Raw data is read-only and is not committed (see `.gitignore`). All derived data is rebuilt from it.


### The ETF data is prepared and kept locked

The ETF data was downloaded and cleaned in M3, and it has stayed untouched since:

```bash
python -m portfolio_pilot.download_etf   # writes data/raw/PortfolioPilot_ETF_Prices.csv (not committed)
```

Its time-based split is fixed in `config.yaml` (`etf.train_end`, `etf.val_end`):

| Period | Dates | Role |
|---|---|---|
| Training | 2016–2021 | Estimate covariances for HRP |
| Validation | 2022–2023 | Compare HRP with an equal-weight portfolio |
| Test | 2024–2025 | Locked until M6; used once, in the final M6 evaluation (tag `m6-freeze`) |

The split is chronological, so the future never informs the past. The 2024–2025 test period was not used at any milestone before M6.


## How PortfolioPilot fits together: two stages, two datasets

PortfolioPilot answers two questions in turn, and each one uses a different dataset and a different kind of method.

| | Stage 1: Who is this investor? | Stage 2: What should they invest in? |
|---|---|---|
| **Data** | 2025 Survey of Consumer Finances (SCF), summary extract | Daily adjusted prices of nine ETFs (SPY, VEA, VWO, AGG, TLT, TIP, VNQ, GLD, DBC), 2016–2025 |
| **Input** | A user's five intake answers (age, risk willingness, income, net worth, liquid assets) | The user's predicted archetype and its growth/defensive split |
| **Method** | A learned classifier that predicts one of five investor archetypes (A0 most conservative to A4 most growth-oriented) | Hierarchical Risk Parity (HRP; López de Prado, 2016, *The Journal of Portfolio Management, 42*(4), 59–69), a portfolio-construction rule that turns ETF returns into weights |
| **How it is evaluated** | Survey-weighted macro F1 and severe over-risk rate, by cross-validation and on the validation households | A backtest: return, volatility and maximum drawdown over a later period |
| **Code** | `dataset.py`, `features.py`, `models/`, `evaluate.py`, `run_baselines.py`, `tune.py` | `download_etf.py`, the ETF functions in `clean.py`, `split.split_returns_by_time`, `sleeves.py`, `hrp.py`, `backtest.py`, `run_portfolio.py` |


## Setup

Python 3.10 or newer. From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The second install makes `src/portfolio_pilot/` importable from the notebooks, the tests, and the app.

## Reproduce every result

1. Put the SCF file in `data/raw/` (or let the code download it, see the table above) and run `python -m portfolio_pilot.download_etf`.
2. Run the notebooks in `notebooks/` in order, top to bottom:

| Notebook | What it does | Writes |
|---|---|---|
| `01_clean_and_split.ipynb` | Loads and cleans the SCF and ETF data, splits both before any exploration | `data/processed/` |
| `02_eda.ipynb` | Features with training-fitted caps, outlier checks, correlations, ETF exploration | `reports/figures/`, `reports/tables/` |
| `03_archetypes.ipynb` | Chooses the number of archetypes, fits them, labels every household | `data/processed/scf_*.csv`, `reports/` |
| `04_pca.ipynb` | PCA on the SCF clustering variables and on the ETF returns | `reports/` |
| `05_baselines.ipynb` | Runs the M4 baselines (`run_baselines`) and displays the results table and figures | `results/` |
| `06_error_analysis.ipynb` | M5 error analysis of the carried-forward model; reads `results/m5_val_predictions.csv` and retrains nothing | `results/figures/` |
| `07_portfolio_hrp.ipynb` | Stage 2: builds the HRP portfolios within sleeves on the training returns and compares them with the baselines on the validation window (2022–2023) | none (the committed Stage 2 results come from `run_portfolio`) |


M4 results can also be rebuilt without the notebook, with one command from the project root:

    python -m portfolio_pilot.run_baselines

It rebuilds the M3 data, fits the reference and baseline models, and writes the results table, supporting tables and figures to `results/`. The test set is never loaded at M4 (`evaluation.use_test: false` in `config.yaml`). The small files in `results/` are committed; `data/` and `reports/` outputs are not.

M5 results (tuning, comparison and checks) are rebuilt with these commands, in this order:

    python -m portfolio_pilot.tune      # about 5 minutes; the random forest takes most of it
    python -m portfolio_pilot.checks    # ablation and label-refit checks for the carried-forward model
    pytest tests/test_m5_no_leakage.py  # the leakage tests required at M5

`tune` tunes every candidate by stratified 5-fold cross-validation on the training households only, choosing the
setting with the best mean survey-weighted macro F1, then compares the tuned finalists once on the validation
households. The search spaces are in `config.yaml` (`tuning.candidates`):

| Candidate | File | Search space |
|---|---|---|
| 1. k-NN, tuned | `models/knn.py` | k × distance × weighting: 40 settings |
| 2. k-NN on principal components | `models/candidates.py` | number of components × k: 42 settings |
| 3. k-NN with k-means cluster features | `models/candidates.py` | number of segments × k: 40 settings |
| Extra (beyond the course): random forest | `models/candidates.py` | depth × leaf size × features per split: 40 settings |

Scaling, PCA and the k-means behind the cluster features are pipeline steps, refitted inside every fold, and the
tuned models are scored by the same `evaluate.py` as the M4 baselines. The M5 commands write to `results/`:

| File | Contents |
|---|---|
| `m5_tuning_log.csv` | every setting tried, its seed, and the mean and SD of its cross-validated scores |
| `m5_comparison.csv`, `m5_results_table.csv` | the reference, the M4 baselines as they were, and the tuned finalists |
| `m5_val_predictions.csv` | every model's validation predictions (read by notebook 06) |
| `m5_decision_rule.csv` | the conservative decision rule's thresholds and their error cost on validation |
| `m5_ablation.csv`, `m5_label_refit_cv.csv` | the checks written by `checks` |
| `m5_run_info.json` | settings, timing and library versions |
| `figures/m5_fig*.png` | validation curves, confusion matrix, accuracy by group |

Every count quoted in the report is saved to `reports/numbers.json`. The figures and tables the notebooks write under `reports/` are exploratory and are not committed; the notebooks keep them as outputs.
Settings (paths, random seed, split sizes, clustering options, ETF dates) are in `config.yaml`.
The k-selection in notebook 03 takes a few minutes; set `clustering.n_bootstrap` to 3 for a quick test.

### Stage 2: ETF portfolios (HRP)

The Stage 2 validation results (2022–2023) are rebuilt with one command from the project root. It needs `data/raw/PortfolioPilot_ETF_Prices.csv` (see `python -m portfolio_pilot.download_etf` above):

    python -m portfolio_pilot.run_portfolio

It estimates the Hierarchical Risk Parity weights inside three sleeves (stock: SPY, VEA, VWO; bond: AGG, TLT, TIP; real: VNQ, GLD, DBC), scaled to each archetype's target sleeve shares in `config.yaml` (`portfolio.archetypes`). It backtests them with a quarterly rebalance on an expanding window, and compares them with equal weight within sleeves, inverse volatility within sleeves, and a 60/40 SPY/AGG reference. The 2024–2025 returns are dropped on load (`portfolio.use_test: false`). It writes `results/portfolio_*.csv`, `results/portfolio_run_info.json` and `results/figures/portfolio_fig*.png`, and regenerates `app/data/group_history.json`.

### M6: the final evaluation and the app model

`python -m portfolio_pilot.final_eval` is the single evaluation on the locked test set. It was run **once**, on the commit tagged `m6-freeze`, with the settings frozen in `config.yaml` (`final:`); its results are committed in `results/m6_*` (`m6_final_eval_info.json` records the commit, tag and library versions). It is the only code that reads the test set, and it refuses to run a second time without `--force`. **Do not re-run it** to reproduce the results; read the committed files instead. Running it also writes the fitted pipeline to `artifacts/final_pipeline.joblib` (not committed) and the model the web app runs to `app/data/model_final.json`. The 6 app tests in `tests/test_app.py` that need that pipeline are skipped when the file is missing.

`python -m portfolio_pilot.export_model` exports the earlier M5 random forest (fit on training data only) for the app.

### Tests

Run all the tests with `pytest`. The M5 leakage tests are in `tests/test_m5_no_leakage.py`; `tests/test_m4_no_leakage.py` holds the M4 checks; `tests/test_app.py` checks the served pipeline and the app's inputs.


## License

Our code is released under the MIT License (see `LICENSE`). The license covers our code only.
We do not own the data: the Survey of Consumer Finances belongs to the Federal Reserve Board and the ETF prices
come from Yahoo Finance, each under its own terms (see the Data table above). Neither dataset is included in this repository.
The project is educational and is not financial advice.

## Project structure

```
config.yaml        paths, random seeds, and settings in one place
src/portfolio_pilot/
    clean.py       fixes errors, duplicates, and impossible values (SCF and ETF)
    split.py       train/validation/test splits, with a fixed seed
    prepare.py     caps, scaling, and weighted sampling, fitted on training data only
    features.py    engineered features and ETF returns
    models/        archetypes.py (clustering), reference.py and baselines.py (M4 models),
                   knn.py (k-NN, M4 baseline and M5 candidate 1), candidates.py (M5 candidates)
    dataset.py     rebuilds the M3 data for modelling; the test set is dropped
    data_access.py downloads the SCF file if it is missing
    evaluate.py    survey-weighted metrics and cross-validation
    plots.py       M4 figures
    run_baselines.py  one command that writes every M4 result to results/
    tune.py        one command that tunes the M5 candidates and writes every M5 result to results/
    tune_plots.py  M5 validation curves
    checks.py      M5 ablation and label-refit checks
    config.py      reads config.yaml and records the numbers quoted in the report
    download_etf.py  downloads the ETF prices
    sleeves.py     the stock/bond/real sleeves and the archetype target shares
    hrp.py         Hierarchical Risk Parity weights
    backtest.py    quarterly-rebalance backtest and risk metrics
    portfolio_plots.py  Stage 2 figures
    run_portfolio.py  one command that writes every Stage 2 result to results/
    export_model.py  exports the M5 random forest for the app
    final_eval.py  the single M6 test evaluation (the only code that reads the test set)
    serving.py, predict.py  the served pipeline (raw answers to archetype) and its input checks
notebooks/         numbered notebooks
reports/figures/   the figures used in the report
app/               the PortfolioPilot web app (Next.js, see app/README.md)
results/           M4, M5, Stage 2 and M6 result tables and figures (small files, committed)
tests/             tests for our own functions, the M4 and M5 leakage tests, and the app tests
```
