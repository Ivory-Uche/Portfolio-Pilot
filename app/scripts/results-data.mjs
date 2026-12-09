// Reads the HRP portfolio results from the repo's results/ folder and returns the small summary the app shows.
// Used by build-results.mjs (writes app/data/hrp_results.json) and by check-data.mjs (checks it is up to date).
// This only converts files: the numbers come from the Stage 2 backtest, run with `python -m portfolio_pilot.run_portfolio`.
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

const parseCsv = (path) => {
  const [header, ...lines] = readFileSync(path, "utf8").trim().split(/\r?\n/);
  const cols = header.split(",");
  return lines.map((line) => Object.fromEntries(line.split(",").map((value, i) => [cols[i], value])));
};
const round = (value, digits) => Number(Number(value).toFixed(digits));

export const RESULT_FILES = ["portfolio_weights_train.csv", "portfolio_val_metrics.csv", "portfolio_run_info.json"];

export function resultsAvailable(repo) {
  return RESULT_FILES.every((name) => existsSync(resolve(repo, "results", name)));
}

export function readResults(repo) {
  const dir = resolve(repo, "results");
  const info = JSON.parse(readFileSync(resolve(dir, "portfolio_run_info.json"), "utf8"));
  const funds = ["SPY", "VEA", "VWO", "AGG", "TLT", "TIP", "VNQ", "GLD", "DBC"];

  const weights = {};
  for (const row of parseCsv(resolve(dir, "portfolio_weights_train.csv"))) {
    if (row.method !== "hrp") continue;
    weights[row.archetype.replace("A", "")] = Object.fromEntries(funds.map((f) => [f, round(row[f], 4)]));
  }

  const pick = (row) => ({
    ann_return: round(row.ann_return, 4),
    ann_vol: round(row.ann_vol, 4),
    max_drawdown: round(row.max_drawdown, 4),
    end_value_100: round(row.end_value_100, 2),
  });
  const validation = {};
  let reference = null;
  for (const row of parseCsv(resolve(dir, "portfolio_val_metrics.csv"))) {
    if (row.archetype === "ref") reference = { label: row.label, ...pick(row) };
    else if (row.method === "hrp" || row.method === "equal_weight") {
      const id = row.archetype.replace("A", "");
      validation[id] = { ...validation[id], [row.method]: pick(row) };
    }
  }

  return {
    source: "results/portfolio_weights_train.csv, results/portfolio_val_metrics.csv",
    train_range: info.train_range,
    val_range: info.val_range,
    weights,
    validation,
    reference,
  };
}
