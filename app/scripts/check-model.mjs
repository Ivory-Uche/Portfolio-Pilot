// Checks that the app's copy of the M5 model gives the same answers as the Python model.
// Usage: npm run check-model [-- <path to Portfolio-Pilot repo>]
//  1. The 7 model inputs built from a household's answers match the Python function featurize_intake (scripts/model-cases.json).
//  2. If the repo's validation data is present, the forest reproduces results/m5_val_predictions.csv for every household
//     (probabilities, the raw group, and the group after the decision rule).
// Needs Node 22.6 or newer (it loads lib/forest.ts directly).
import { existsSync, readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { decide, featurize, forestProbabilities } from "../lib/forest.ts";

const appRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repo = resolve(process.argv[2] ?? process.env.PORTFOLIO_PILOT_REPO ?? resolve(appRoot, ".."));
const readJson = (path) => JSON.parse(readFileSync(path, "utf8"));
const forest = readJson(resolve(appRoot, "data/model_m5.json"));

const problems = [];
const notes = [];

// 1. Inputs
const { caps, cases } = readJson(resolve(appRoot, "scripts/model-cases.json"));
if (caps.liq_to_income !== forest.caps.liq_to_income) {
  notes.push("model-cases.json was made with different caps than model_m5.json: skipped the input check (regenerate it from export_model.featurize_intake).");
} else {
  for (const c of cases) {
    const x = featurize(forest, c);
    const bad = x.findIndex((value, i) => Math.abs(value - c.x[i]) > 1e-9);
    if (bad >= 0) problems.push(`Inputs differ for age ${c.age}, income ${c.income}: ${forest.features[bad]} is ${x[bad]}, Python gives ${c.x[bad]}`);
  }
}

// 2. Predictions
const parseCsv = (path) => {
  const [header, ...lines] = readFileSync(path, "utf8").trim().split(/\r?\n/);
  const cols = header.split(",");
  return lines.map((line) => Object.fromEntries(line.split(",").map((value, i) => [cols[i], value])));
};
const valFile = resolve(repo, "data/processed/scf_val.csv");
const predFile = resolve(repo, "results/m5_val_predictions.csv");
let compared = 0;
if (!existsSync(valFile) || !existsSync(predFile)) {
  notes.push("Validation data or results/m5_val_predictions.csv not found: skipped the prediction check.");
} else {
  const saved = new Map(parseCsv(predFile).map((row) => [row.household_id, row]));
  for (const row of parseCsv(valFile)) {
    const expected = saved.get(row.household_id);
    if (!expected) continue;
    const proba = forestProbabilities(forest, forest.features.map((name) => Number(row[name])));
    const { raw, chosen } = decide(forest, proba);
    compared += 1;
    const probaOff = proba.some((p, i) => Math.abs(p - Number(expected[`random_forest_p${forest.classes[i]}`])) > 1e-9);
    if (probaOff || raw !== Number(expected.random_forest) || chosen !== Number(expected.random_forest_with_rule)) {
      problems.push(`Household ${row.household_id}: the app gives ${raw}/${chosen}, the saved predictions say ${expected.random_forest}/${expected.random_forest_with_rule}`);
      if (problems.length > 10) break;
    }
  }
  if (compared === 0) problems.push("No household in scf_val.csv matched m5_val_predictions.csv");
}

for (const note of notes) console.log(`note: ${note}`);
if (problems.length) {
  console.error(`Model check failed (${problems.length}):`);
  for (const p of problems) console.error(` - ${p}`);
  process.exit(1);
}
console.log(`OK: inputs match Python for ${cases.length} cases${compared ? `, and ${compared} validation households give the saved M5 predictions` : ""}.`);
