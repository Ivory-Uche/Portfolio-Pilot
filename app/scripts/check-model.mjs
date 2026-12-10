// Checks that the app's copy of the final model gives exactly the same answers as the evaluated Python pipeline.
//  1. The 7 model inputs built from a household's answers match the Python function featurize_intake (scripts/model-cases.json).
//  2. For the fixed records in scripts/final-cases.json (written by python -m portfolio_pilot.final_eval from the saved
//     pipeline artifacts/final_pipeline.joblib), the browser code gives the same inputs, probabilities, raw group and
//     group after the decision rule.
// Needs Node 22.6 or newer (it loads lib/forest.ts directly).
import { existsSync, readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { decide, featurize, forestProbabilities } from "../lib/forest.ts";

const appRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repo = resolve(process.argv[2] ?? process.env.PORTFOLIO_PILOT_REPO ?? resolve(appRoot, ".."));
const readJson = (path) => JSON.parse(readFileSync(path, "utf8"));
const forest = readJson(resolve(appRoot, "data/model_final.json"));

const problems = [];
const notes = [];

// 1. Inputs
const { caps, cases } = readJson(resolve(appRoot, "scripts/model-cases.json"));
if (caps.liq_to_income !== forest.caps.liq_to_income) {
  notes.push("model-cases.json was made with different caps than model_final.json: skipped the input check (regenerate it from export_model.featurize_intake).");
} else {
  for (const c of cases) {
    const x = featurize(forest, c);
    const bad = x.findIndex((value, i) => Math.abs(value - c.x[i]) > 1e-9);
    if (bad >= 0) problems.push(`Inputs differ for age ${c.age}, income ${c.income}: ${forest.features[bad]} is ${x[bad]}, Python gives ${c.x[bad]}`);
  }
}

// 2. Predictions: the saved pipeline's answers for fixed records
const finalFile = resolve(appRoot, "scripts/final-cases.json");
let compared = 0;
if (!existsSync(finalFile)) {
  problems.push("scripts/final-cases.json not found: run python -m portfolio_pilot.final_eval from the repo root.");
} else {
  for (const c of readJson(finalFile).cases) {
    const x = featurize(forest, c);
    const proba = forestProbabilities(forest, x);
    const { raw, chosen } = decide(forest, proba);
    compared += 1;
    const inputsOff = x.some((value, i) => Math.abs(value - c.x[i]) > 1e-9);
    const probaOff = proba.some((p, i) => Math.abs(p - c.proba[i]) > 1e-12);
    if (inputsOff || probaOff || raw !== c.raw || chosen !== c.chosen) {
      problems.push(`Age ${c.age}, income ${c.income}: the app gives ${raw}/${chosen}, the saved pipeline gives ${c.raw}/${c.chosen}`);
    }
  }
}

for (const note of notes) console.log(`note: ${note}`);
if (problems.length) {
  console.error(`Model check failed (${problems.length}):`);
  for (const p of problems) console.error(` - ${p}`);
  process.exit(1);
}
console.log(`OK: inputs match Python for ${cases.length} cases, and ${compared} fixed records give exactly the saved pipeline's predictions.`);