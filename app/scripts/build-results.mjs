// Copies the HRP weights and the 2022-2023 validation results from results/ into app/data/hrp_results.json.
// Usage: npm run update-results [-- <path to Portfolio-Pilot repo>]
// Run `python -m portfolio_pilot.run_portfolio` first (from the repo root) so results/ is current.
import { writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { readResults, resultsAvailable } from "./results-data.mjs";

const appRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repo = resolve(process.argv[2] ?? process.env.PORTFOLIO_PILOT_REPO ?? resolve(appRoot, ".."));

if (!resultsAvailable(repo)) {
  console.error(`The portfolio results are missing in ${repo}/results. Run \`python -m portfolio_pilot.run_portfolio\` from the repo root first.`);
  process.exit(1);
}
const out = readResults(repo);
writeFileSync(resolve(appRoot, "data/hrp_results.json"), JSON.stringify(out, null, 1) + "\n");
console.log(`Wrote data/hrp_results.json: ${Object.keys(out.weights).length} groups, validation ${out.val_range[0]} to ${out.val_range[1]}`);
