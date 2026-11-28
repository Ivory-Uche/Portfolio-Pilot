// Checks that the app's data still matches the repository.
// Usage: npm run check-data [-- <path to Portfolio-Pilot repo>]
// Always checks groups.json and group_history.json against each other.
// If the repo's ETF prices file is present, also checks the history is up to date with it and with config.yaml.
// Exits with an error if anything is out of sync (run `python -m portfolio_pilot.run_portfolio` from the repo root to rebuild the history).
import { existsSync, readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { readResults, resultsAvailable } from "./results-data.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const appRoot = resolve(here, "..");
const repo = resolve(process.argv[2] ?? process.env.PORTFOLIO_PILOT_REPO ?? resolve(appRoot, ".."));
const readJson = (path) => JSON.parse(readFileSync(path, "utf8"));

const problems = [];
const notes = [];
const fail = (text) => problems.push(text);

const { groups, sleeves } = readJson(resolve(appRoot, "data/groups.json"));
const history = readJson(resolve(appRoot, "data/group_history.json"));

// 1. groups.json is internally consistent.
const sleeveFunds = new Set([...sleeves.stock, ...sleeves.bond, ...sleeves.real]);
let totalShare = 0;
for (const g of groups) {
  totalShare += g.share;
  if (g.stock + g.bond + g.real !== 100) fail(`Group ${g.id} (${g.name}): stock + bond + real is ${g.stock + g.bond + g.real}, not 100`);
  for (const etf of g.etfs) if (!sleeveFunds.has(etf)) fail(`Group ${g.id} (${g.name}): ${etf} is not in the stock, bond or real-asset sleeves`);
  if (g.real > 0 && !g.etfs.some((e) => sleeves.real.includes(e))) fail(`Group ${g.id} (${g.name}): has real assets but no real-asset fund`);
  if (g.stock > 0 && !g.etfs.some((e) => sleeves.stock.includes(e))) fail(`Group ${g.id} (${g.name}): has stocks but no stock fund`);
  if (g.bond > 0 && !g.etfs.some((e) => sleeves.bond.includes(e))) fail(`Group ${g.id} (${g.name}): has bonds but no bond fund`);
}
if (totalShare !== 100) fail(`Group shares add up to ${totalShare}, not 100`);

// 2. group_history.json covers every group.
for (const g of groups) if (!history.groups?.[g.id]?.points?.length) fail(`group_history.json has no history for group ${g.id} (${g.name})`);

// 2b. ...and was built from the mixes and funds now in groups.json.
for (const g of groups) {
  const built = history.mixes?.[g.id];
  const same = built && built.stock === g.stock && built.bond === g.bond && built.real === g.real && JSON.stringify(built.etfs) === JSON.stringify(g.etfs);
  if (!same) fail(`group_history.json was built from a different mix or fund list for group ${g.id} (${g.name})`);
}

// 2c. hrp_results.json (HRP weights and 2022-2023 results shown in the app) matches the groups.
const hrp = readJson(resolve(appRoot, "data/hrp_results.json"));
for (const g of groups) {
  const w = hrp.weights?.[g.id];
  if (!w) { fail(`hrp_results.json has no weights for group ${g.id} (${g.name})`); continue; }
  const sum = (list) => list.reduce((s, e) => s + (w[e] ?? 0), 0) * 100;
  const total = Object.values(w).reduce((s, v) => s + v, 0) * 100;
  if (Math.abs(total - 100) > 0.5) fail(`Group ${g.id} (${g.name}): HRP weights add up to ${total.toFixed(1)}%, not 100`);
  for (const [sleeve, expected] of [["stock", g.stock], ["bond", g.bond], ["real", g.real]]) {
    if (Math.abs(sum(sleeves[sleeve]) - expected) > 0.5) fail(`Group ${g.id} (${g.name}): HRP ${sleeve} weights are ${sum(sleeves[sleeve]).toFixed(1)}%, groups.json says ${expected}%`);
  }
  if (!hrp.validation?.[g.id]?.hrp || !hrp.validation?.[g.id]?.equal_weight) fail(`hrp_results.json has no validation results for group ${g.id} (${g.name})`);
}
if (hrp.val_range?.[1] > (history.end ?? "")) fail(`hrp_results.json validation ends ${hrp.val_range[1]} but the history ends ${history.end}`);

// 2d. ...and is up to date with the repo's results/ folder (when it is present).
if (resultsAvailable(repo)) {
  if (JSON.stringify(readResults(repo)) !== JSON.stringify(hrp)) fail("hrp_results.json is out of date with results/ (run `npm run update-results`)");
} else {
  notes.push("results/ not found: skipped the HRP results check.");
}

// 3. Against the repo (only when the prices file is available; it is gitignored, so Vercel does not have it).
const configPath = resolve(repo, "config.yaml");
if (!existsSync(configPath)) {
  notes.push(`config.yaml not found at ${repo}: skipped the repo checks.`);
} else {
  const config = readFileSync(configPath, "utf8");
  const pick = (key) => config.match(new RegExp("^[ \t]*" + key + ":[ \t]*\"?([^\" \t#]+)\"?", "m"))?.[1].trim();
  const valEnd = pick("val_end");
  const csvPath = resolve(repo, pick("etf_prices_file") ?? "");
  if (!valEnd) fail("val_end not found in config.yaml");
  else if (history.end > valEnd) fail(`History ends ${history.end}, after val_end ${valEnd} (it would use the test period)`);

  if (!existsSync(csvPath)) {
    notes.push(`ETF prices file not found (${csvPath}): skipped the price checks.`);
  } else if (valEnd) {
    const [header, ...lines] = readFileSync(csvPath, "utf8").trim().split(/\r?\n/);
    const cols = header.split(",").slice(1);
    for (const g of groups) for (const etf of g.etfs) if (!cols.includes(etf)) fail(`Group ${g.id} (${g.name}): ${etf} is not in the ETF prices file`);
    const usable = lines
      .map((line) => line.split(","))
      .filter(([date, ...vals]) => date <= valEnd && vals.length === cols.length && vals.every((v) => Number(v) > 0));
    const first = usable[0]?.[0];
    const last = usable.at(-1)?.[0];
    if (first && history.start !== first) fail(`History starts ${history.start} but the prices file starts ${first}`);
    if (last && history.end !== last) fail(`History ends ${history.end} but the last usable price date up to ${valEnd} is ${last}`);
  }
}

for (const note of notes) console.log(`note: ${note}`);
if (problems.length) {
  console.error(`Data is out of sync (${problems.length}):`);
  for (const p of problems) console.error(` - ${p}`);
  console.error("Fix groups.json, or run `python -m portfolio_pilot.run_portfolio` from the repo root to rebuild the history.");
  process.exit(1);
}
console.log(`OK: ${groups.length} groups, history ${history.start} to ${history.end}.`);
