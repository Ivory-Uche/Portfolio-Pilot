// M6 ...
// Runs the exported final random forest (data/model_final.json) in plain TypeScript. No imports on purpose:
// scripts/check-model.mjs loads this file directly to compare it with the saved Python predictions.
export type Tree = {
  feature: number[];
  threshold: number[];
  children_left: number[];
  children_right: number[];
  values: (number[] | null)[];
};

export type Forest = {
  features: string[];
  caps: { dti: number; liq_to_income: number };
  classes: number[];
  tau: number;
  trees: Tree[];
};

// The seven model inputs, in CLASSIFIER_FEATURES order (the same as `featurize_intake` in export_model.py).
// risk is the survey scale: 0 = no risk, 1 = average, 2 = above average.
export function featurize(forest: Forest, input: { age: number; risk: number; income: number; networth: number; liquid: number }): number[] {
  const cap = forest.caps.liq_to_income;
  const nonpositive = input.income <= 0;
  const ratio = nonpositive ? (input.liquid > 0 ? cap : 0) : Math.min(input.liquid / input.income, cap);
  return [
    input.age,
    input.risk,
    Math.asinh(input.income),
    Math.asinh(input.networth),
    Math.asinh(input.liquid),
    Math.asinh(ratio),
    nonpositive ? 1 : 0,
  ];
}

// Average of every tree's leaf class shares (the same as the Python model's predict_proba).
// scikit-learn casts the inputs to 32-bit floats before comparing them with the split thresholds, so we do too.
export function forestProbabilities(forest: Forest, x: number[]): number[] {
  const input = x.map((value) => Math.fround(value));
  const proba = forest.classes.map(() => 0);
  for (const tree of forest.trees) {
    let node = 0;
    while (tree.children_left[node] !== -1) {
      node = input[tree.feature[node]] <= tree.threshold[node] ? tree.children_left[node] : tree.children_right[node];
    }
    const leaf = tree.values[node] as number[];
    const total = leaf.reduce((sum, value) => sum + value, 0);
    leaf.forEach((value, i) => {
      proba[i] += value / total;
    });
  }
  return proba.map((value) => value / forest.trees.length);
}

// The M5 decision rule: if the model is unsure, pick the next lower class.
// Predict c-1 instead of c when p(c) - p(c-1) < tau (the same rule as conservative_rule in tune.py).
export function decide(forest: Forest, proba: number[]): { raw: number; chosen: number } {
  let best = 0;
  for (let i = 1; i < proba.length; i += 1) if (proba[i] > proba[best]) best = i;
  const lower = Math.max(best - 1, 0);
  const unsure = best > 0 && proba[best] - proba[lower] < forest.tau;
  const chosen = unsure ? lower : best;
  return { raw: forest.classes[best], chosen: forest.classes[chosen] };
}
