import bundle from "@/data/model_final.json";
import { decide, featurize, forestProbabilities, type Forest } from "@/lib/forest";
import type { GroupId, Risk } from "@/lib/groups";

// The trained model that picks the household group: the final random forest with the conservative decision rule,
// the same fitted forest as the evaluated pipeline (artifacts/final_pipeline.joblib), exported into
// data/model_final.json by `python -m portfolio_pilot.final_eval`.
const forest = bundle as unknown as Forest;

export type ProfileInput = {
  age: number;
  income: number;
  liquid: number;
  networth: number;
  risk: Risk;
};

// The survey's risk willingness scale: 0 = no risk, 1 = average, 2 = above average.
const RISK_VALUE: Record<Risk, number> = { low: 0, average: 1, high: 2 };

// Below this chance for the chosen group, the result is shown as a rough guess.
export const ROUGH_BELOW = 0.5;

export type Prediction = {
  group: GroupId;
  raw: GroupId; // the group with the highest chance, before the decision rule
  adjusted: boolean; // the decision rule moved it to the safer neighbour
  proba: number[]; // chance of each group, indexed by group id
  confidence: number; // chance of the chosen group
  rough: boolean;
};

export function predictGroup(input: ProfileInput): Prediction {
  const proba = forestProbabilities(forest, featurize(forest, { ...input, risk: RISK_VALUE[input.risk] }));
  const { raw, chosen } = decide(forest, proba);
  const confidence = proba[forest.classes.indexOf(chosen)];
  return {
    group: chosen as GroupId,
    raw: raw as GroupId,
    adjusted: chosen !== raw,
    proba,
    confidence,
    rough: confidence < ROUGH_BELOW,
  };
}
