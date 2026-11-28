import raw from "@/data/hrp_results.json";
import type { GroupId } from "@/lib/groups";

// HRP weights and the 2022-2023 validation results, copied from results/ by `npm run update-results`.
export type Outcome = { ann_return: number; ann_vol: number; max_drawdown: number; end_value_100: number };

const data = raw as unknown as {
  train_range: [string, string];
  val_range: [string, string];
  weights: Record<string, Record<string, number>>;
  validation: Record<string, { hrp: Outcome; equal_weight: Outcome }>;
  reference: ({ label: string } & Outcome) | null;
};

export const TRAIN_YEARS = `${data.train_range[0].slice(0, 4)} to ${data.train_range[1].slice(0, 4)}`;
export const VAL_YEARS = `${data.val_range[0].slice(0, 4)} to ${data.val_range[1].slice(0, 4)}`;

// Fund weights (share of the invested money, in percent), biggest first.
export function fundWeights(groupId: GroupId): { ticker: string; percent: number }[] {
  const mine = data.weights[String(groupId)];
  if (!mine) return [];
  return Object.entries(mine)
    .map(([ticker, weight]) => ({ ticker, percent: weight * 100 }))
    .filter((item) => item.percent > 0)
    .sort((a, b) => b.percent - a.percent);
}

export function validationFor(groupId: GroupId) {
  const mine = data.validation[String(groupId)];
  return mine ? { hrp: mine.hrp, equalWeight: mine.equal_weight, reference: data.reference } : null;
}
