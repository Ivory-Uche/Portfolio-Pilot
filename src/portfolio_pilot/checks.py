"""M5 checks that the results are real, for the model carried forward (read from results/m5_comparison.csv).

    python -m portfolio_pilot.checks

Writes to results/:
    m5_ablation.csv          CV macro F1 with each intake feature removed (does one feature do all the work?)
    m5_label_refit_cv.csv    CV with the archetype clustering refitted inside every fold (answers the M4 open question)

Both use cross-validation on the training households only; the validation and test sets are not used.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold

from . import dataset, prepare
from .config import load_config
from .evaluate import cross_validate, fit, metrics
from .features import CLASSIFIER_FEATURES, CLUSTER_FEATURES
from .models import archetypes, candidates


def carried_model(cfg):
    comp = pd.read_csv(cfg["paths"]["results_dir"] / "m5_comparison.csv")
    row = comp[comp["carried_forward"]].iloc[0]
    return row["key"], json.loads(row["params"]), row["model"]


def build_for(key, params, cols, seed):
    p = dict(params)
    if key == "pca_knn":
        p["n_components"] = min(p["n_components"], len(cols))   # fewer features -> at most that many components
    return candidates.build(key, p, seed)


def ablation(cfg, tr, key, params, k_cls):
    seed, folds = cfg["seed"], cfg["evaluation"]["cv_folds"]
    y, w = tr["archetype"].to_numpy(), tr["weight"].to_numpy(float)
    rows = []
    for drop in [None, *CLASSIFIER_FEATURES]:
        cols = [c for c in CLASSIFIER_FEATURES if c != drop]
        cv = cross_validate(build_for(key, params, cols, seed), tr[cols], y, w, folds, seed, k_cls)
        rows.append({"feature_removed": drop or "(none: all 7 features)",
                     "cv_macro_f1_mean": cv["cv_macro_f1"].mean(), "cv_macro_f1_sd": cv["cv_macro_f1"].std(),
                     "cv_severe_over_risk_mean": cv["cv_severe_over_risk"].mean()})
    out = pd.DataFrame(rows)
    out["drop_vs_all_features"] = out["cv_macro_f1_mean"] - out.loc[0, "cv_macro_f1_mean"]
    return out


def label_refit_cv(cfg, tr, key, params, k_cls):
    """Refit the archetype clustering on each fold's training rows, relabel both parts, then fit and score."""
    seed, folds, cl = cfg["seed"], cfg["evaluation"]["cv_folds"], cfg["clustering"]
    y_global = tr["archetype"].to_numpy()
    rows = []
    for i, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(tr, y_global)):
        fa, fb = tr.iloc[a].copy(), tr.iloc[b].copy()
        scaler, base = prepare.fit_scaler(fa, CLUSTER_FEATURES, seed)
        model, order = archetypes.fit_archetypes(scaler, base, CLUSTER_FEATURES, cl["method"], k_cls, seed)
        parts = archetypes.assign_archetypes({"a": fa, "b": fb}, model, scaler, order, CLUSTER_FEATURES)
        fa, fb = parts["a"], parts["b"]
        clf = fit(build_for(key, params, CLASSIFIER_FEATURES, seed), fa[CLASSIFIER_FEATURES],
                  fa["archetype"].to_numpy(), fa["weight"].to_numpy(float))
        m_refit = metrics(fb["archetype"], clf.predict(fb[CLASSIFIER_FEATURES]), fb["weight"], k_cls)
        clf_g = fit(build_for(key, params, CLASSIFIER_FEATURES, seed), tr.iloc[a][CLASSIFIER_FEATURES],
                    y_global[a], tr.iloc[a]["weight"].to_numpy(float))
        m_fixed = metrics(y_global[b], clf_g.predict(tr.iloc[b][CLASSIFIER_FEATURES]), tr.iloc[b]["weight"], k_cls)
        rows.append({"fold": i, "macro_f1_labels_fixed": m_fixed["macro_f1"],
                     "macro_f1_labels_refit_in_fold": m_refit["macro_f1"],
                     "heldout_labels_agree_with_global": float(np.mean(fb["archetype"].to_numpy() == y_global[b])),
                     "heldout_labels_ari_vs_global": adjusted_rand_score(y_global[b], fb["archetype"].to_numpy())})
    out = pd.DataFrame(rows)
    out.loc[len(out)] = {"fold": "mean", **out.drop(columns="fold").mean().to_dict()}
    return out


def main():
    cfg = load_config()
    out = cfg["paths"]["results_dir"]
    key, params, label = carried_model(cfg)
    built = dataset.build(cfg)
    tr, k_cls = built["data"]["train"], built["k"]
    print("Checks for:", label)
    ab = ablation(cfg, tr, key, params, k_cls)
    ab.to_csv(out / "m5_ablation.csv", index=False)
    print(ab[["feature_removed", "cv_macro_f1_mean", "drop_vs_all_features"]].round(3).to_string(index=False))
    lr = label_refit_cv(cfg, tr, key, params, k_cls)
    lr.to_csv(out / "m5_label_refit_cv.csv", index=False)
    print(lr.round(3).to_string(index=False))
    print("Saved m5_ablation.csv and m5_label_refit_cv.csv to", out)


if __name__ == "__main__":
    main()
