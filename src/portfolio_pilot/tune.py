"""M5: tune every candidate by cross-validation on the training data, then compare the finalists once on validation.

    python -m portfolio_pilot.tune

Writes to results/:
    m5_tuning_log.csv        every setting tried: candidate, settings, seed, mean and SD of the CV scores
    m5_comparison.csv        reference, M4 baselines as they were, and tuned finalists (CV and validation)
    m5_results_table.csv     the report's comparison table, built from m5_comparison.csv
    m5_val_predictions.csv   validation predictions of every model (+ probabilities of the carried model)
    m5_decision_rule.csv     the conservative decision rule's thresholds, scored on validation
    m5_run_info.json         settings, timing and library versions
    figures/m5_fig1_validation_curves.png, figures/m5_fig2_confusion_matrix.png

The search space lives in config.yaml (tuning.candidates). The test set is never loaded.
"""
import itertools
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn

from . import dataset
from .config import load_config
from .evaluate import cross_validate, fit, metrics, summarise_cv
from .features import CLASSIFIER_FEATURES
from .models import candidates
from .models.baselines import make_centroid, make_logreg
from .models.knn import make_knn
from .models.reference import MajorityClass, QuestionnaireRule
from .plots import confusion_matrices
from .tune_plots import validation_curves

NUM = CLASSIFIER_FEATURES                 # the learned models see only the intake features
COLS = CLASSIFIER_FEATURES + ["age_band"]  # age_band is read only by the questionnaire rule


def grid(space):
    keys = list(space)
    for values in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, values))


def tune_candidate(name, spec, X, y, w, cfg, n_classes):
    """Grid search for one candidate, scored only by cross-validation on the training rows."""
    seed, folds = cfg["seed"], cfg["evaluation"]["cv_folds"]
    rows = []
    for i, params in enumerate(grid(spec["grid"])):
        full = {**spec.get("fixed", {}), **params}
        t0 = time.perf_counter()
        cv = summarise_cv(cross_validate(candidates.build(name, full, seed), X, y, w, folds, seed, n_classes))
        rows.append({"candidate": name, "label": spec["label"], "setting": i, "params": json.dumps(full),
                     **{k: full[k] for k in params}, "seed": seed, "n_folds": folds,
                     "cv_macro_f1_mean": cv["cv_macro_f1_mean"], "cv_macro_f1_sd": cv["cv_macro_f1_sd"],
                     "cv_severe_over_risk_mean": cv["cv_severe_over_risk_mean"],
                     "cv_within_one_mean": cv["cv_within_one_mean"],
                     "fold_train_macro_f1_mean": cv["train_macro_f1_mean"],
                     "seconds": round(time.perf_counter() - t0, 2)})
    log = pd.DataFrame(rows)
    best = log.loc[log["cv_macro_f1_mean"].idxmax()]          # first setting in grid order wins ties
    return log, json.loads(best["params"])


def prediction_seconds(model, X, n=10_000):
    big = X.iloc[np.resize(np.arange(len(X)), n)]
    t0 = time.perf_counter()
    model.predict(big)
    return time.perf_counter() - t0


def conservative_rule(proba, tau):
    """Predict the safer neighbour when the model is unsure: if p(c) - p(c-1) < tau, predict c-1."""
    pred = proba.argmax(axis=1)
    idx = np.arange(len(pred))
    lower = np.clip(pred - 1, 0, None)
    unsure = (pred > 0) & (proba[idx, pred] - proba[idx, lower] < tau)
    return np.where(unsure, lower, pred)


def error_cost(y, p, w, over, under):
    d = np.asarray(p) - np.asarray(y)
    return float(np.average(over * np.clip(d, 0, None) + under * np.clip(-d, 0, None), weights=w))


def results_table(c, succ):
    f = lambda x: f"{x:.3f}"
    pct = lambda x: f"{x * 100:.1f}%"
    return pd.DataFrame({
        "Model": c["model"],
        "Macro F1, 5-fold CV on training (mean ± SD)": [f"{a:.3f} ± {b:.3f}" for a, b in zip(c["cv_macro_f1_mean"], c["cv_macro_f1_sd"])],
        "Severe over-risk, CV (mean)": c["cv_severe_over_risk_mean"].map(pct),
        "Macro F1, training": c["train_macro_f1"].map(f),
        "Macro F1, validation": c["val_macro_f1"].map(f),
        "Severe over-risk, validation": c["val_severe_over_risk"].map(pct),
        "Within one, validation": c["val_within_one"].map(pct),
        "Prediction time per 10,000 households": c["predict_seconds_10k"].map(lambda s: f"{s:.2f} s"),
        "Meets criterion": c["meets_success_criterion"].map({True: "Yes", False: "No"}),
    })


def main():
    t_start = time.perf_counter()
    cfg = load_config()
    out = cfg["paths"]["results_dir"]
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    seed, ev, succ = cfg["seed"], cfg["evaluation"], cfg["evaluation"]["success"]

    print("Building data (clean -> split -> features -> archetypes) ...")
    built = dataset.build(cfg)
    k_cls = built["k"]
    tr, va = built["data"]["train"], built["data"]["val"]
    Xtr, ytr, wtr = tr[COLS], tr["archetype"].to_numpy(), tr["weight"].to_numpy(float)
    Xva, yva, wva = va[COLS], va["archetype"].to_numpy(), va["weight"].to_numpy(float)
    print(f"Training households: {len(tr)} | validation: {len(va)} | test set loaded: {'test' in built['data']}")

    # 1. Tune each candidate by CV on the training households only
    logs, best = [], {}
    for name, spec in cfg["tuning"]["candidates"].items():
        if not spec.get("enabled", True):
            continue
        t0 = time.perf_counter()
        log, params = tune_candidate(name, spec, Xtr[NUM], ytr, wtr, cfg, k_cls)
        logs.append(log)
        best[name] = params
        print(f"  tuned {name:14s} {len(log):3d} settings in {time.perf_counter() - t0:6.1f} s -> {params} "
              f"(CV F1 {log['cv_macro_f1_mean'].max():.3f})")
    tuning_log = pd.concat(logs, ignore_index=True)
    tuning_log.to_csv(out / "m5_tuning_log.csv", index=False)

    # 2. The comparison: reference, M4 baselines as they were, tuned finalists
    m, lr = cfg["models"], cfg["models"]["logreg"]
    k4 = m["knn"]["m4_chosen_k"]
    models = {
        "Reference: majority class": ("reference", None, MajorityClass(), True),
        "Rule: questionnaire score (M4)": ("m4_rule", None, QuestionnaireRule(m["questionnaire"]["age_points"], k_cls), True),
        "Nearest centroid (M4 baseline)": ("m4_centroid", None, make_centroid(), False),
        "Logistic regression (M4 baseline)": ("m4_logreg", {"C": lr["C"], "class_weight": lr["class_weight"]},
                                              make_logreg(lr["C"], lr["max_iter"], lr["class_weight"], seed), False),
        f"k-NN, M4 baseline (k = {k4})": ("m4_knn", {"k": k4}, make_knn(k4, m["knn"]["weights"]), False),
    }
    for name, params in best.items():
        label = cfg["tuning"]["candidates"][name]["label"]
        models[f"{label} ({', '.join(f'{k} = {v}' for k, v in params.items() if k != 'n_estimators')})"] = \
            (name, params, candidates.build(name, params, seed), False)

    rows, fitted = [], {}
    preds = va[["household_id", "weight", "archetype", "age_band", "risk_willingness", "income_nonpositive"]].copy()
    cut = np.quantile(tr["asinh_networth"], [0.2, 0.4, 0.6, 0.8])          # net worth quintiles from TRAINING
    preds["networth_quintile"] = np.searchsorted(cut, va["asinh_networth"].to_numpy(), side="right") + 1
    for label, (key, params, model, uses_rule_cols) in models.items():
        X_tr, X_va = (Xtr, Xva) if uses_rule_cols else (Xtr[NUM], Xva[NUM])
        cv = summarise_cv(cross_validate(model, X_tr, ytr, wtr, ev["cv_folds"], seed, k_cls))
        mdl = fit(model, X_tr, ytr, wtr)
        fitted[key] = (mdl, uses_rule_cols, label)
        mt, mv = metrics(ytr, mdl.predict(X_tr), wtr, k_cls), metrics(yva, mdl.predict(X_va), wva, k_cls)
        preds[key] = mdl.predict(X_va)
        rows.append({"model": label, "key": key, "params": json.dumps(params) if params else "",
                     **{f"cv_{a}_mean": cv[f"cv_{a}_mean"] for a in mv}, **{f"cv_{a}_sd": cv[f"cv_{a}_sd"] for a in mv},
                     **{f"train_{a}": b for a, b in mt.items()}, **{f"val_{a}": b for a, b in mv.items()},
                     "predict_seconds_10k": prediction_seconds(mdl, X_va),
                     "meets_success_criterion": bool(mv["macro_f1"] >= succ["min_macro_f1"]
                                                     and mv["severe_over_risk"] <= succ["max_severe_over_risk"])})
    comp = pd.DataFrame(rows)

    # 3. The model carried forward, and its conservative decision rule (chosen on validation from the error costs)
    choice = cfg["selection"]["carry_forward"]
    tuned = comp[comp["key"].isin(best)]
    carry = tuned.loc[tuned["val_macro_f1"].idxmax(), "key"] if choice == "auto" else choice
    mdl, _, carry_label = fitted[carry]
    proba = mdl.predict_proba(Xva[NUM])
    for c in range(proba.shape[1]):
        preds[f"{carry}_p{c}"] = proba[:, c]
    dr = cfg["decision_rule"]
    rule_rows = []
    for tau in dr["tau_grid"]:
        p = conservative_rule(proba, tau)
        rule_rows.append({"tau": tau, **{f"val_{a}": b for a, b in metrics(yva, p, wva, k_cls).items()},
                          "val_error_cost": error_cost(yva, p, wva, dr["cost_per_level_too_aggressive"],
                                                       dr["cost_per_level_too_conservative"])})
    rule = pd.DataFrame(rule_rows)
    # lowest error cost among thresholds that still meet the M4 success criterion; smallest tau wins ties
    ok = rule[(rule["val_macro_f1"] >= succ["min_macro_f1"]) & (rule["val_severe_over_risk"] <= succ["max_severe_over_risk"])]
    pool = ok if len(ok) else rule
    tau = float(pool.loc[pool["val_error_cost"].idxmin(), "tau"])
    rule["meets_success_criterion"] = rule.index.isin(ok.index)
    rule["chosen"] = rule["tau"] == tau
    rule.to_csv(out / "m5_decision_rule.csv", index=False)
    preds[f"{carry}_with_rule"] = conservative_rule(proba, tau)
    comp["carried_forward"] = comp["key"] == carry

    comp.to_csv(out / "m5_comparison.csv", index=False)
    results_table(comp, succ).to_csv(out / "m5_results_table.csv", index=False)
    preds.to_csv(out / "m5_val_predictions.csv", index=False)

    # 4. Figures
    validation_curves(tuning_log, best, cfg["tuning"]["candidates"], figs / "m5_fig1_validation_curves.png")
    cm = preds.rename(columns={carry: carry_label, f"{carry}_with_rule": f"{carry_label.split(' (')[0]} + decision rule"})
    confusion_matrices(cm, [carry_label, f"{carry_label.split(' (')[0]} + decision rule"], k_cls, figs,
                   filename="m5_fig2_confusion_matrix.png")

    info = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "seed": seed,
            "n_settings": {k: int((tuning_log["candidate"] == k).sum()) for k in best}, "best_settings": best,
            "carried_forward": carry, "decision_rule_tau": tau, "success_criterion": succ,
            "runtime_minutes": round((time.perf_counter() - t_start) / 60, 1), "test_loaded": "test" in built["data"]}
    (out / "m5_run_info.json").write_text(json.dumps(info, indent=2))
    print(f"Carried forward: {carry_label} | decision rule tau = {tau}")
    print(f"Saved results to {out} ({info['runtime_minutes']} min)")


if __name__ == "__main__":
    main()
