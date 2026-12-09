"""M6: the single final evaluation on the locked test set. Run it ONCE, after tagging m6-freeze:

    python -m portfolio_pilot.final_eval

This is the only code in the repository that reads the test set. It:
  1. rebuilds the households with the M3 functions, now keeping the test partition;
  2. refits the frozen final model (config.yaml -> final) and the frozen comparisons on training + validation;
  3. evaluates them once on the test households with the same evaluate.py as M4 and M5,
     with bootstrap confidence intervals;
  4. runs the frozen Stage 2 backtest once on the locked 2024-2025 ETF returns;
  5. saves the whole fitted pipeline as one file, artifacts/final_pipeline.joblib (not committed),
     and exports the same fitted forest to app/data/model_final.json for the web app.

Writes to results/:
    m6_test_results.csv          the report's comparison table: M5 validation next to test, with 95% CIs
    m6_test_predictions.csv      every test household's predictions (for the confusion matrix and error analysis)
    m6_model_difference.csv      bootstrap distribution summary of final minus alternative macro F1
    m6_portfolio_test_metrics.csv  Stage 2 test metrics next to validation, for every archetype and method
    m6_final_eval_info.json      settings, the Git commit and tags it ran on, library versions, checksums
    figures/m6_fig1_test_confusion_matrices.png

It refuses to run a second time unless --force is given, so the test set is used once.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score

from . import backtest, clean, dataset, features, hrp, sleeves, split
from .config import PROJECT_ROOT, load_config
from .evaluate import metrics
from .export_model import _serialize_tree
from .features import CLASSIFIER_FEATURES
from .models import candidates
from .models.baselines import make_logreg
from .models.reference import MajorityClass
from .plots import confusion_matrices
from .run_portfolio import METHOD_LABELS, evaluate_success
from .serving import RAW_INPUTS, ConservativeArchetypeClassifier, IntakeFeatures, intake_pipeline

APP_MODEL_FILE = PROJECT_ROOT / "app" / "data" / "model_final.json"
APP_CASES_FILE = PROJECT_ROOT / "app" / "scripts" / "final-cases.json"

# Fixed records used to check that predict.py and the app return exactly what the saved pipeline returns:
# the five example households shown in the app (app/lib/groups.ts) and a few edge cases.
FIXED_CASES = [
    {"age": 39, "risk_willingness": 0, "income": 49000, "networth": -14100, "liq": 1000},
    {"age": 60, "risk_willingness": 0, "income": 44000, "networth": 100700, "liq": 1900},
    {"age": 70, "risk_willingness": 1, "income": 110000, "networth": 1272300, "liq": 170000},
    {"age": 50, "risk_willingness": 1, "income": 146000, "networth": 677800, "liq": 17000},
    {"age": 45, "risk_willingness": 1, "income": 93000, "networth": 184700, "liq": 10000},
    {"age": 25, "risk_willingness": 2, "income": 0, "networth": 0, "liq": 0},
    {"age": 82, "risk_willingness": 0, "income": 0, "networth": 450000, "liq": 60000},
    {"age": 33, "risk_willingness": 2, "income": 250000, "networth": 2500000, "liq": 400000},
]


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def git_state():
    """The commit the evaluation runs on, the tags pointing at it, and whether tracked files are unchanged."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": _git("rev-parse", "HEAD"),
            "tags_at_commit": (_git("tag", "--points-at", "HEAD") or "").split(),
            "tracked_files_unchanged": status == "" if status is not None else None}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_models(cfg, caps):
    """The frozen final model and comparisons, each as one pipeline that starts from the raw answers."""
    f, lr = cfg["final"], cfg["models"]["logreg"]
    seed = cfg["seed"]
    rf = candidates.build(f["model"], f["params"], seed)
    return {
        "final": ConservativeArchetypeClassifier(intake_pipeline(rf, caps), tau=f["tau"]),
        "final_no_rule": intake_pipeline(rf, caps),
        "alternative": intake_pipeline(make_logreg(lr["C"], lr["max_iter"], lr["class_weight"], seed), caps),
        "reference": intake_pipeline(MajorityClass(), caps),
    }


def fit_all(models, X, y, w):
    for name, m in models.items():
        if isinstance(m, ConservativeArchetypeClassifier):
            m.fit(X, y, sample_weight=w)
        else:
            m.fit(X, y, model__sample_weight=w)
    return models


def bootstrap(y, preds, w, n_classes, n_resamples, seed, ci):
    """Resample test households with replacement; macro F1 of each model and final minus alternative."""
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = {k: np.empty(n_resamples) for k in preds}
    diff = np.empty(n_resamples)
    for b in range(n_resamples):
        i = rng.integers(0, n, n)
        for k, p in preds.items():
            draws[k][b] = f1_score(y[i], p[i], labels=range(n_classes), average="macro",
                                   sample_weight=w[i], zero_division=0)
        diff[b] = draws["final"][b] - draws["alternative"][b]
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    cis = {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for k, v in draws.items()}
    return cis, diff, (float(np.percentile(diff, lo)), float(np.percentile(diff, hi)))


def m5_validation(cfg):
    """Each model's validation results as reported at M5 (results/m5_comparison.csv, m5_decision_rule.csv)."""
    out = {}
    res = cfg["paths"]["results_dir"]
    try:
        comp = pd.read_csv(res / "m5_comparison.csv").set_index("key")
        for name, key in [("reference", "reference"), ("alternative", "m4_logreg"), ("final_no_rule", "random_forest")]:
            out[name] = {"macro_f1": comp.loc[key, "val_macro_f1"], "severe_over_risk": comp.loc[key, "val_severe_over_risk"]}
        rule = pd.read_csv(res / "m5_decision_rule.csv")
        r = rule[rule["chosen"]].iloc[0]
        out["final"] = {"macro_f1": r["val_macro_f1"], "severe_over_risk": r["val_severe_over_risk"]}
    except (FileNotFoundError, KeyError, IndexError) as e:
        print("note: M5 validation results not found, validation columns left empty:", e)
    return out


def export_app_model(final, caps, cfg, path=APP_MODEL_FILE):
    """Write the fitted forest of the SAVED final pipeline to JSON for the web app (no refitting)."""
    rf = final.pipeline_.named_steps["model"]
    bundle = {"model": "random_forest", "fitted_on": "train+val", "params": cfg["final"]["params"],
              "features": list(CLASSIFIER_FEATURES), "caps": {k: float(v) for k, v in caps.items()},
              "classes": [int(c) for c in rf.classes_], "tau": float(final.tau),
              "trees": [_serialize_tree(t) for t in rf.estimators_]}
    path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return bundle


def export_app_cases(final, caps, path=APP_CASES_FILE):
    """The fixed records with the saved pipeline's answers, so the app's own check (npm run check-model)
    can confirm that it returns exactly the same probabilities and archetypes."""
    X = pd.DataFrame(FIXED_CASES)
    proba = final.predict_proba(X)
    feats = IntakeFeatures(caps).transform(X)
    cases = [{"age": c["age"], "risk": c["risk_willingness"], "income": c["income"], "networth": c["networth"],
              "liquid": c["liq"], "x": [float(v) for v in feats.iloc[i]], "proba": [float(v) for v in proba[i]],
              "raw": int(final.predict_raw(X.iloc[[i]])[0]), "chosen": int(final.predict(X.iloc[[i]])[0])}
             for i, c in enumerate(FIXED_CASES)]
    path.write_text(json.dumps({"caps": {k: float(v) for k, v in caps.items()}, "cases": cases}, indent=1),
                    encoding="utf-8")


def portfolio_test(cfg, out):
    """The frozen Stage 2 backtest, run once on the 2024-2025 test returns (history before each rebalance only)."""
    p, bt = cfg["portfolio"], cfg["portfolio"]["backtest"]
    tickers = cfg["etf"]["tickers"]
    wide = clean.load_etf_prices(cfg["paths"]["etf_prices_file"], tickers)
    prices = clean.clean_etf_prices(clean.etf_wide_to_long(wide), tickers)
    parts = split.split_returns_by_time(features.daily_log_returns(prices), cfg["etf"]["train_end"], cfg["etf"]["val_end"])
    simple = {k: hrp.log_to_simple_returns(v) for k, v in parts.items()}
    history = pd.concat([simple["train"], simple["val"], simple["test"]])
    test = simple["test"]
    run = dict(eval_start=test.index.min(), eval_end=test.index.max(), schedule=bt["rebalance"], window=bt["window"],
               min_history_days=bt["min_history_days"], cost_bps=bt["cost_bps"])

    rows, reb = [], []
    jobs = [(f"A{a}", mix, m) for a, mix in p["archetypes"].items() for m in cfg["final"]["portfolio_test"]["methods"]]
    jobs.append(("ref", None, "sixty_forty"))
    for a_key, mix, method in jobs:
        if method == "sixty_forty":
            rule = sleeves.make_weight_rule("sixty_forty", fixed=p["baselines"]["sixty_forty"]["weights"])
            name = p["baselines"]["sixty_forty"]["label"]
        else:
            rule = sleeves.make_weight_rule(method, sleeves=p["sleeves"], sleeve_shares=mix, linkage_method=p["linkage"],
                                            tol=p["success"]["sleeve_tolerance"])
            name = mix["name"]
        res = backtest.run_backtest(rule, history, **run)
        m = backtest.portfolio_metrics(res["returns"], res["turnover"], bt["risk_free_rate"], bt["trading_days_per_year"])
        rows.append({"archetype": a_key, "name": name, "method": method, "label": METHOD_LABELS[method], **m})
        rw = res["rebalance_weights"].reset_index()
        rw.insert(0, "method", method)
        rw.insert(0, "archetype", a_key)
        reb.append(rw)
    test_m = pd.DataFrame(rows)
    succ = evaluate_success(test_m, pd.concat(reb, ignore_index=True), p)

    val_file = cfg["paths"]["results_dir"] / "portfolio_val_metrics.csv"
    if val_file.exists():
        val = pd.read_csv(val_file)[["archetype", "method", "ann_return", "ann_vol", "max_drawdown", "sharpe"]]
        test_m = test_m.merge(val.add_prefix("val_").rename(columns={"val_archetype": "archetype", "val_method": "method"}),
                              on=["archetype", "method"], how="left")
    test_m.to_csv(out / "m6_portfolio_test_metrics.csv", index=False)
    return succ, [str(test.index.min().date()), str(test.index.max().date())]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the single final evaluation on the locked test set.")
    ap.add_argument("--force", action="store_true", help="run again although results already exist (reported)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config()
    out = cfg["paths"]["results_dir"]
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    done = out / "m6_test_results.csv"
    if done.exists() and not args.force:
        raise SystemExit(f"{done} already exists: the test set has been used. Use --force only to fix a genuine bug, "
                         "and report both results.")

    git = git_state()
    if "m6-freeze" not in git["tags_at_commit"]:
        print("WARNING: this commit is not tagged m6-freeze. Tag the frozen version before the test run.")
    if git["tracked_files_unchanged"] is False:
        print("WARNING: tracked files have uncommitted changes; the run will not match the tagged version.")

    print("Building households with the test partition (the only place the test set is read) ...")
    built = dataset.build(cfg, use_test=True)
    d, k, caps, seed = built["data"], built["k"], built["caps"], cfg["seed"]
    tv = pd.concat([d["train"], d["val"]], ignore_index=True)
    te = d["test"]
    X_tv, y_tv, w_tv = tv[RAW_INPUTS], tv["archetype"].to_numpy(), tv["weight"].to_numpy(float)
    X_te, y_te, w_te = te[RAW_INPUTS], te["archetype"].to_numpy(), te["weight"].to_numpy(float)
    print(f"Refit on {len(tv)} training + validation households | test: {len(te)} households")

    # Training-serving check: the served pipeline's inputs equal the features the models were developed on
    served = IntakeFeatures(caps).transform(X_te).to_numpy(float)
    if not np.allclose(served, te[CLASSIFIER_FEATURES].to_numpy(float), atol=1e-12):
        raise RuntimeError("IntakeFeatures differs from features.build_features: fix before evaluating.")

    models = fit_all(build_models(cfg, caps), X_tv, y_tv, w_tv)
    preds = {name: m.predict(X_te) for name, m in models.items()}
    final = models["final"]
    proba = final.predict_proba(X_te)

    labels = {"reference": "Reference: majority class",
              "alternative": "Strongest alternative: logistic regression (M4/M5)",
              "final_no_rule": "Random forest without the decision rule",
              "final": "Final model: random forest + decision rule (served)"}
    f, succ = cfg["final"], cfg["evaluation"]["success"]
    cis, diff, diff_ci = bootstrap(y_te, preds, w_te, k, f["bootstrap"]["n_resamples"], seed, f["bootstrap"]["ci"])
    val = m5_validation(cfg)
    rows = []
    for name in ["reference", "alternative", "final_no_rule", "final"]:
        m = metrics(y_te, preds[name], w_te, k)
        rows.append({"model": labels[name], "key": name,
                     "val_macro_f1_m5": val.get(name, {}).get("macro_f1", np.nan),
                     "test_macro_f1": m["macro_f1"], "test_macro_f1_ci_low": cis[name][0],
                     "test_macro_f1_ci_high": cis[name][1],
                     "val_severe_over_risk_m5": val.get(name, {}).get("severe_over_risk", np.nan),
                     "test_severe_over_risk": m["severe_over_risk"], "test_over_risk": m["over_risk"],
                     "test_within_one": m["within_one"], "test_accuracy": m["accuracy"],
                     "meets_success_criterion": bool(m["macro_f1"] >= succ["min_macro_f1"]
                                                     and m["severe_over_risk"] <= succ["max_severe_over_risk"])})
    pd.DataFrame(rows).to_csv(done, index=False)
    pd.DataFrame({"statistic": ["mean", "ci_low", "ci_high", "share_final_better"],
                  "final_minus_alternative_macro_f1": [diff.mean(), diff_ci[0], diff_ci[1], float((diff > 0).mean())]}) \
        .to_csv(out / "m6_model_difference.csv", index=False)

    tp = te[["household_id", "weight", "archetype"]].copy()
    tp["final"] = preds["final"]
    tp["final_raw"] = final.predict_raw(X_te)
    for c in range(proba.shape[1]):
        tp[f"final_p{c}"] = proba[:, c]
    tp["alternative"], tp["reference"] = preds["alternative"], preds["reference"]
    tp.to_csv(out / "m6_test_predictions.csv", index=False)
    confusion_matrices(tp.rename(columns={"final": labels["final"], "alternative": labels["alternative"]}),
                       [labels["final"], labels["alternative"]], k, figs, filename="m6_fig1_test_confusion_matrices.png")

    # Save exactly the evaluated pipeline, and export the same fitted forest for the app
    art = cfg["paths"]["artifacts_dir"]
    art.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, art / "final_pipeline.joblib")
    export_app_model(final, caps, cfg)
    export_app_cases(final, caps)

    print("Running the frozen Stage 2 backtest on the 2024-2025 test returns ...")
    try:
        port, port_range = portfolio_test(cfg, out)
    except FileNotFoundError as e:
        port, port_range = {"skipped": str(e)}, None
        print("note: ETF prices not found, Stage 2 test backtest skipped:", e)

    info = {"git": git, "python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "final": f, "archetypes_k": k,
            "caps": caps, "n_train_val": len(tv), "n_test": len(te), "success_criterion": succ,
            "final_minus_alternative_macro_f1_ci": diff_ci, "portfolio_test_range": port_range,
            "portfolio_test_success": port, "pipeline_file": "artifacts/final_pipeline.joblib",
            "pipeline_sha256": sha256(art / "final_pipeline.joblib"), "app_model_sha256": sha256(APP_MODEL_FILE),
            "runtime_minutes": round((time.perf_counter() - t0) / 60, 1)}
    (out / "m6_final_eval_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")

    for r in rows:
        print(f"  {r['model']:52s} test macro F1 {r['test_macro_f1']:.3f} "
              f"[{r['test_macro_f1_ci_low']:.3f}, {r['test_macro_f1_ci_high']:.3f}] | "
              f"severe over-risk {r['test_severe_over_risk'] * 100:.1f}%")
    print(f"  final minus alternative: {diff.mean():+.3f} [{diff_ci[0]:+.3f}, {diff_ci[1]:+.3f}]")
    print("Saved results to", out, "| pipeline:", art / "final_pipeline.joblib")


if __name__ == "__main__":
    main()
