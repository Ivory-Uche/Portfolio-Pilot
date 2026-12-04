"""Fit the carried-forward M5 random forest on training data and export it to app/data/model_m5.json.

    python -m portfolio_pilot.export_model

Reads the M5 settings and conservative threshold tau from results/m5_run_info.json, rebuilds the
training households and training-fitted ratio caps via dataset.build(cfg) (the test set is never loaded),
fits the random forest with survey weights, and writes a compact JSON bundle for the web app.
"""
import json
import math

import numpy as np
import pandas as pd

from . import dataset
from .config import PROJECT_ROOT, load_config
from .evaluate import fit
from .features import CLASSIFIER_FEATURES
from .models import candidates

DEFAULT_OUT = PROJECT_ROOT / "app" / "data" / "model_m5.json"


def _serialize_tree(estimator):
    """Extract split arrays and leaf class distributions from a fitted sklearn DecisionTreeClassifier."""
    tree = estimator.tree_
    left = tree.children_left.tolist()
    right = tree.children_right.tolist()
    is_leaf = tree.children_left == -1

    features = [-1 if is_leaf[i] else int(tree.feature[i]) for i in range(tree.node_count)]
    thresholds = [0.0 if is_leaf[i] else float(tree.threshold[i]) for i in range(tree.node_count)]
    # In scikit-learn >= 1.4, tree.value[i, 0] stores the class- and sample-weighted leaf proportions (summing to 1)
    values = [
        [float(x) for x in tree.value[i, 0]] if is_leaf[i] else None
        for i in range(tree.node_count)
    ]
    return {
        "feature": features,
        "threshold": thresholds,
        "children_left": left,
        "children_right": right,
        "values": values,
    }


def featurize_intake(age, risk_willingness, income, networth, liq, caps):
    """Build the 7 classifier features in `CLASSIFIER_FEATURES` order for a single user intake."""
    nonpos = 1 if income <= 0 else 0
    if income > 0:
        lti = min(float(liq) / float(income), float(caps["liq_to_income"]))
    else:
        lti = float(caps["liq_to_income"]) if liq > 0 else 0.0
    return [
        float(age),
        float(risk_willingness),
        math.asinh(float(income)),
        math.asinh(float(networth)),
        math.asinh(float(liq)),
        math.asinh(lti),
        float(nonpos),
    ]


def predict_from_json(bundle, X):
    """Pure-JSON inference helper (no sklearn): returns (proba, raw_pred, rule_pred)."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]

    n_rows = arr.shape[0]
    classes = np.asarray(bundle["classes"], dtype=int)
    n_classes = len(classes)
    trees = bundle["trees"]
    proba = np.zeros((n_rows, n_classes), dtype=float)

    for tree in trees:
        feat = tree["feature"]
        thresh = tree["threshold"]
        left = tree["children_left"]
        right = tree["children_right"]
        vals = tree["values"]
        for r in range(n_rows):
            node = 0
            while left[node] != -1:
                if arr[r, feat[node]] <= thresh[node]:
                    node = left[node]
                else:
                    node = right[node]
            leaf_counts = np.asarray(vals[node], dtype=float)
            proba[r] += leaf_counts / leaf_counts.sum()

    proba /= len(trees)
    raw_idx = proba.argmax(axis=1)
    tau = float(bundle["tau"])
    lower_idx = np.clip(raw_idx - 1, 0, None)
    rows_idx = np.arange(n_rows)
    unsure = (raw_idx > 0) & (proba[rows_idx, raw_idx] - proba[rows_idx, lower_idx] < tau)
    rule_idx = np.where(unsure, lower_idx, raw_idx)
    return proba, classes[raw_idx], classes[rule_idx]


def export_m5_model(cfg=None, out_path=DEFAULT_OUT):
    """Fit the carried-forward M5 random forest on training data and write `model_m5.json`."""
    cfg = load_config() if cfg is None else cfg
    if cfg["evaluation"]["use_test"]:
        raise ValueError("evaluation.use_test must be False when exporting the M5 model.")

    m5_info_path = cfg["paths"]["results_dir"] / "m5_run_info.json"
    m5_info = json.loads(m5_info_path.read_text(encoding="utf-8"))
    carried = m5_info["carried_forward"]
    if carried != "random_forest":
        raise ValueError(f"Expected carried_forward='random_forest', got {carried!r}.")

    params = m5_info["best_settings"]["random_forest"]
    tau = float(m5_info["decision_rule_tau"])
    seed = int(cfg["seed"])

    built = dataset.build(cfg)
    tr = built["data"]["train"]
    Xtr = tr[CLASSIFIER_FEATURES]
    ytr = tr["archetype"].to_numpy()
    wtr = tr["weight"].to_numpy(float)

    pipe = fit(candidates.build("random_forest", params, seed), Xtr, ytr, wtr)
    rf = pipe.named_steps["model"]

    bundle = {
        "model": "random_forest",
        "params": {
            **params,
            "class_weight": rf.class_weight,
            "seed": seed,
        },
        "features": list(CLASSIFIER_FEATURES),
        "caps": {k: float(v) for k, v in built["caps"].items()},
        "classes": [int(c) for c in rf.classes_],
        "tau": tau,
        "trees": [_serialize_tree(est) for est in rf.estimators_],
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return bundle


def main():
    bundle = export_m5_model()
    n_nodes = sum(len(t["feature"]) for t in bundle["trees"])
    size_kb = DEFAULT_OUT.stat().st_size / 1024.0
    print(
        f"Exported {bundle['model']} ({len(bundle['trees'])} trees, {n_nodes} nodes, "
        f"tau={bundle['tau']}) -> {DEFAULT_OUT} ({size_kb:.1f} KB)"
    )


if __name__ == "__main__":
    main()
