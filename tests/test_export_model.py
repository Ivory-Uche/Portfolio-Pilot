"""Verify that the exported M5 JSON forest reproduces m5_val_predictions.csv without touching the test set."""
import json

import numpy as np
import pandas as pd
import pytest

from portfolio_pilot import clean, dataset, split
from portfolio_pilot.config import load_config
from portfolio_pilot.export_model import DEFAULT_OUT, export_m5_model, featurize_intake, predict_from_json
from portfolio_pilot.features import CLASSIFIER_FEATURES, build_features


def test_exported_m5_json_matches_saved_validation_predictions(tmp_path):
    cfg = load_config()
    if not cfg["paths"]["scf_file"].exists():
        pytest.skip("SCF file not downloaded")

    out_file = tmp_path / "model_m5.json"
    export_m5_model(cfg, out_path=out_file)
    assert out_file.exists() and out_file.stat().st_size > 0

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["features"] == CLASSIFIER_FEATURES
    assert set(loaded["caps"].keys()) == {"dti", "liq_to_income"}
    assert loaded["classes"] == [0, 1, 2, 3, 4]
    assert np.isclose(loaded["tau"], 0.25)
    assert len(loaded["trees"]) == 200

    # Rebuild validation features and compare JSON-only inference with saved results/m5_val_predictions.csv
    built = dataset.build(cfg)
    va = built["data"]["val"]
    saved = pd.read_csv(cfg["paths"]["results_dir"] / "m5_val_predictions.csv")
    saved_proba = saved[[f"random_forest_p{c}" for c in range(5)]].to_numpy(dtype=float)

    proba, raw_pred, rule_pred = predict_from_json(loaded, va[CLASSIFIER_FEATURES])
    assert np.allclose(proba, saved_proba, atol=1e-12)
    assert np.array_equal(raw_pred, saved["random_forest"].to_numpy())
    assert np.array_equal(rule_pred, saved["random_forest_with_rule"].to_numpy())


def test_featurize_intake_matches_build_features():
    caps = {"dti": 7.32, "liq_to_income": 4.42}
    rows = pd.DataFrame([
        {"age": 39, "risk_willingness": 0, "income": 49_000, "networth": -14_000, "liq": 1_000, "debt": 34_000, "equity": 0, "fin": 1_000},
        {"age": 55, "risk_willingness": 1, "income": 0, "networth": 200_000, "liq": 25_000, "debt": 0, "equity": 0, "fin": 25_000},
        {"age": 28, "risk_willingness": 2, "income": 0, "networth": 0, "liq": 0, "debt": 5_000, "equity": 0, "fin": 0},
        {"age": 70, "risk_willingness": 1, "income": 10_000, "networth": 900_000, "liq": 200_000, "debt": 0, "equity": 50_000, "fin": 250_000},
    ])
    expected = build_features(rows, caps)[CLASSIFIER_FEATURES].to_numpy(dtype=float)
    actual = np.array([
        featurize_intake(r.age, r.risk_willingness, r.income, r.networth, r.liq, caps)
        for r in rows.itertuples()
    ])
    assert np.allclose(actual, expected, atol=1e-12)


def test_committed_app_model_m5_json_is_present_and_valid():
    if not DEFAULT_OUT.exists():
        pytest.skip("app/data/model_m5.json not generated yet")
    bundle = json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))
    assert bundle["features"] == CLASSIFIER_FEATURES
    assert bundle["classes"] == [0, 1, 2, 3, 4]
    assert np.isclose(bundle["tau"], 0.25)
    assert len(bundle["trees"]) == 200
