"""M6 tests for the microproduct (run with: pytest).

1. The saved pipeline loads.
2. predict.py returns exactly what the saved pipeline returns, for fixed records.
3. The web app's model (app/data/model_final.json, run in the browser by lib/forest.ts) returns exactly what the
   saved pipeline returns: the browser code is mirrored here line by line, including its 32-bit comparisons.
4. Invalid inputs produce a clear IntakeError, not a crash or a silent wrong answer.

Tests 1-3 need artifacts/final_pipeline.joblib (python -m portfolio_pilot.final_eval, or the GitHub release).
"""
import json
import math

import numpy as np
import pandas as pd
import pytest

from portfolio_pilot.config import PROJECT_ROOT, load_config
from portfolio_pilot.features import CLASSIFIER_FEATURES, build_features
from portfolio_pilot.final_eval import APP_CASES_FILE, APP_MODEL_FILE, FIXED_CASES
from portfolio_pilot.predict import IntakeError, load_pipeline, predict, validate
from portfolio_pilot.serving import RAW_INPUTS, ConservativeArchetypeClassifier, IntakeFeatures

PIPELINE = load_config()["paths"]["artifacts_dir"] / "final_pipeline.joblib"


@pytest.fixture(scope="module")
def pipe():
    if not PIPELINE.exists():
        pytest.skip("artifacts/final_pipeline.joblib not built yet (run python -m portfolio_pilot.final_eval)")
    return load_pipeline(PIPELINE)


def random_intakes(n=400, seed=0):
    """Plausible and edge-case answers covering the whole input range (no data needed)."""
    rng = np.random.default_rng(seed)
    income = np.where(rng.random(n) < 0.08, 0, np.round(np.exp(rng.normal(11, 1.0, n)), -2))
    return pd.DataFrame({
        "age": rng.integers(18, 96, n), "risk_willingness": rng.integers(0, 3, n), "income": income,
        "networth": np.round(rng.normal(0, 1, n) * np.exp(rng.normal(12, 2, n)), -2),
        "liq": np.where(rng.random(n) < 0.05, 0, np.round(np.exp(rng.normal(9, 2, n)), -2)),
    })


# ---------------------------------------------------------------- a line-by-line mirror of app/lib/forest.ts
def app_featurize(bundle, c):
    cap = bundle["caps"]["liq_to_income"]
    nonpos = c["income"] <= 0
    ratio = (cap if c["liq"] > 0 else 0) if nonpos else min(c["liq"] / c["income"], cap)
    return [c["age"], c["risk_willingness"], math.asinh(c["income"]), math.asinh(c["networth"]),
            math.asinh(c["liq"]), math.asinh(ratio), 1 if nonpos else 0]


def app_predict(bundle, x):
    x32 = np.float32(np.asarray(x, dtype=float))                 # Math.fround in forestProbabilities
    proba = np.zeros(len(bundle["classes"]))
    for t in bundle["trees"]:
        node = 0
        while t["children_left"][node] != -1:
            node = t["children_left"][node] if x32[t["feature"][node]] <= t["threshold"][node] else t["children_right"][node]
        leaf = np.asarray(t["values"][node], dtype=float)
        proba += leaf / leaf.sum()
    proba /= len(bundle["trees"])
    best = int(np.argmax(proba))
    lower = max(best - 1, 0)
    chosen = lower if best > 0 and proba[best] - proba[lower] < bundle["tau"] else best
    return proba, bundle["classes"][best], bundle["classes"][chosen]


# ---------------------------------------------------------------- 1. the pipeline loads
def test_saved_pipeline_loads(pipe):
    assert isinstance(pipe, ConservativeArchetypeClassifier)
    assert list(pipe.classes_) == [0, 1, 2, 3, 4]
    assert pipe.tau == load_config()["final"]["tau"]


# ---------------------------------------------------------------- 2. predict.py == saved pipeline
def test_predict_module_matches_pipeline(pipe):
    X = pd.DataFrame(FIXED_CASES)[RAW_INPUTS]
    expected, proba = pipe.predict(X), pipe.predict_proba(X)
    answers = [{"age": c["age"], "risk": c["risk_willingness"], "income": c["income"],
                "networth": c["networth"], "liquid": c["liq"]} for c in FIXED_CASES]
    got = predict(answers, pipeline=pipe)
    assert [g["archetype"] for g in got] == list(expected)
    assert np.allclose([g["probabilities"] for g in got], proba, atol=0)


# ---------------------------------------------------------------- 3. the app's model == saved pipeline
def test_app_model_file_is_the_saved_forest(pipe):
    bundle = json.loads(APP_MODEL_FILE.read_text(encoding="utf-8"))
    rf = pipe.pipeline_.named_steps["model"]
    assert len(bundle["trees"]) == len(rf.estimators_)
    assert bundle["features"] == CLASSIFIER_FEATURES
    assert bundle["tau"] == pipe.tau
    assert bundle["caps"]["liq_to_income"] == pipe.pipeline_.named_steps["intake"].caps["liq_to_income"]


@pytest.mark.parametrize("cases", ["fixed", "random"])
def test_app_predictions_match_pipeline(pipe, cases):
    bundle = json.loads(APP_MODEL_FILE.read_text(encoding="utf-8"))
    X = pd.DataFrame(FIXED_CASES)[RAW_INPUTS] if cases == "fixed" else random_intakes()
    proba, chosen, raw = pipe.predict_proba(X), pipe.predict(X), pipe.predict_raw(X)
    for i, row in enumerate(X.to_dict("records")):
        p, r, c = app_predict(bundle, app_featurize(bundle, row))
        assert np.allclose(p, proba[i], atol=1e-12), f"probabilities differ for {row}"
        assert (r, c) == (raw[i], chosen[i]), f"archetype differs for {row}"


def test_app_check_cases_match_pipeline(pipe):
    """app/scripts/final-cases.json, which npm run check-model compares the browser code with."""
    cases = json.loads(APP_CASES_FILE.read_text(encoding="utf-8"))["cases"]
    X = pd.DataFrame([{"age": c["age"], "risk_willingness": c["risk"], "income": c["income"],
                       "networth": c["networth"], "liq": c["liquid"]} for c in cases])[RAW_INPUTS]
    assert [c["chosen"] for c in cases] == list(pipe.predict(X))
    assert np.allclose([c["proba"] for c in cases], pipe.predict_proba(X), atol=1e-12)


# ---------------------------------------------------------------- the served inputs equal the developed features
def test_intake_features_match_build_features():
    caps = {"dti": 7.32, "liq_to_income": 4.42}
    raw = random_intakes(200, seed=1).assign(debt=1000.0, equity=0.0, fin=1000.0)
    expected = build_features(raw, caps)[CLASSIFIER_FEATURES].to_numpy(float)
    assert np.allclose(IntakeFeatures(caps).transform(raw).to_numpy(float), expected, atol=1e-12)


# ---------------------------------------------------------------- 4. invalid inputs give a clear message
GOOD = {"age": 45, "risk": "average", "income": 93000, "networth": 184700, "liquid": 10000}


@pytest.mark.parametrize("change, message", [
    ({"age": None}, "Age is missing"),
    ({"age": "forty"}, "Age must be a number"),
    ({"age": 150}, "Age must be between"),
    ({"age": 12}, "Age must be between"),
    ({"income": float("nan")}, "Income must be a number"),
    ({"income": -5000}, "Income must be between"),
    ({"liquid": -1}, "Liquid savings must be between"),
    ({"risk": "maybe"}, "Risk willingness must be one of"),
    ({"risk": 3}, "Risk willingness must be one of"),
])
def test_invalid_inputs_give_clear_errors(change, message):
    with pytest.raises(IntakeError, match=message):
        validate({**GOOD, **change})


def test_missing_question_gives_clear_error():
    with pytest.raises(IntakeError, match="Net worth is missing"):
        validate({k: v for k, v in GOOD.items() if k != "networth"})


def test_valid_text_inputs_are_accepted():
    v = validate({"age": "45", "risk": "Above average", "income": "$93,000", "networth": "-1,500", "liquid": "0"})
    assert v == {"age": 45.0, "risk_willingness": 2, "income": 93000.0, "networth": -1500.0, "liq": 0.0}
