"""The served pipeline: from a user's five intake answers to the final archetype.

    raw answers -> IntakeFeatures (the 7 model inputs, with the training caps)
                -> model (scikit-learn estimator)
                -> ConservativeArchetypeClassifier (the M5 decision rule, tau)

final_eval.py fits this whole object once, evaluates it on the test set, and saves it as one file
(artifacts/final_pipeline.joblib). predict.py loads that file, so the microproduct can only serve
the pipeline that was evaluated.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.pipeline import Pipeline

from .features import CLASSIFIER_FEATURES

RAW_INPUTS = ["age", "risk_willingness", "income", "networth", "liq"]   # what a user provides


class IntakeFeatures(BaseEstimator, TransformerMixin):
    """Build the 7 classifier features from the raw intake answers.

    Same arithmetic as features.build_features (and export_model.featurize_intake). The caps are the
    training caps fixed at M3; they are stored in the object, so they travel with the saved pipeline.
    """

    def __init__(self, caps=None):
        self.caps = caps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X)[RAW_INPUTS].astype(float)
        cap = float(self.caps["liq_to_income"])
        nonpos = X["income"] <= 0
        lti = X["liq"] / X["income"].where(~nonpos)
        lti = lti.where(~nonpos, np.where(X["liq"] > 0, cap, 0.0)).clip(upper=cap)
        out = pd.DataFrame({
            "age": X["age"],
            "risk_willingness": X["risk_willingness"],
            "asinh_income": np.arcsinh(X["income"]),
            "asinh_networth": np.arcsinh(X["networth"]),
            "asinh_liq": np.arcsinh(X["liq"]),
            "asinh_liq_to_income": np.arcsinh(lti.astype(float)),
            "income_nonpositive": nonpos.astype(int),
        }, index=X.index)
        return out[CLASSIFIER_FEATURES]


def intake_pipeline(model, caps):
    """Prepend IntakeFeatures to a model pipeline (or a single estimator)."""
    steps = model.steps if isinstance(model, Pipeline) else [("model", model)]
    return Pipeline([("intake", IntakeFeatures(caps)), *[(n, clone(s)) for n, s in steps]])


class ConservativeArchetypeClassifier(BaseEstimator, ClassifierMixin):
    """A fitted-together pipeline plus the M5 decision rule.

    If the most likely archetype c > 0 and p(c) - p(c - 1) < tau, predict the safer archetype c - 1.
    """

    def __init__(self, pipeline=None, tau=0.25):
        self.pipeline = pipeline
        self.tau = tau

    def fit(self, X, y, sample_weight=None):
        self.pipeline_ = clone(self.pipeline)
        kw = {"model__sample_weight": sample_weight} if sample_weight is not None else {}
        self.pipeline_.fit(X, y, **kw)
        self.classes_ = self.pipeline_.classes_
        return self

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)

    def predict_raw(self, X):
        """The most likely archetype, before the decision rule."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def predict(self, X):
        proba = self.predict_proba(X)
        idx = proba.argmax(axis=1)
        lower = np.clip(idx - 1, 0, None)
        rows = np.arange(len(idx))
        unsure = (idx > 0) & (proba[rows, idx] - proba[rows, lower] < self.tau)
        return self.classes_[np.where(unsure, lower, idx)]
