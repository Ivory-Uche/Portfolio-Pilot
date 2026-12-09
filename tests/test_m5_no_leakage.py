"""Leakage tests required at M5 (run with: pytest). They use the real data and are skipped if it is missing.

1. No household appears in more than one split.
2. No preprocessing step learns from rows outside the training part (checked for every M5 candidate
   and baseline, inside every cross-validation fold).
3. No code reads the test set.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from portfolio_pilot import clean, dataset, split
from portfolio_pilot.config import PROJECT_ROOT, load_config
from portfolio_pilot.evaluate import cross_validate
from portfolio_pilot.features import CLASSIFIER_FEATURES
from portfolio_pilot.models import candidates
from portfolio_pilot.models.baselines import make_centroid, make_logreg
from portfolio_pilot.models.knn import make_knn

FIT_LOG = []   # row labels seen by every fit, appended by the spy below


class Spy(BaseEstimator, TransformerMixin):
    """A do-nothing first pipeline step that records which rows the pipeline was fitted on."""

    def fit(self, X, y=None, **kw):
        FIT_LOG.append(set(X.index))
        return self

    def transform(self, X):
        return X


@pytest.fixture(scope="module")
def setup():
    cfg = load_config()
    if not cfg["paths"]["scf_file"].exists():
        pytest.skip("SCF file not downloaded")
    return cfg, dataset.build(cfg)


# ---------------------------------------------------------------- 1. splits do not overlap
def test_no_household_in_more_than_one_split(setup):
    cfg, _ = setup
    s = cfg["scf"]
    full = clean.load_scf(cfg["paths"]["scf_file"], s["columns"])
    _, hh = clean.clean_scf(full, s["implicate"])
    parts = split.split_households(hh, s["split"], cfg["seed"], s["min_stratum_size"])
    ids = {n: set(p["household_id"]) for n, p in parts.items()}       # household IDs only, no features
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert sum(len(v) for v in ids.values()) == len(hh)


# ---------------------------------------------------------------- 2. preprocessing sees training rows only
def all_models(cfg):
    seed = cfg["seed"]
    models = {"logreg": make_logreg(seed=seed), "centroid": make_centroid(), "knn": make_knn(15)}
    for name, spec in cfg["tuning"]["candidates"].items():
        first = {k: v[0] for k, v in spec["grid"].items()}
        models[name] = candidates.build(name, {**spec.get("fixed", {}), **first}, seed)
    return models


@pytest.mark.parametrize("name", ["logreg", "centroid", "knn", "knn_tuned", "pca_knn", "cluster_knn", "random_forest"])
def test_every_pipeline_is_fitted_on_fold_training_rows_only(setup, name):
    cfg, b = setup
    models = all_models(cfg)
    if name not in models:
        pytest.skip(f"{name} is disabled in config.yaml")
    model = models[name]
    spied = Pipeline([("spy", Spy()), *model.steps])
    tr = b["data"]["train"]
    X, y, w = tr[CLASSIFIER_FEATURES], tr["archetype"].to_numpy(), tr["weight"].to_numpy(float)
    FIT_LOG.clear()
    cross_validate(spied, X, y, w, n_folds=3, seed=cfg["seed"], n_classes=b["k"])
    folds = list(StratifiedKFold(3, shuffle=True, random_state=cfg["seed"]).split(X, y))
    assert len(FIT_LOG) == 3
    for seen, (a, held) in zip(FIT_LOG, folds):
        assert seen == set(X.index[a])                     # fitted on exactly the fold's training rows
        assert not seen & set(X.index[held])               # never on the held-out rows


def test_scaler_statistics_come_from_training_rows(setup):
    cfg, b = setup
    tr = b["data"]["train"]
    m = make_logreg(seed=cfg["seed"]).fit(tr[CLASSIFIER_FEATURES], tr["archetype"])
    assert np.allclose(m.named_steps["scale"].mean_, tr[CLASSIFIER_FEATURES].mean().to_numpy())


def test_validation_households_are_not_in_training_data(setup):
    _, b = setup
    assert not set(b["data"]["train"]["household_id"]) & set(b["data"]["val"]["household_id"])


# ---------------------------------------------------------------- 3. the test set is never read
def test_test_partition_is_not_built(setup):
    cfg, b = setup
    assert cfg["evaluation"]["use_test"] is False
    assert "test" not in b["data"]


def test_no_code_reads_the_test_set():
    """Only split.py may create the test partition, only dataset.py may drop it, and only final_eval.py
    (the single M6 test evaluation) may ask for it."""
    pattern = re.compile(r"""\[\s*["']test["']\s*\]|use_test\s*=\s*True""")
    offenders = []
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        if path.name in ("split.py", "final_eval.py"):
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert not offenders, offenders
