"""Predict a user's investor archetype with the saved final pipeline. Every prediction goes through here.

    from portfolio_pilot.predict import predict
    predict({"age": 45, "risk": "average", "income": 93000, "networth": 184700, "liquid": 10000})

or, from the command line:

    python -m portfolio_pilot.predict --age 45 --risk average --income 93000 --networth 184700 --liquid 10000

The pipeline (artifacts/final_pipeline.joblib) is written by `python -m portfolio_pilot.final_eval`, or downloaded
from the GitHub release (see the README). It contains everything from the raw answers to the final archetype:
the feature preparation with the training caps, the random forest and the decision rule.
"""
import argparse
import json
import math
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import load_config
from .serving import RAW_INPUTS

RISK_LEVELS = {"none": 0, "low": 0, "no risk": 0, "average": 1, "above average": 2, "high": 2}
LIMITS = {"age": (18, 100), "income": (0, 1e9), "liq": (0, 1e10), "networth": (-1e9, 1e10)}


class IntakeError(ValueError):
    """An intake answer that is missing, not a number, or outside the range the model was trained on."""


def _number(answers, keys, label):
    key = next((k for k in keys if k in answers), None)
    if key is None or answers[key] is None or (isinstance(answers[key], str) and not answers[key].strip()):
        raise IntakeError(f"{label} is missing.")
    try:
        value = float(str(answers[key]).replace(",", "").replace("$", "")) if isinstance(answers[key], str) \
            else float(answers[key])
    except (TypeError, ValueError):
        raise IntakeError(f"{label} must be a number, got {answers[key]!r}.") from None
    if not math.isfinite(value):
        raise IntakeError(f"{label} must be a number, got {answers[key]!r}.")
    return value


def validate(answers):
    """Check one user's answers and return them under the names the pipeline expects. Raises IntakeError."""
    if not isinstance(answers, dict):
        raise IntakeError("Answers must be given as a dictionary of the five intake questions.")
    age = _number(answers, ["age"], "Age")
    income = _number(answers, ["income"], "Income")
    networth = _number(answers, ["networth", "net_worth"], "Net worth")
    liq = _number(answers, ["liquid", "liq", "savings"], "Liquid savings")

    risk = next((answers[k] for k in ("risk", "risk_willingness") if k in answers), None)
    if isinstance(risk, str):
        text = risk.strip().lower()
        risk = int(text) if text.isdigit() else RISK_LEVELS.get(text, risk)
    if risk is None or isinstance(risk, bool) or risk not in (0, 1, 2):
        raise IntakeError("Risk willingness must be one of: none (0), average (1), above average (2); "
                          f"got {risk!r}.")

    for label, name, value in [("Age", "age", age), ("Income", "income", income), ("Liquid savings", "liq", liq),
                               ("Net worth", "networth", networth)]:
        lo, hi = LIMITS[name]
        if not lo <= value <= hi:
            raise IntakeError(f"{label} must be between {lo:,.0f} and {hi:,.0f}; got {value:,.0f}.")
    return {"age": age, "risk_willingness": int(risk), "income": income, "networth": networth, "liq": liq}


@lru_cache(maxsize=2)
def load_pipeline(path=None):
    """Load the saved final pipeline once; a clear message if it has not been built or downloaded yet."""
    cfg = load_config()
    path = path or (cfg["paths"]["artifacts_dir"] / "final_pipeline.joblib")
    try:
        return joblib.load(path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Saved pipeline not found at {path}. Run `python -m portfolio_pilot.final_eval` once, "
            "or download final_pipeline.joblib from the GitHub release into artifacts/ (see the README).") from None


@lru_cache(maxsize=1)
def _names():
    return {int(k): v["name"] for k, v in load_config()["portfolio"]["archetypes"].items()}


def predict(answers, pipeline=None):
    """Archetype, its name, the probability of every archetype, and whether the decision rule moved it.

    `answers` is one dictionary, or a list of dictionaries (then a list of results is returned).
    """
    many = isinstance(answers, list)
    rows = [validate(a) for a in (answers if many else [answers])]
    pipe = pipeline or load_pipeline()
    X = pd.DataFrame(rows)[RAW_INPUTS]
    proba = pipe.predict_proba(X)
    chosen, raw = pipe.predict(X), pipe.predict_raw(X)
    rough_below = load_config()["final"]["rough_below"]
    out = []
    for i in range(len(rows)):
        conf = float(proba[i, list(pipe.classes_).index(chosen[i])])
        out.append({"archetype": int(chosen[i]), "name": _names().get(int(chosen[i])),
                    "raw_archetype": int(raw[i]), "adjusted": bool(chosen[i] != raw[i]),
                    "probabilities": [float(p) for p in proba[i]], "confidence": conf,
                    "rough": conf < rough_below})
    return out if many else out[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Predict an investor archetype from the five intake answers.")
    for name in ["age", "income", "networth", "liquid"]:
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--risk", required=True, help="none, average or above average (or 0, 1, 2)")
    a = vars(ap.parse_args(argv))
    if a["risk"].isdigit():
        a["risk"] = int(a["risk"])
    try:
        print(json.dumps(predict(a), indent=2))
    except IntakeError as e:
        raise SystemExit(f"Invalid input: {e}")


if __name__ == "__main__":
    main()
