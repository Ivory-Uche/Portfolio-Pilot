"""M5 figures drawn from the tuning log (no retraining)."""
import json

import matplotlib.pyplot as plt
import numpy as np


def validation_curves(log, best, specs, path):
    """For each candidate: training (fold-train) and cross-validated macro F1 against its main hyperparameter,
    with the other hyperparameters held at their tuned values."""
    names = list(best)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        param = specs[name]["curve_param"]
        others = {k: v for k, v in best[name].items() if k != param and k in specs[name]["grid"]}
        d = log[log["candidate"] == name].copy()
        for k, v in others.items():
            d = d[d["params"].map(lambda s, k=k, v=v: json.loads(s)[k] == v)]
        xs = [json.loads(s)[param] for s in d["params"]]          # keep ints and None exactly (no float cast)
        labels = ["None" if x is None else str(x) for x in xs]
        pos = np.arange(len(d))
        ax.plot(pos, d["fold_train_macro_f1_mean"], marker="o", label="Training folds")
        ax.errorbar(pos, d["cv_macro_f1_mean"], yerr=d["cv_macro_f1_sd"], marker="o", capsize=2,
                    label="Cross-validated")
        chosen = labels.index("None" if best[name][param] is None else str(best[name][param]))
        ax.axvline(chosen, color="grey", ls="--", lw=1)
        ax.set_xticks(pos, labels)
        ax.set_xlabel(param.replace("_", " "))
        ax.set_title(specs[name]["label"].split(": ")[-1], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Macro F1 (survey-weighted)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
