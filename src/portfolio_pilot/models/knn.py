"""k-nearest neighbours: the M4 baseline and the tuned M5 candidate share this one builder."""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_knn(k=15, weights="uniform", metric="euclidean"):
    """k-NN on standardised intake features.

    The scaler is a pipeline step, so it is refitted on the training rows of every fold.
    k-NN cannot use survey weights when fitting; it is still evaluated with them.
    """
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)),
    ])
