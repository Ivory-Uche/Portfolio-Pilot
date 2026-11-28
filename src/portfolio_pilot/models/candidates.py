"""M5 candidate models. Each function only builds a pipeline; tune.py tunes it and evaluate.py scores it.

Every step that learns from data (scaling, PCA, the k-means behind cluster features) is a pipeline step,
so cross-validation refits it on the training rows of each fold and it never sees held-out rows.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .knn import make_knn


class ClusterFeatures(BaseEstimator, TransformerMixin):
    """Add each household's k-means segment (one-hot) and its distance to that segment's centre.

    The k-means model is fitted on the 7 standardised intake features of the rows passed to fit(),
    i.e. the training rows of the current fold. It is NOT the archetype clustering, which uses
    variables the intake form does not collect and defines the target.
    """

    def __init__(self, n_segments=5, seed=7275):
        self.n_segments = n_segments
        self.seed = seed

    def fit(self, X, y=None):
        self.kmeans_ = KMeans(n_clusters=self.n_segments, n_init=10, random_state=self.seed).fit(X)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        seg = self.kmeans_.predict(X)
        onehot = np.eye(self.n_segments)[seg]
        dist = np.linalg.norm(X - self.kmeans_.cluster_centers_[seg], axis=1, keepdims=True)
        return np.hstack([X, onehot, dist])


def make_knn_tuned(k=15, metric="euclidean", weights="uniform"):
    """Candidate 1: k-NN, tuned over k, the distance and the neighbour weighting."""
    return make_knn(k=k, weights=weights, metric=metric)


def make_pca_knn(n_components=4, k=15, metric="euclidean", weights="uniform"):
    """Candidate 2: k-NN on principal components of the standardised intake features."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=n_components)),
        ("model", KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)),
    ])


def make_cluster_knn(n_segments=5, k=15, metric="euclidean", weights="uniform", seed=7275):
    """Candidate 3: k-NN with k-means cluster features (segment + distance to its centre)."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("clusters", ClusterFeatures(n_segments=n_segments, seed=seed)),
        ("rescale", StandardScaler()),          # put the new columns on the same scale as the others
        ("model", KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)),
    ])


def make_random_forest(n_estimators=200, max_depth=None, min_samples_leaf=1, max_features="sqrt",
                       class_weight="balanced", seed=7275):
    """Extra candidate (beyond the course): a random forest, many decision trees on random
    resamples of the households and random subsets of the features, averaged. Trees need no scaling.
    Survey weights are passed when fitting (model__sample_weight)."""
    return Pipeline([("model", RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        max_features=max_features, class_weight=class_weight, random_state=seed, n_jobs=-1))])


BUILDERS = {
    "knn_tuned": make_knn_tuned,
    "pca_knn": make_pca_knn,
    "cluster_knn": make_cluster_knn,
    "random_forest": make_random_forest,
}


def build(name, params, seed):
    """Build candidate `name` with `params`; the seed is passed to the candidates that use one."""
    p = dict(params)
    if name in ("cluster_knn", "random_forest"):
        p["seed"] = seed
    return BUILDERS[name](**p)
