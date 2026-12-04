"""Hierarchical Risk Parity (López de Prado, 2016): daily simple returns to portfolio weights."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def log_to_simple_returns(log_returns):
    """Convert log returns log(P_t / P_{t-1}) into simple returns P_t / P_{t-1} - 1."""
    return np.expm1(log_returns)


def correlation_distance(corr):
    """Turn a correlation matrix into distances d = sqrt(0.5 * (1 - rho)) in [0, 1]."""
    clipped = np.clip(corr.to_numpy(dtype=float), -1.0, 1.0)
    dist = np.sqrt(0.5 * (1.0 - clipped))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    return pd.DataFrame(dist, index=corr.index, columns=corr.columns)


def quasi_diagonalize(dist, method="single"):
    """Cluster the distance matrix and return (ordered_tickers, linkage_matrix)."""
    condensed = squareform(dist.to_numpy(dtype=float), checks=False)
    tree = linkage(condensed, method=method)
    order = [dist.index[i] for i in leaves_list(tree)]
    return order, tree


def cluster_variance(cov, tickers):
    """Variance of the inverse-variance portfolio formed inside `tickers`."""
    sub = cov.loc[tickers, tickers].to_numpy(dtype=float)
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def recursive_bisection(cov, ordered_tickers):
    """Split the ordered list in half repeatedly, allocating inversely to cluster variance."""
    weights = pd.Series(1.0, index=list(ordered_tickers), dtype=float)
    clusters = [list(ordered_tickers)]
    while clusters:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            v_left = cluster_variance(cov, left)
            v_right = cluster_variance(cov, right)
            alpha = 1.0 - v_left / (v_left + v_right)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
    return weights


def hrp_weights(returns, linkage_method="single"):
    """Compute positive HRP weights summing to 1 from a DataFrame of daily simple returns."""
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] == 0:
        raise ValueError("returns must be a non-empty DataFrame with one column per asset.")
    if len(returns) < 2:
        raise ValueError("returns must contain at least 2 observations to estimate covariance.")
    if returns.isna().any().any() or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns contains missing or non-finite values.")

    if returns.shape[1] == 1:
        return pd.Series([1.0], index=returns.columns, dtype=float)

    cov = returns.cov()
    if (np.diag(cov.to_numpy(dtype=float)) <= 0).any():
        raise ValueError("Every asset must have strictly positive return variance.")

    corr = returns.corr()
    dist = correlation_distance(corr)
    ordered, _ = quasi_diagonalize(dist, method=linkage_method)
    weights = recursive_bisection(cov, ordered).reindex(returns.columns)
    return weights / weights.sum()
