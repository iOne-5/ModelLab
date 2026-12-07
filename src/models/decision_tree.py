import numpy as np
import numpy.typing as npt
from typing import Tuple, Optional
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import cross_validate


def mse(y):
    return np.mean((y - np.mean(y)) ** 2)


def best_split(
    X: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> Tuple[Optional[int], Optional[float], float]:
    best_feature, best_thresh, best_mse = None, None, float("inf")
    n_samples, n_features = X.shape

    for feature in range(n_features):
        #thresholds = np.unique(X[:, feature])
        values = np.unique(X[:, feature])
        thresholds = (values[:-1] + values[1:]) / 2  # midpoints between neighbouring values
        for thresh in thresholds:
            left_bitmask = X[:, feature] <= thresh
            right_bitmask = ~left_bitmask

            if not np.any(left_bitmask) or not np.any(right_bitmask):
                continue

            mse_left = mse(y[left_bitmask])
            mse_right = mse(y[right_bitmask])
            weighted_mse = (
                len(y[left_bitmask]) * mse_left + len(y[right_bitmask]) * mse_right
            ) / n_samples

            if weighted_mse < best_mse:
                best_feature, best_thresh, best_mse = feature, thresh, weighted_mse

    return best_feature, best_thresh, best_mse


class Node:
    def __init__(self, feature_: int, threshold_: float, left_subtree_, right_subtree_):
        self.feature = feature_
        self.threshold = threshold_
        self.left_subtree = left_subtree_
        self.right_subtree = right_subtree_


class RegressionTree(BaseEstimator, RegressorMixin):
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def _build_tree(
        self, X: npt.NDArray[np.float64], y: npt.NDArray[np.float64], depth_=0
    ):
        if (
            depth_ >= self.max_depth
            or len(y) < self.min_samples_split
            or len(set(y)) == 1
        ):
            return np.mean(y)

        feature, thresh, error = best_split(X, y)
        if feature is None:
            return np.mean(y)

        left_bitmask = X[:, feature] <= thresh
        right_bitmask = ~left_bitmask

        left_subtree = self._build_tree(X[left_bitmask], y[left_bitmask], depth_ + 1)
        right_subtree = self._build_tree(X[right_bitmask], y[right_bitmask], depth_ + 1)

        return Node(feature, thresh, left_subtree, right_subtree)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.tree_ = self._build_tree(X, y)
        return self

    def predict_one(self, x, node):
        if not isinstance(node, Node):
            return node
        if x[node.feature] <= node.threshold:
            return self.predict_one(x, node.left_subtree)
        else:
            return self.predict_one(x, node.right_subtree)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.array([self.predict_one(sample, self.tree_) for sample in X])
