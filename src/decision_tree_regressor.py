"""
Decision Tree Regressor from scratch using NumPy.
Uses variance reduction (MSE) as splitting criterion.
"""

import numpy as np


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
    
    def is_leaf(self):
        return self.value is not None


class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=10, min_samples_split=20, verbose=False):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.verbose = verbose
        self.root = None
    
    def _mse(self, y):
        if len(y) == 0:
            return 0
        return np.mean((y - np.mean(y)) ** 2)
    
    def _best_split(self, X, y):
        best_mse = float('inf')
        best_feature = None
        best_threshold = None
        best_left_idx = None
        best_right_idx = None
        n_samples, n_features = X.shape
        
        for feature in range(n_features):
            thresholds = np.percentile(X[:, feature], [25, 50, 75])
            for threshold in thresholds:
                left_idx = X[:, feature] <= threshold
                right_idx = X[:, feature] > threshold
                if np.sum(left_idx) < 1 or np.sum(right_idx) < 1:
                    continue
                n_left = np.sum(left_idx)
                n_right = np.sum(right_idx)
                weighted_mse = (n_left / n_samples) * self._mse(y[left_idx]) + \
                               (n_right / n_samples) * self._mse(y[right_idx])
                if weighted_mse < best_mse:
                    best_mse = weighted_mse
                    best_feature = feature
                    best_threshold = threshold
                    best_left_idx = left_idx
                    best_right_idx = right_idx
        
        return best_feature, best_threshold, best_left_idx, best_right_idx
    
    def _build_tree(self, X, y, depth=0):
        n_samples = len(y)
        if (depth >= self.max_depth or 
            n_samples < self.min_samples_split or 
            np.std(y) < 1e-7):
            return Node(value=np.mean(y))
        
        feature, threshold, left_idx, right_idx = self._best_split(X, y)
        if feature is None:
            return Node(value=np.mean(y))
        
        left_subtree = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right_subtree = self._build_tree(X[right_idx], y[right_idx], depth + 1)
        return Node(feature=feature, threshold=threshold, left=left_subtree, right=right_subtree)
    
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.root = self._build_tree(X, y)
        return self
    
    def _predict_sample(self, x, node):
        if node.is_leaf():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)
    
    def predict(self, X):
        X = np.array(X)
        return np.array([self._predict_sample(x, self.root) for x in X])