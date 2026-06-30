"""
Preprocessing utilities — built from scratch using NumPy.
"""

import numpy as np


class StandardScalerManual:
    """
    Standardize features by removing the mean and scaling to unit variance.
    Built from scratch using NumPy.
    """
    
    def __init__(self):
        self.mean_ = None
        self.std_ = None
    
    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        # Avoid division by zero
        self.std_[self.std_ == 0] = 1
        return self
    
    def transform(self, X):
        return (X - self.mean_) / self.std_
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
