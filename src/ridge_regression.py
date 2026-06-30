#Ridge Regression (L2 Regularization) from scratch using NumPy.

import numpy as np

class RidgeRegressionScratch:
    def __init__(self, alpha=1.0, method='closed_form', lr=0.01, n_iters=1000, verbose=False):
        self.alpha = alpha
        self.method = method
        self.lr = lr
        self.n_iters = n_iters
        self.verbose = verbose
        self.theta = None
        self.cost_history = []
    
    def _add_bias(self, X):
        return np.c_[np.ones((X.shape[0], 1)), X]
    
    def _compute_cost(self, X_b, y):
        m = len(y)
        predictions = X_b @ self.theta
        mse = (1 / (2 * m)) * np.sum((predictions - y) ** 2)
        l2_penalty = (self.alpha / (2 * m)) * np.sum(self.theta[1:] ** 2)
        return mse + l2_penalty
    
    def fit(self, X, y):
        X_b = self._add_bias(X)
        m, n = X_b.shape
        
        if self.method == 'closed_form':
            identity = np.eye(n)
            identity[0, 0] = 0
            self.theta = np.linalg.pinv(X_b.T @ X_b + self.alpha * identity) @ X_b.T @ y
        
        elif self.method == 'gradient_descent':
            self.theta = np.zeros(n)
            for i in range(self.n_iters):
                predictions = X_b @ self.theta
                gradient = (1/m) * X_b.T @ (predictions - y)
                gradient[1:] += (self.alpha / m) * self.theta[1:]
                self.theta = self.theta - self.lr * gradient
                cost = self._compute_cost(X_b, y)
                self.cost_history.append(cost)
                if self.verbose and i % 100 == 0:
                    print(f"Iteration {i}: Cost = {cost:.4f}")
        
        self.bias = self.theta[0]
        self.weights = self.theta[1:]
        return self
    
    def predict(self, X):
        X_b = self._add_bias(X)
        return X_b @ self.theta