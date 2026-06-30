#Lasso Regression (L1 Regularization) from scratch using NumPy.

import numpy as np

class LassoRegressionScratch:
    def __init__(self, alpha=1.0, method='coordinate_descent', lr=0.01, n_iters=1000, verbose=False):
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
        l1_penalty = (self.alpha / m) * np.sum(np.abs(self.theta[1:]))
        return mse + l1_penalty
    
    def _soft_threshold(self, rho, lam):
        if rho > lam:
            return rho - lam
        elif rho < -lam:
            return rho + lam
        else:
            return 0
    
    def fit(self, X, y):
        X_b = self._add_bias(X)
        m, n = X_b.shape
        
        if self.method == 'subgradient':
            self.theta = np.zeros(n)
            for i in range(self.n_iters):
                predictions = X_b @ self.theta
                gradient = (1/m) * X_b.T @ (predictions - y)
                gradient[1:] += (self.alpha / m) * np.sign(self.theta[1:])
                self.theta = self.theta - self.lr * gradient
                cost = self._compute_cost(X_b, y)
                self.cost_history.append(cost)
                if self.verbose and i % 100 == 0:
                    print(f"Iteration {i}: Cost = {cost:.4f}")
        
        elif self.method == 'coordinate_descent':
            self.theta = np.zeros(n)
            for i in range(self.n_iters):
                for j in range(n):
                    residual = y - X_b @ self.theta + self.theta[j] * X_b[:, j]
                    rho = X_b[:, j] @ residual
                    if j == 0:
                        self.theta[j] = rho / np.sum(X_b[:, j] ** 2)
                    else:
                        self.theta[j] = self._soft_threshold(rho, self.alpha) / np.sum(X_b[:, j] ** 2)
                cost = self._compute_cost(X_b, y)
                self.cost_history.append(cost)
                if self.verbose and i % 50 == 0:
                    print(f"Iteration {i}: Cost = {cost:.4f}")
        
        self.bias = self.theta[0]
        self.weights = self.theta[1:]
        return self
    
    def predict(self, X):
        X_b = self._add_bias(X)
        return X_b @ self.theta