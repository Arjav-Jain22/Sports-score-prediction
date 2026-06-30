"""
Performance Evaluation Module — Built from scratch using NumPy.
"""

import numpy as np


def mean_squared_error(y_true, y_pred):
    """Mean Squared Error."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true, y_pred):
    """Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def r2_score(y_true, y_pred):
    """R² (Coefficient of Determination)."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)


def mean_absolute_error(y_true, y_pred):
    """Mean Absolute Error."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))


def evaluate_model(y_true, y_pred, model_name="Model"):
    """Comprehensive model evaluation."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    print(f"\n{'='*50}")
    print(f"📊 {model_name} — Evaluation Report")
    print(f"{'='*50}")
    print(f"  MSE  : {mse:>12.4f}")
    print(f"  RMSE : {rmse:>12.4f}")
    print(f"  MAE  : {mae:>12.4f}")
    print(f"  R²   : {r2:>12.4f}")
    print(f"{'='*50}")
    
    return {
        'Model': model_name,
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2
    }