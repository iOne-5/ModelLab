import numpy as np
import joblib
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.tree import DecisionTreeRegressor

import sys
sys.path.append('..')
from data import load

# ==========================================
# CONFIGURATION & DATA LOADING
# ==========================================
FEATURE_COLS = ["speed_rpm", "power_w", "delta_p"]
TARGET_COL = "flow_m3_h"

def prepare_data(split):
    df = load(case=1, split=split)
    df["delta_p"] = df["outlet_pressure_bar"] - df["inlet_pressure_bar"]
    return df[FEATURE_COLS], df[TARGET_COL]

X_train, y_train = prepare_data("train")
X_test, y_test = prepare_data("test")


# ==========================================
# TRAINING
# ==========================================
# Cross-validation splitter (match the random_state/splits of your other models)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Base AdaBoost model
ada = AdaBoostRegressor(
    estimator=DecisionTreeRegressor(random_state=42),
    random_state=42,
)

# Exhaustive parameter grid (4 x 4 x 4 x 3 = 192 combinations)
param_grid = {
    "estimator__max_depth": [2, 3, 4, 5],
    "n_estimators": [50, 100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1, 0.5],
    "loss": ["linear", "square", "exponential"],
}

# Evaluation metrics
scoring_metrics = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2",
}

# Run GridSearchCV
grid_ada = GridSearchCV(
    estimator=ada,
    param_grid=param_grid,
    scoring=scoring_metrics,
    refit='mse', # Used metric to pick best model
    cv=cv,
    n_jobs=-1,
    verbose=1,  # Prints progress updates so you can track runtime
    return_train_score=True
)

grid_ada.fit(X_train, y_train)

# Extract all train and validation metrics for the winning hyperparameter combination
best_idx = grid_ada.best_index_
res = grid_ada.cv_results_

print("\nBest Params:", grid_ada.best_params_)
print(f"Train MSE:  {-res['mean_train_mse'][best_idx]:.4f} | Val MSE:  {-res['mean_test_mse'][best_idx]:.4f}")
print(f"Train RMSE: {-res['mean_train_rmse'][best_idx]:.4f} | Val RMSE: {-res['mean_test_rmse'][best_idx]:.4f}")
print(f"Train MAE:  {-res['mean_train_mae'][best_idx]:.4f} | Val MAE:  {-res['mean_test_mae'][best_idx]:.4f}")
print(f"Train R2:   {res['mean_train_r2'][best_idx]:.4f} | Val R2:   {res['mean_test_r2'][best_idx]:.4f}")

# Results & Test Evaluation
best_ada = grid_ada.best_estimator_
test_preds = best_ada.predict(X_test)

test_metrics = {
    "test_mse": mean_squared_error(y_test, test_preds),
    "test_rmse": root_mean_squared_error(y_test, test_preds),
    "test_mae": mean_absolute_error(y_test, test_preds),
    "test_r2": r2_score(y_test, test_preds),
}

print("\n--- Held-Out Test Set Performance ---")
print(f"Test MSE:  {test_metrics['test_mse']:.4f}")
print(f"Test RMSE: {test_metrics['test_rmse']:.4f}")
print(f"Test MAE:  {test_metrics['test_mae']:.4f}")
print(f"Test R2:   {test_metrics['test_r2']:.4f}")

# ==========================================
# SAVE COMPRESSED ARTIFACT
# ==========================================
MODEL_PATH = "ada_case1_flow_artifact.joblib"

artifact = {
    "model": best_ada,
    "best_params": grid_ada.best_params_,
    "best_index": grid_ada.best_index_,
    "cv_results": grid_ada.cv_results_,
    "test_metrics": test_metrics,
    "feature_cols": FEATURE_COLS,
    "target_col": TARGET_COL,
}

joblib.dump(artifact, MODEL_PATH, compress=3)
print(f"Saved compressed AdaBoost model & CV results to '{MODEL_PATH}'")
