import sys
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold

sys.path.append("..")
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

# Cross-validation splitter (identical to your previous models)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Base Random Forest model
rf = RandomForestRegressor(random_state=42, n_jobs=-1)

# Exhaustive parameter grid (3 x 4 x 3 x 3 = 108 combinations)
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 15, 20],
    "min_samples_leaf": [1, 2, 5],
    "max_features": [1.0, "sqrt", 2],
}

# Evaluation metrics
scoring_metrics = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2",
}

# Run GridSearchCV
grid_rf = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring=scoring_metrics,
    refit='mse',
    return_train_score=True,
    cv=cv,
    n_jobs=-1,
    verbose=1,
)

grid_rf.fit(X_train, y_train)

# Extract all train and validation metrics for the winning hyperparameter combination
best_idx = grid_rf.best_index_
res = grid_rf.cv_results_

print("\nBest Params:", grid_rf.best_params_)
print(f"Train MSE:  {-res['mean_train_mse'][best_idx]:.4f} | Val MSE:  {-res['mean_test_mse'][best_idx]:.4f}")
print(f"Train RMSE: {-res['mean_train_rmse'][best_idx]:.4f} | Val RMSE: {-res['mean_test_rmse'][best_idx]:.4f}")
print(f"Train MAE:  {-res['mean_train_mae'][best_idx]:.4f} | Val MAE:  {-res['mean_test_mae'][best_idx]:.4f}")
print(f"Train R2:   {res['mean_train_r2'][best_idx]:.4f} | Val R2:   {res['mean_test_r2'][best_idx]:.4f}")

# Results & Test Evaluation
best_rf = grid_rf.best_estimator_
test_preds = best_rf.predict(X_test)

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
MODEL_PATH = "rf_case1_flow_artifact.joblib"
artifact = {
    "model": best_rf,
    "best_params": grid_rf.best_params_,
    "best_index": best_idx,
    "cv_results": res,
    "test_metrics": test_metrics,
    "feature_cols": FEATURE_COLS,
    "target_col": TARGET_COL,
}

joblib.dump(artifact, MODEL_PATH, compress=3)
print(f"\nSaved compressed Random Forest model & CV results to '{MODEL_PATH}'")
