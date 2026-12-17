import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error, r2_score

sys.path.append("..")
from data import load

# ==========================================
# CONFIGURATION & DATA LOADING
# ==========================================
FEATURE_COLS = [
    'operating_state', 'speed_rpm', 'power_w',
    'inlet_pressure_bar', 'outlet_pressure_bar', 'measured_head_m',
    'current_a', 'torque_nm', 'temperature_c'
]

TARGET_COL = 'flow_m3_h'
NUM_SPLITS = 5
MODEL_PATH = "rf_flow_m3_h_artifact.joblib"

def prepare_data(case=2, split='train', get_group=False):
    # Read the data
    df = load(case=case, split=split)
    # Change categorical feature to numerical feature
    encoding = {"stable": 0, "transient": 1}
    df['operating_state'] = df['operating_state'].map(encoding)
    # Get the Group column 'pump_id'
    group = df['pump_id']
    if get_group:
        return df[FEATURE_COLS], df[TARGET_COL], group
    return df[FEATURE_COLS], df[TARGET_COL]

X_train, y_train, GROUP = prepare_data(case=2, split='train', get_group=True)
X_test, y_test = prepare_data(case=2, split='test')

# ==========================================
# TRAINING
# ==========================================
param_grid = {
    "n_estimators": [100, 200, 500 ],
    "max_depth": [6, 10, 15, None],
    "min_samples_leaf": [ 1, 5, 10, 20 ],
    "max_features": ["sqrt", 0.8],
}

scoring_metrics = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2",
}

cv = GroupKFold(n_splits=NUM_SPLITS)

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=1),
    param_grid=param_grid,
    cv=cv,
    scoring=scoring_metrics,
    refit="mse",  # Metric used for picking best model (minimizes MSE & RMSE identically)
    return_train_score=True,
    n_jobs=-1,
    verbose=1
)

# Model training (train every possible combination)
grid_search.fit(X_train, y_train, groups=GROUP)

# Extract all train and validation metrics for the winning hyperparameter combination
best_idx = grid_search.best_index_
res = grid_search.cv_results_

print("\nBest Params:", grid_search.best_params_)
print(f"Train MSE:  {-res['mean_train_mse'][best_idx]:.3f} | Val MSE:  {-res['mean_test_mse'][best_idx]:.3f}")
print(f"Train RMSE: {-res['mean_train_rmse'][best_idx]:.3f} | Val RMSE: {-res['mean_test_rmse'][best_idx]:.3f}")
print(f"Train MAE:  {-res['mean_train_mae'][best_idx]:.3f} | Val MAE:  {-res['mean_test_mae'][best_idx]:.3f}")
print(f"Train R2:   {res['mean_train_r2'][best_idx]:.3f} | Val R2:   {res['mean_test_r2'][best_idx]:.3f}")

best_rf = grid_search.best_estimator_

# ==========================================
# FINAL TEST SET EVALUATION
# ==========================================
y_pred = best_rf.predict(X_test)

test_metrics = {
    "test_mse": mean_squared_error(y_test, y_pred),
    "test_rmse": root_mean_squared_error(y_test, y_pred),
    "test_mae": mean_absolute_error(y_test, y_pred),
    "test_r2": r2_score(y_test, y_pred),
}

print("\n--- Held-Out Test Set Performance ---")
print(f"Test MSE:  {test_metrics['test_mse']:.3f}")
print(f"Test RMSE: {test_metrics['test_rmse']:.3f}")
print(f"Test MAE:  {test_metrics['test_mae']:.3f}")
print(f"Test R2:   {test_metrics['test_r2']:.3f}")

# ==========================================
# SAVE ARTIFACT 
# ==========================================
fold_pumps = [
    GROUP.iloc[val_idx].unique().tolist()
    for _, val_idx in cv.split(X_train, y_train, GROUP)
]

artifact = {
    "model": best_rf,
    "best_params": grid_search.best_params_,
    "best_index": best_idx,
    "cv_results": res,
    "test_metrics": test_metrics,
    "feature_cols": FEATURE_COLS,
    "target_col": TARGET_COL,
    "fold_pumps": fold_pumps,
}

joblib.dump(artifact, MODEL_PATH, compress=3)
print(f"\nSaved compressed model & CV results to '{MODEL_PATH}'")
