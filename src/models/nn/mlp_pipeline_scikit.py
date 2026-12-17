import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

import sys
sys.path.append('../..')
from data import load

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==========================================
# CONFIGURATION & DATA LOADING
# ==========================================
FEATURE_COLS = ["speed_rpm", "power_w", "delta_p"]
TARGET_COL = "flow_m3_h"
MODEL_PATH = "artifacts/case_1_sklearn_mlp.joblib"
EPOCHS = 200
BATCH_SIZE = 32  # Shared across CV and final refit

def prepare_data(split):
    df = load(case=1, split=split)
    df["delta_p"] = df["outlet_pressure_bar"] - df["inlet_pressure_bar"]
    return df[FEATURE_COLS], df[TARGET_COL]

X_train, y_train = prepare_data("train")
X_test, y_test = prepare_data("test")

cv = KFold(n_splits=5, shuffle=True, random_state=42)

# ==========================================
# MLP PIPELINE & HYPERPARAMETER GRID
# ==========================================
model = MLPRegressor(
    max_iter=EPOCHS,
    random_state=42,
    solver="sgd",
    momentum=0.0,
    batch_size=BATCH_SIZE,
    alpha=0.0,
    learning_rate="constant",
    shuffle=True,
    n_iter_no_change=EPOCHS,  # Prevents early stopping before 200 epochs so loss_curve_ matches Scratch MLP
)

mlp_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", model)
])

param_grid = {
    "scaler": [StandardScaler()],
    "mlp__hidden_layer_sizes": [(8, 8), (16, 16), (32, 16), (32, 32)],
    "mlp__activation": ["relu", "logistic", "tanh"],
    "mlp__alpha": [0.0],  # 0.0 matches unregularized scratch NN
    "mlp__learning_rate_init": [0.001, 0.005, 0.01]
}

scoring_metrics = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2",
}

# ==========================================
# CROSS-VALIDATION & HYPERPARAMETER TUNING
# ==========================================
print("Running 5-Fold Cross-Validation for Scikit-Learn MLP...\n")
search = GridSearchCV(
    estimator=mlp_pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring=scoring_metrics,
    refit="mse",
    n_jobs=-1,
    return_train_score=True,
    verbose=1,
)
search.fit(X_train, y_train)

best_idx = search.best_index_
res = search.cv_results_

cv_results = pd.DataFrame(res)
cv_results["CV_Val_MSE"] = -cv_results["mean_test_mse"]
cv_results["CV_Train_MSE"] = -cv_results["mean_train_mse"]
top_5 = cv_results.sort_values("CV_Val_MSE").head(5)

print("\n=== Top 5 Scikit-Learn MLP Configurations (5-Fold CV) ===")
for _, row in top_5.iterrows():
    print(f"Val MSE: {row['CV_Val_MSE']:.4f} (Train MSE: {row['CV_Train_MSE']:.4f}) | {row['params']}")

print("\nBest Params:", search.best_params_)
print(f"Train MSE:  {-res['mean_train_mse'][best_idx]:.4f} | Val MSE:  {-res['mean_test_mse'][best_idx]:.4f}")
print(f"Train RMSE: {-res['mean_train_rmse'][best_idx]:.4f} | Val RMSE: {-res['mean_test_rmse'][best_idx]:.4f}")
print(f"Train MAE:  {-res['mean_train_mae'][best_idx]:.4f} | Val MAE:  {-res['mean_test_mae'][best_idx]:.4f}")
print(f"Train R2:   {res['mean_train_r2'][best_idx]:.4f} | Val R2:   {res['mean_test_r2'][best_idx]:.4f}")

# ==========================================
# FINAL UNTOUCHED TEST SET EVALUATION
# ==========================================
best_mlp = search.best_estimator_
test_preds = best_mlp.predict(X_test)

test_metrics = {
    "test_mse": float(mean_squared_error(y_test, test_preds)),
    "test_rmse": float(root_mean_squared_error(y_test, test_preds)),
    "test_mae": float(mean_absolute_error(y_test, test_preds)),
    "test_r2": float(r2_score(y_test, test_preds)),
}

print("\n=== Final Untouched Test Set Performance (Scikit-Learn MLP) ===")
print(f"Test MSE:  {test_metrics['test_mse']:.4f}")
print(f"Test RMSE: {test_metrics['test_rmse']:.4f}")
print(f"Test MAE:  {test_metrics['test_mae']:.4f}")
print(f"Test R2:   {test_metrics['test_r2']:.4f}")

# ==========================================
# SAVE COMPRESSED ARTIFACT (CONSISTENT FORMAT)
# ==========================================
# Multiply loss_curve_ by 2 to match standard MSE (sklearn uses 1/2 MSE)
sk_train_history = [2.0 * loss for loss in best_mlp.named_steps["mlp"].loss_curve_]

artifact = {
    "model": best_mlp,
    "best_params": search.best_params_,
    "best_index": best_idx,
    "cv_results": res,
    "test_metrics": test_metrics,
    "feature_cols": FEATURE_COLS,
    "target_col": TARGET_COL,
    "train_history": sk_train_history,
}

joblib.dump(artifact, MODEL_PATH, compress=3)
print(f"\nSaved compressed Scikit-Learn MLP model & CV results to '{MODEL_PATH}'")
