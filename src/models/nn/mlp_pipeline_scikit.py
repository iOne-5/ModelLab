import os
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, root_mean_squared_error, r2_score

import sys
sys.path.append('../..')
from data import load

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==========================================
# CONFIGURATION & DATA LOADING
# ==========================================
FEATURE_COLS = ["speed_rpm", "power_w", "delta_p"]
TARGET_COL = "flow_m3_h"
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
    shuffle=True
)

mlp_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", model)
])

param_grid = {
    "scaler": [StandardScaler()],
    "mlp__hidden_layer_sizes": [(8, 8), (16, 16), (32, 16), (32, 32)],
    "mlp__activation": ["relu", "logistic", "tanh"], 
    "mlp__alpha": [0.0],       # 0.0 matches unregularized scratch NN
    "mlp__learning_rate_init": [0.001, 0.005, 0.01]
}

# ==========================================
# CROSS-VALIDATION & HYPERPARAMETER TUNING
# ==========================================
print("Running 5-Fold Cross-Validation for Scikit-Learn MLP...\n")
search = GridSearchCV(
    estimator=mlp_pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    return_train_score=True
)
search.fit(X_train, y_train)

cv_results = pd.DataFrame(search.cv_results_)
cv_results["CV_Val_MSE"] = -cv_results["mean_test_score"]
cv_results["CV_Train_MSE"] = -cv_results["mean_train_score"]
top_5 = cv_results.sort_values("CV_Val_MSE").head(5)

print("=== Top 5 Scikit-Learn MLP Configurations (5-Fold CV) ===")
for _, row in top_5.iterrows():
    print(f"Val MSE: {row['CV_Val_MSE']:.4f} (Train MSE: {row['CV_Train_MSE']:.4f}) | {row['params']}")

best_mlp = search.best_estimator_
best_cv_mse = float(-search.best_score_)
print(f"\nBest MLP CV MSE:  {best_cv_mse:.4f}")
print(f"Best MLP CV RMSE: {np.sqrt(best_cv_mse):.4f}")
print(f"Best MLP Params:  {search.best_params_}")

# ==========================================
# SAVE MODEL + PARAMETERS (.JOBLIB)
# ==========================================
os.makedirs("artifacts", exist_ok=True)
artifact_path = "artifacts/case_1_sklearn_mlp.joblib"

# Multiply loss_curve_ by 2 to match standard MSE (sklearn uses 1/2 MSE)
sk_train_history = [2.0 * loss for loss in best_mlp.named_steps["mlp"].loss_curve_]

sk_artifact = {
    "model_name": "Scikit-Learn MLP",
    "best_params": search.best_params_,
    "cv_val_mse": best_cv_mse,
    "train_history": sk_train_history,
    "model": best_mlp
}
joblib.dump(sk_artifact, artifact_path)
print(f"Saved Scikit-Learn MLP artifact to: {artifact_path}")

# ==========================================
# FINAL UNTOUCHED TEST SET EVALUATION
# ==========================================
loaded = joblib.load(artifact_path)
test_preds = loaded["model"].predict(X_test)

print("\n=== Final Untouched Test Set Performance (Scikit-Learn) ===")
print(f"Test MSE:  {mean_squared_error(y_test, test_preds):.4f}")
print(f"Test RMSE: {root_mean_squared_error(y_test, test_preds):.4f}")
print(f"Test R2:   {r2_score(y_test, test_preds):.4f}")
