import itertools
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

import sys
sys.path.append('../..')
from data import load

# Scratch Implementation of MLP
from models.nn.nn import MLP
from models.nn.activations import ReLU, Sigmoid, Tanh, Linear

np.random.seed(42)

# ==========================================
# DATA LOADING
# ==========================================
FEATURE_COLS = ["speed_rpm", "power_w", "delta_p"]
TARGET_COL = "flow_m3_h"
MODEL_PATH = "artifacts/case_1_scratch_mlp.joblib"
EPOCHS = 200
BATCH_SIZE = 32  # Shared across CV and final refit

def prepare_data(split):
    df = load(case=1, split=split)
    df["delta_p"] = df["outlet_pressure_bar"] - df["inlet_pressure_bar"]
    return (
        df[FEATURE_COLS].to_numpy(dtype=np.float64),
        df[TARGET_COL].to_numpy(dtype=np.float64)
    )

X_train, y_train = prepare_data("train")
X_test, y_test = prepare_data("test")

# ==========================================
# CV + HYPERPARAMETER TUNING
# ==========================================
ACT_MAP = {"relu": ReLU, "sigmoid": Sigmoid, "tanh": Tanh}

param_grid = {
    "nouts": [[8, 8, 1], [16, 16, 1], [32, 16, 1], [32, 32, 1]],
    "hidden_act": ["relu", "sigmoid", "tanh"],
    "lr": [0.01, 0.05, 0.1],  # learning rate initialization
    "lr_decay": [0.98, 0.99]
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)
grid_combos = list(itertools.product(
    param_grid["nouts"],
    param_grid["hidden_act"],
    param_grid["lr"],
    param_grid["lr_decay"]
))

results = []
print(f"Running 5-Fold Cross-Validation across {len(grid_combos)} Scratch MLP configurations...\n")

for nouts, hidden_act_name, lr, lr_decay in grid_combos:
    fold_val_mses = []
    fold_train_mses = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train)):
        # Leak-free scaling inside each fold
        scaler = StandardScaler()
        X_tr_fold = scaler.fit_transform(X_train[train_idx])
        X_va_fold = scaler.transform(X_train[val_idx])
        y_tr_fold, y_va_fold = y_train[train_idx], y_train[val_idx]

        np.random.seed(42 + fold_idx)
        model = MLP(
            nin=3,
            nouts=nouts,
            hidden_act=ACT_MAP[hidden_act_name],
            out_act=Linear
        )
        model.fit(
            X_tr_fold,
            y_tr_fold,
            epoch=EPOCHS,
            batch_size=BATCH_SIZE,
            lr=lr,
            lr_decay=lr_decay,
            shuffle=True,
            return_loss=False
        )

        fold_train_mses.append(mean_squared_error(y_tr_fold, model.predict(X_tr_fold)))
        fold_val_mses.append(mean_squared_error(y_va_fold, model.predict(X_va_fold)))

    results.append({
        "nouts": nouts,
        "hidden_act": hidden_act_name,
        "lr": lr,
        "lr_decay": lr_decay,
        "CV_Val_MSE": np.mean(fold_val_mses),
        "CV_Train_MSE": np.mean(fold_train_mses)
    })

results_df = pd.DataFrame(results).sort_values("CV_Val_MSE").reset_index(drop=True)
print("\n=== Top 5 Scratch MLP Configurations (5-Fold CV) ===")
print(results_df.head(5).to_string(index=False))

# ==========================================
# FINAL MODEL REFIT (100% OF TRAIN SET)
# ==========================================
best_cfg = results_df.loc[0]
best_params = {
    "nouts": list(best_cfg["nouts"]),
    "hidden_act": best_cfg["hidden_act"],
    "lr": float(best_cfg["lr"]),
    "lr_decay": float(best_cfg["lr_decay"]),
}
print(f"\nBest Scratch MLP Params: {best_params}")

final_scaler = StandardScaler()
X_train_scaled = final_scaler.fit_transform(X_train)

np.random.seed(42)
best_scratch_model = MLP(
    nin=3,
    nouts=best_params["nouts"],
    hidden_act=ACT_MAP[best_params["hidden_act"]],
    out_act=Linear
)
scratch_train_history = best_scratch_model.fit(
    X_train_scaled,
    y_train,
    epoch=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=best_params["lr"],
    lr_decay=best_params["lr_decay"],
    shuffle=True,
    return_loss=True
)

# ==========================================
# EVALUATION ON UNTOUCHED TEST SET
# ==========================================
X_test_scaled = final_scaler.transform(X_test)
test_preds = best_scratch_model.predict(X_test_scaled)

test_metrics = {
    "test_mse": float(mean_squared_error(y_test, test_preds)),
    "test_rmse": float(root_mean_squared_error(y_test, test_preds)),
    "test_mae": float(mean_absolute_error(y_test, test_preds)),
    "test_r2": float(r2_score(y_test, test_preds)),
}

print("\n=== Final Untouched Test Set Performance (Scratch MLP) ===")
print(f"Test MSE:  {test_metrics['test_mse']:.4f}")
print(f"Test RMSE: {test_metrics['test_rmse']:.4f}")
print(f"Test MAE:  {test_metrics['test_mae']:.4f}")
print(f"Test R2:   {test_metrics['test_r2']:.4f}")

# ==========================================
# SAVE COMPRESSED ARTIFACT (CONSISTENT FORMAT)
# ==========================================
artifact = {
    "model": best_scratch_model,
    "scaler": final_scaler,
    "best_params": best_params,
    "cv_results": results_df,
    "test_metrics": test_metrics,
    "feature_cols": FEATURE_COLS,
    "target_col": TARGET_COL,
    "train_history": scratch_train_history,
}

joblib.dump(artifact, MODEL_PATH, compress=3)
print(f"\nSaved compressed Scratch MLP model & CV results to '{MODEL_PATH}'")
