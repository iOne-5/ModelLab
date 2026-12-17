import itertools
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

import sys
sys.path.append('../..')
from data import load

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")  # CPU is fastest for small tabular MLPs

# ==========================================
# CONFIGURATION & DATA LOADING
# ==========================================
FEATURE_COLS = ["speed_rpm", "power_w", "delta_p"]
TARGET_COL = "flow_m3_h"
MODEL_PATH = "artifacts/case_1_pytorch_mlp.joblib"
EPOCHS = 200
BATCH_SIZE = 32  # Shared across CV and final refit

def prepare_data(split):
    df = load(case=1, split=split)
    df["delta_p"] = df["outlet_pressure_bar"] - df["inlet_pressure_bar"]
    return (
        df[FEATURE_COLS].to_numpy(dtype=np.float32),
        df[TARGET_COL].to_numpy(dtype=np.float32)
    )

X_train, y_train = prepare_data("train")
X_test, y_test = prepare_data("test")

# ==========================================
# PYTORCH MODEL BUILDER (RELU, SIGMOID, TANH)
# ==========================================
ACT_MAP = {
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}

def build_torch_mlp(hidden_layers=(32, 32), activation="relu"):
    if activation not in ACT_MAP:
        raise ValueError(f"Unsupported activation '{activation}'. Choose from {list(ACT_MAP.keys())}.")

    act_cls = ACT_MAP[activation]
    layers = []
    in_dim = 3

    for out_dim in hidden_layers:
        linear = nn.Linear(in_dim, out_dim)
        if activation == "relu":
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
        else:
            nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)

        layers.append(linear)
        layers.append(act_cls())
        in_dim = out_dim

    out_layer = nn.Linear(in_dim, 1)
    nn.init.xavier_normal_(out_layer.weight)
    nn.init.zeros_(out_layer.bias)
    layers.append(out_layer)

    return nn.Sequential(*layers).to(device)

def train_torch_model(model, X_tr, y_tr, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=0.01):
    dataset = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr).unsqueeze(1))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0)

    train_loss_history = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            preds = model(batch_X)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_X.size(0)
        train_loss_history.append(epoch_loss / len(dataset))

    return train_loss_history

def predict_torch(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X)).squeeze(1).numpy()

# ==========================================
# 5-FOLD CV & HYPERPARAMETER GRID SEARCH
# ==========================================
param_grid = {
    "hidden_layers": [(8, 8), (16, 16), (32, 16), (32, 32)],
    "activation": ["relu", "sigmoid", "tanh"],
    "lr": [0.001, 0.005, 0.01],
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)
grid_combos = list(itertools.product(
    param_grid["hidden_layers"],
    param_grid["activation"],
    param_grid["lr"]
))

results = []
print(f"Running 5-Fold Cross-Validation across {len(grid_combos)} PyTorch configurations...\n")

for hidden_layers, activation, lr in grid_combos:
    fold_metrics = {
        "train_mse": [], "val_mse": [],
        "train_rmse": [], "val_rmse": [],
        "train_mae": [], "val_mae": [],
        "train_r2": [], "val_r2": [],
    }

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train)):
        scaler = StandardScaler()
        X_tr_fold = scaler.fit_transform(X_train[train_idx])
        X_va_fold = scaler.transform(X_train[val_idx])
        y_tr_fold, y_va_fold = y_train[train_idx], y_train[val_idx]

        torch.manual_seed(42 + fold_idx)
        model = build_torch_mlp(hidden_layers=hidden_layers, activation=activation)
        train_torch_model(model, X_tr_fold, y_tr_fold, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=lr)

        tr_preds = predict_torch(model, X_tr_fold)
        va_preds = predict_torch(model, X_va_fold)

        fold_metrics["train_mse"].append(mean_squared_error(y_tr_fold, tr_preds))
        fold_metrics["val_mse"].append(mean_squared_error(y_va_fold, va_preds))
        fold_metrics["train_rmse"].append(root_mean_squared_error(y_tr_fold, tr_preds))
        fold_metrics["val_rmse"].append(root_mean_squared_error(y_va_fold, va_preds))
        fold_metrics["train_mae"].append(mean_absolute_error(y_tr_fold, tr_preds))
        fold_metrics["val_mae"].append(mean_absolute_error(y_va_fold, va_preds))
        fold_metrics["train_r2"].append(r2_score(y_tr_fold, tr_preds))
        fold_metrics["val_r2"].append(r2_score(y_va_fold, va_preds))

    results.append({
        "hidden_layers": hidden_layers,
        "activation": activation,
        "lr": lr,
        "CV_Train_MSE": np.mean(fold_metrics["train_mse"]),
        "CV_Val_MSE": np.mean(fold_metrics["val_mse"]),
        "CV_Train_RMSE": np.mean(fold_metrics["train_rmse"]),
        "CV_Val_RMSE": np.mean(fold_metrics["val_rmse"]),
        "CV_Train_MAE": np.mean(fold_metrics["train_mae"]),
        "CV_Val_MAE": np.mean(fold_metrics["val_mae"]),
        "CV_Train_R2": np.mean(fold_metrics["train_r2"]),
        "CV_Val_R2": np.mean(fold_metrics["val_r2"]),
    })

results_df = pd.DataFrame(results).sort_values("CV_Val_MSE").reset_index(drop=True)
print("=== Top 5 PyTorch MLP Configurations (5-Fold CV) ===")
print(results_df[["hidden_layers", "activation", "lr", "CV_Train_MSE", "CV_Val_MSE", "CV_Val_RMSE", "CV_Val_R2"]].head(5).to_string(index=False))

best_cfg = results_df.loc[0]
best_params = {
    "hidden_layers": tuple(best_cfg["hidden_layers"]),
    "activation": best_cfg["activation"],
    "lr": float(best_cfg["lr"]),
}

print("\nBest Params:", best_params)
print(f"Train MSE:  {best_cfg['CV_Train_MSE']:.4f} | Val MSE:  {best_cfg['CV_Val_MSE']:.4f}")
print(f"Train RMSE: {best_cfg['CV_Train_RMSE']:.4f} | Val RMSE: {best_cfg['CV_Val_RMSE']:.4f}")
print(f"Train MAE:  {best_cfg['CV_Train_MAE']:.4f} | Val MAE:  {best_cfg['CV_Val_MAE']:.4f}")
print(f"Train R2:   {best_cfg['CV_Train_R2']:.4f} | Val R2:   {best_cfg['CV_Val_R2']:.4f}")

# ==========================================
# REFIT WINNING CONFIG
# ==========================================
final_scaler = StandardScaler()
X_train_scaled = final_scaler.fit_transform(X_train)

torch.manual_seed(42)
best_pt_model = build_torch_mlp(
    hidden_layers=best_params["hidden_layers"],
    activation=best_params["activation"]
)
pt_train_history = train_torch_model(
    best_pt_model,
    X_train_scaled,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=best_params["lr"]
)

# ==========================================
# FINAL UNTOUCHED TEST SET EVALUATION
# ==========================================
X_test_scaled = final_scaler.transform(X_test)
test_preds = predict_torch(best_pt_model, X_test_scaled)

test_metrics = {
    "test_mse": float(mean_squared_error(y_test, test_preds)),
    "test_rmse": float(root_mean_squared_error(y_test, test_preds)),
    "test_mae": float(mean_absolute_error(y_test, test_preds)),
    "test_r2": float(r2_score(y_test, test_preds)),
}

print("\n=== Final Untouched Test Set Performance (PyTorch MLP) ===")
print(f"Test MSE:  {test_metrics['test_mse']:.4f}")
print(f"Test RMSE: {test_metrics['test_rmse']:.4f}")
print(f"Test MAE:  {test_metrics['test_mae']:.4f}")
print(f"Test R2:   {test_metrics['test_r2']:.4f}")

# ==========================================
# SAVE COMPRESSED ARTIFACT (CONSISTENT FORMAT)
# ==========================================
cpu_state_dict = {k: v.cpu() for k, v in best_pt_model.state_dict().items()}

artifact = {
    "state_dict": cpu_state_dict,
    "scaler": final_scaler,
    "best_params": best_params,
    "cv_results": results_df,
    "test_metrics": test_metrics,
    "feature_cols": FEATURE_COLS,
    "target_col": TARGET_COL,
    "train_history": pt_train_history,
}

joblib.dump(artifact, MODEL_PATH, compress=3)
print(f"\nSaved compressed PyTorch MLP model & CV results to '{MODEL_PATH}'")
