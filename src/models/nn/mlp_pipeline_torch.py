import os
import itertools
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, root_mean_squared_error, r2_score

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
        # He init for ReLU; Xavier normal for Sigmoid and Tanh
        if activation == "relu":
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
        else:
            nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)

        layers.append(linear)
        layers.append(act_cls())
        in_dim = out_dim

    # Final linear output neuron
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
    fold_val_mses = []
    fold_train_mses = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train)):
        # Leak-free scaling inside each fold
        scaler = StandardScaler()
        X_tr_fold = scaler.fit_transform(X_train[train_idx])
        X_va_fold = scaler.transform(X_train[val_idx])
        y_tr_fold, y_va_fold = y_train[train_idx], y_train[val_idx]

        torch.manual_seed(42 + fold_idx)
        model = build_torch_mlp(hidden_layers=hidden_layers, activation=activation)
        train_torch_model(model, X_tr_fold, y_tr_fold, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=lr)

        fold_train_mses.append(mean_squared_error(y_tr_fold, predict_torch(model, X_tr_fold)))
        fold_val_mses.append(mean_squared_error(y_va_fold, predict_torch(model, X_va_fold)))

    results.append({
        "hidden_layers": hidden_layers,
        "activation": activation,
        "lr": lr,
        "CV_Val_MSE": np.mean(fold_val_mses),
        "CV_Train_MSE": np.mean(fold_train_mses)
    })

results_df = pd.DataFrame(results).sort_values("CV_Val_MSE").reset_index(drop=True)
print("=== Top 5 PyTorch MLP Configurations (5-Fold CV) ===")
print(results_df.head(5).to_string(index=False))

# ==========================================
# REFIT WINNING CONFIG
# ==========================================
best_cfg = results_df.loc[0]
best_params = {
    "hidden_layers": tuple(best_cfg["hidden_layers"]),
    "activation": best_cfg["activation"],
    "lr": float(best_cfg["lr"]),
}
print(f"\nBest PyTorch Params: {best_params}")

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
# SAVE MODEL + PARAMETERS (.JOBLIB)
# ==========================================
os.makedirs("artifacts", exist_ok=True)
artifact_path = "artifacts/case_1_pytorch_mlp.joblib"

pt_artifact = {
    "model_name": "PyTorch MLP",
    "scaler": final_scaler,
    "best_params": best_params,
    "cv_val_mse": float(best_cfg["CV_Val_MSE"]),
    "train_history": pt_train_history,
    "state_dict": best_pt_model.state_dict()
}
joblib.dump(pt_artifact, artifact_path)
print(f"Saved PyTorch MLP artifact to: {artifact_path}")

# ==========================================
# FINAL UNTOUCHED TEST SET EVALUATION
# ==========================================
loaded = joblib.load(artifact_path)
eval_model = build_torch_mlp(
    hidden_layers=loaded["best_params"]["hidden_layers"],
    activation=loaded["best_params"]["activation"]
)
eval_model.load_state_dict(loaded["state_dict"])

X_test_scaled = loaded["scaler"].transform(X_test)
test_preds = predict_torch(eval_model, X_test_scaled)

print("\n=== Final Untouched Test Set Performance (PyTorch) ===")
print(f"Test MSE:  {mean_squared_error(y_test, test_preds):.4f}")
print(f"Test RMSE: {root_mean_squared_error(y_test, test_preds):.4f}")
print(f"Test R2:   {r2_score(y_test, test_preds):.4f}")
