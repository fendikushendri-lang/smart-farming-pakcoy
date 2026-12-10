import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.lstm.model import PakcoyMultivariateLSTM

# 1.600 observasi / 38 hari -> 34.2 menit per observasi.
# Stride 14 observasi = ~8 jam -> 12 langkah = 96 jam = TEPAT 4 HARI KE DEPAN.
STEP_STRIDE = 14
SEQ_LEN = 12
HORIZON = 12
FEATURES = ["soil_moisture", "temperature", "ph_level", "leaf_width", "maturity_level"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_time_features(df: pd.DataFrame):
    hours = df["time"].apply(lambda t: int(str(t).split(":")[0]) + int(str(t).split(":")[1]) / 60.0).values
    sin_h = np.sin(2.0 * np.pi * hours / 24.0)
    cos_h = np.cos(2.0 * np.pi * hours / 24.0)
    return np.column_stack([sin_h, cos_h]).astype(np.float32)


def build_4day_windows(scaled_targets, time_feats, stride=STEP_STRIDE, seq_len=SEQ_LEN, horizon=HORIZON):
    X, Y = [], []
    full_in = np.hstack([scaled_targets, time_feats])
    max_start = len(scaled_targets) - (seq_len + horizon - 1) * stride
    for s in range(max_start):
        in_idx = [s + k * stride for k in range(seq_len)]
        out_idx = [s + (seq_len + k) * stride for k in range(horizon)]
        X.append(full_in[in_idx])
        Y.append(scaled_targets[out_idx])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


def train_lstm():
    set_seed(42)
    DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "timeseries_clean.csv")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    n_features = len(FEATURES)

    # Pemisahan kronologis: 70% awal (Hari 1-27) untuk latih, 30% akhir (Hari 28-38) untuk uji
    split_row = int(len(df) * 0.70)
    train_df = df.iloc[:split_row].copy()

    scaler = MinMaxScaler()
    scaler.fit(train_df[FEATURES].values)
    all_scaled = scaler.transform(df[FEATURES].values)
    time_feats = add_time_features(df)

    scaler_params = {
        "features": FEATURES,
        "input_size": n_features + 2,
        "stride": STEP_STRIDE,
        "seq_len": SEQ_LEN,
        "horizon": HORIZON,
        "horizon_days": 4,
        "min": scaler.min_.tolist(),
        "scale": scaler.scale_.tolist(),
        "data_min": scaler.data_min_.tolist(),
        "data_max": scaler.data_max_.tolist()
    }
    with open(os.path.join(MODELS_DIR, "lstm_scaler.json"), "w", encoding="utf-8") as f:
        json.dump(scaler_params, f, indent=2)

    X_all, Y_all = build_4day_windows(all_scaled, time_feats)
    win_split = int(len(X_all) * 0.72)
    X_train, Y_train = X_all[:win_split], Y_all[:win_split]
    X_test, Y_test = X_all[win_split:], Y_all[win_split:]

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)), batch_size=32, shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(Y_test)), batch_size=32, shuffle=False)

    print(f"LSTM 4-Day Horizon Data: Train={len(X_train)} windows | Test={len(X_test)} windows")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PakcoyMultivariateLSTM(
        input_size=n_features + 2,
        hidden_size=96,
        num_layers=2,
        output_steps=HORIZON,
        output_features=n_features,
        dropout=0.15
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    epochs = 90
    best_loss = float("inf")
    best_model_path = os.path.join(MODELS_DIR, "lstm_pakcoy_model.pt")
    history = {"train_loss": [], "val_loss": []}

    print("=== MELATIH MODEL MULTIVARIATE LSTM (HORIZON 4 HARI KE DEPAN) ===")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        train_loss /= len(X_train)

        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                loss = criterion(pred, by)
                test_loss += loss.item() * len(bx)
        test_loss /= len(X_test)

        scheduler.step(test_loss)
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(test_loss, 6))

        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), best_model_path)

        if epoch % 30 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs}] - Train MSE: {train_loss:.6f} | Test MSE: {test_loss:.6f}")

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        test_preds = model(torch.from_numpy(X_test).to(device)).cpu().numpy()

    preds_orig = scaler.inverse_transform(test_preds.reshape(-1, n_features))
    y_orig = scaler.inverse_transform(Y_test.reshape(-1, n_features))

    feature_metrics = {}
    for idx, feat in enumerate(FEATURES):
        y_true = y_orig[:, idx]
        y_pred = preds_orig[:, idx]
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        feature_metrics[feat] = {
            "MAE": round(float(mae), 4),
            "MSE": round(float(mse), 4),
            "RMSE": round(float(rmse), 4),
            "R2": round(float(r2), 4)
        }
        print(f"Metric [{feat:15s}]: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")

    overall_metrics = {
        "version": "3.0.0",
        "model_type": "Multivariate LSTM 2-Lapis (Horizon 4 Hari ke Depan — Media Tanah)",
        "input_features": FEATURES,
        "input_timesteps": SEQ_LEN,
        "forecast_horizon_timesteps": HORIZON,
        "forecast_horizon_days": 4,
        "forecast_horizon_hours": 96.0,
        "test_windows": int(len(X_test)),
        "best_test_loss_mse": round(float(best_loss), 6),
        "feature_metrics": feature_metrics,
        "history": history
    }

    with open(os.path.join(MODELS_DIR, "lstm_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(overall_metrics, f, indent=2)

    print(f"Model LSTM tersimpan di: {best_model_path}")


if __name__ == "__main__":
    train_lstm()
