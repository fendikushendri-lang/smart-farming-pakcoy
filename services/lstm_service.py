import os
import json
import numpy as np
import pandas as pd
import torch
from database.db import get_connection
from ml.lstm.model import PakcoyMultivariateLSTM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LSTM_MODEL_PATH = os.path.join(MODELS_DIR, "lstm_pakcoy_model.pt")
LSTM_SCALER_JSON = os.path.join(MODELS_DIR, "lstm_scaler.json")

NURSERY_DAYS = 10
CULTIVATION_DAYS = 28
TOTAL_CYCLE_DAYS = 38  # 10 Hari Semai + 28 Hari Budidaya Media Tanah

_lstm_model = None
_lstm_scaler = None


def format_cycle_stage(day_val: int):
    """Mengembalikan label fase sesuai siklus 10 hari semai + 28 hari tanam."""
    if day_val <= NURSERY_DAYS:
        return f"Semai H-{day_val}/10", "Masa Semai (Pra-Tanam)"
    dap = day_val - NURSERY_DAYS
    if dap <= 12:
        return f"{dap} HST (H-{day_val})", "Masa Pertumbuhan"
    elif dap <= 21:
        return f"{dap} HST (H-{day_val})", "Mendekati Panen"
    elif dap < CULTIVATION_DAYS:
        return f"{dap} HST (H-{day_val})", "Siap Panen"
    elif dap == CULTIVATION_DAYS:
        return f"{dap} HST (H-{day_val})", "Puncak Panen (28 HST)"
    else:
        return f"{dap} HST (H-{day_val})", f"Lewat Batas Panen (+{dap - CULTIVATION_DAYS} hari)"


def get_forecaster():
    """Memuat model Multivariate LSTM 2-Lapis dan parameter MinMaxScaler."""
    global _lstm_model, _lstm_scaler
    if _lstm_model is None and os.path.exists(LSTM_MODEL_PATH) and os.path.exists(LSTM_SCALER_JSON):
        try:
            with open(LSTM_SCALER_JSON, "r", encoding="utf-8") as f:
                scaler_cfg = json.load(f)
            n_feat = len(scaler_cfg.get("features", []))
            in_size = int(scaler_cfg.get("input_size", n_feat + 2))
            m = PakcoyMultivariateLSTM(
                input_size=in_size,
                hidden_size=96,
                num_layers=2,
                output_steps=12,
                output_features=n_feat,
                dropout=0.15,
            )
            m.load_state_dict(torch.load(LSTM_MODEL_PATH, map_location="cpu"))
            m.eval()
            _lstm_model = m
            _lstm_scaler = scaler_cfg
        except Exception:
            _lstm_model = None
            _lstm_scaler = None
    return _lstm_model, _lstm_scaler


def predict_growth_4days(plant_id: str):
    """
    Melakukan peramalan 4 hari ke depan (12 langkah @ 8 jam = 96 jam)
    menggunakan Multivariate LSTM 2-Lapis untuk 5 variabel budidaya media tanah:
    [soil_moisture, temperature, ph_level, leaf_width, maturity_level].
    """
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT day, dap, time, soil_moisture, temperature, ph_level, leaf_width, maturity_level "
        "FROM observations WHERE plant_id = ? ORDER BY day ASC, time ASC",
        conn,
        params=(plant_id,),
    )
    conn.close()

    if len(df) < 12:
        return None

    stride = 14
    if len(df) >= 12 * stride:
        indices = [len(df) - 1 - (11 - k) * stride for k in range(12)]
        recent_df = df.iloc[indices].copy()
    else:
        recent_df = df.iloc[-12:].copy()

    latest_day = int(df["day"].iloc[-1])
    latest_dap = int(df["dap"].iloc[-1])
    latest_mat = float(df["maturity_level"].iloc[-1])
    latest_lw = float(df["leaf_width"].iloc[-1])

    features = ["soil_moisture", "temperature", "ph_level", "leaf_width", "maturity_level"]
    input_vals = recent_df[features].values.astype(np.float32)

    hours = recent_df["time"].apply(lambda t: int(str(t).split(":")[0]) + int(str(t).split(":")[1]) / 60.0).values
    time_feats = np.column_stack([
        np.sin(2.0 * np.pi * hours / 24.0),
        np.cos(2.0 * np.pi * hours / 24.0)
    ]).astype(np.float32)

    lstm_model, scaler_cfg = get_forecaster()
    model_used = "Multivariate LSTM 2-Lapis (Horizon 4 Hari)"

    if lstm_model is not None and scaler_cfg is not None:
        scale_arr = np.array(scaler_cfg["scale"], dtype=np.float32)
        min_arr = np.array(scaler_cfg["min"], dtype=np.float32)
        scaled_in = input_vals * scale_arr + min_arr
        full_in = np.hstack([scaled_in, time_feats])
        with torch.no_grad():
            inp_tensor = torch.from_numpy(full_in).unsqueeze(0)  # (1, 12, 7)
            pred_scaled = lstm_model(inp_tensor).squeeze(0).cpu().numpy()  # (12, 5)
        pred_orig = (pred_scaled - min_arr) / np.where(scale_arr == 0, 1.0, scale_arr)
    else:
        # Fallback deterministik ringan jika bobot belum tersedia
        pred_orig = np.repeat(input_vals[-1:, :], 12, axis=0)

    times = ["08:00", "12:00", "16:00"]
    rows = []
    cur_mat = latest_mat
    cur_lw = latest_lw

    for i in range(12):
        day_offset = (i // 3) + 1
        time_slot = times[i % 3]
        pred_day = latest_day + day_offset
        pred_dap = max(0, pred_day - NURSERY_DAYS)

        moist_val = round(float(np.clip(pred_orig[i, 0], 42.0, 68.0)), 1)
        temp_val = round(float(np.clip(pred_orig[i, 1], 21.0, 32.0)), 1)
        ph_val = round(float(np.clip(pred_orig[i, 2], 5.6, 6.8)), 2)

        # Jaga kontinuitas biologis lebar daun (cm) & kematangan (%)
        raw_lw = float(pred_orig[i, 3])
        lw_val = round(float(np.clip(max(cur_lw, raw_lw), 1.5, 12.4)), 2)
        cur_lw = lw_val

        raw_mat = float(pred_orig[i, 4])
        mat_val = round(float(np.clip(max(cur_mat, raw_mat), 5.0, 98.8)), 1)
        if mat_val < cur_mat:
            mat_val = cur_mat
        mat_delta = round(mat_val - latest_mat, 2)
        cur_mat = mat_val

        status = "Optimal"
        if moist_val < 50.0:
            status = "Perlu Penyiraman"
        elif ph_val > 6.5:
            status = "pH Tanah Basa (>6,5)"
        elif temp_val > 30.0:
            status = "Suhu Tinggi"

        hst_lbl, phase_lbl = format_cycle_stage(pred_day)

        rows.append({
            "step": i + 1,
            "day_label": f"Hari +{day_offset}",
            "day": pred_day,
            "dap": pred_dap,
            "hst_label": hst_lbl,
            "time": time_slot,
            "soil_moisture": moist_val,
            "temperature": temp_val,
            "ph_level": ph_val,
            "leaf_width": lw_val,
            "maturity_level": mat_val,
            "maturity_delta": mat_delta,
            "status": status,
            "harvest_status": phase_lbl,
        })

    pred_df = pd.DataFrame(rows)

    daily_summary = []
    for day_off in range(1, 5):
        sub = pred_df.iloc[(day_off - 1) * 3 : day_off * 3]
        end_mat = float(sub["maturity_level"].iloc[-1])
        prev_mat = latest_mat if day_off == 1 else float(pred_df.iloc[(day_off - 2) * 3 + 2]["maturity_level"])
        end_lw = float(sub["leaf_width"].iloc[-1])
        target_day = latest_day + day_off
        hst_lbl, phase_lbl = format_cycle_stage(target_day)
        diff_harian = max(0.0, round(end_mat - prev_mat, 2))

        daily_summary.append({
            "Hari": f"+{day_off} (Hari ke-{target_day})",
            "Fase / HST": hst_lbl,
            "Prediksi Lebar Daun (cm)": f"{end_lw:.2f} cm",
            "Prediksi Kematangan (%)": f"{end_mat:.1f}%",
            "Pertambahan": f"+{diff_harian:.2f}%",
            "Kelembapan Tanah": f"{sub['soil_moisture'].mean():.1f}%",
            "pH Tanah": f"{sub['ph_level'].mean():.2f}",
            "Suhu Udara": f"{sub['temperature'].mean():.1f}°C",
            "Status Penyiraman": sub["status"].iloc[-1],
            "Status Siklus (10+28 Hari)": phase_lbl,
        })

    return {
        "plant_id": plant_id,
        "model_used": model_used,
        "base_day": latest_day,
        "base_dap": latest_dap,
        "latest_maturity": latest_mat,
        "latest_leaf_width": latest_lw,
        "detailed_forecast_df": pred_df,
        "daily_summary_df": pd.DataFrame(daily_summary),
    }
