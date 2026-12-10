import os
import sys
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.lstm.model import PakcoyMultivariateLSTM
from ml.cnn.model import PakcoyCNN
from ml.lstm.train import STEP_STRIDE, SEQ_LEN, HORIZON, FEATURES, add_time_features, build_4day_windows

RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATA_DIR = os.path.join(BASE_DIR, "data")
IMG_1600_DIR = os.path.join(DATA_DIR, "images_1600")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "font.family": "sans-serif",
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12.5
})


def compute_cm_stats(cm, classes):
    per_class = {}
    for idx, cname in enumerate(classes):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        support = int(cm[idx, :].sum())
        prec_c = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec_c = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1_c = float(2 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
        per_class[cname] = {
            "precision": round(prec_c, 4),
            "recall": round(rec_c, 4),
            "f1_score": round(f1_c, 4),
            "support": support
        }
    return {
        "accuracy": round(float(np.trace(cm) / np.sum(cm)), 4),
        "macro_precision": round(float(np.mean([m["precision"] for m in per_class.values()])), 4),
        "macro_recall": round(float(np.mean([m["recall"] for m in per_class.values()])), 4),
        "macro_f1": round(float(np.mean([m["f1_score"] for m in per_class.values()])), 4),
        "per_class": per_class
    }


def save_confusion_matrix_plot(cm_cnn, classes=None):
    if classes is None:
        classes = ["Masa_Pertumbuhan", "Mendekati_Panen", "Siap_Panen"]
    fig, ax = plt.subplots(figsize=(7.4, 5.6), dpi=300)
    display_labels = ["Masa\nPertumbuhan\n(Fase 1)", "Mendekati\nPanen\n(Fase 2)", "Siap\nPanen\n(Fase 3)"]
    cax = ax.imshow(cm_cnn, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = fig.colorbar(cax, fraction=0.046, pad=0.04)
    cbar.set_label("Jumlah Citra", fontsize=10.5, weight="bold")
    for i in range(len(classes)):
        r_sum = cm_cnn[i].sum()
        for j in range(len(classes)):
            val = cm_cnn[i, j]
            pct = (val / r_sum * 100) if r_sum > 0 else 0
            pct_str = f"{pct:.1f}".replace(".", ",")
            color = "white" if val > cm_cnn.max() / 2 else "black"
            ax.text(j, i, f"{val}\n({pct_str}%)", ha="center", va="center", color=color, fontsize=11, weight="bold")
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(display_labels, fontsize=9.5)
    ax.set_yticklabels(display_labels, fontsize=9.5)
    ax.set_title("Matriks Konfusi: Model CNN Klasifikasi Lebar & Warna Daun\n(Validasi Silang Terstratifikasi 5-Lipat pada 1.600 Citra)", fontsize=11.2, weight="bold", pad=12)
    ax.set_xlabel("Fase Pertumbuhan Prediksi", fontsize=10.5, weight="bold", labelpad=8)
    ax.set_ylabel("Fase Pertumbuhan Aktual", fontsize=10.5, weight="bold", labelpad=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close()


# ==============================================================================
# 1. EVALUASI CNN (LEBAR DAUN CM & WARNA DAUN) vs REGRESI LOGISTIK WARNA (1.600 CITRA)
# ==============================================================================
def evaluate_image_classifier():
    print("\n" + "=" * 70)
    print("1. EVALUASI: MODEL CNN (LEBAR & WARNA DAUN) vs ACUAN WARNA (1.600 CITRA)")
    print("=" * 70)

    classes = ["Masa_Pertumbuhan", "Mendekati_Panen", "Siap_Panen"]
    class_to_idx = {c: i for i, c in enumerate(classes)}

    meta_path = os.path.join(IMG_1600_DIR, "metadata.csv")
    df_meta = pd.read_csv(meta_path)

    X_cnn_list, X_color_list, y_list, y_w_list, y_col_list = [], [], [], [], []
    for _, row in df_meta.iterrows():
        fpath = os.path.join(IMG_1600_DIR, row["filename"])
        arr96 = np.array(Image.open(fpath).convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0
        arr96_norm = (arr96 - 0.5) / 0.5
        X_cnn_list.append(np.transpose(arr96_norm, (2, 0, 1)))
        # Pembanding sederhana: statistik warna rata-rata RGB + HSV (6 fitur)
        X_color_list.append([
            float(row["mean_r"]), float(row["mean_g"]), float(row["mean_b"]),
            float(row["mean_h"]), float(row["mean_s"]), float(row["mean_v"])
        ])
        y_list.append(class_to_idx[row["class"]])
        y_w_list.append(float(row["leaf_width_cm"]))
        y_col_list.append(float(row["leaf_color_exg"]))

    X_cnn = np.array(X_cnn_list, dtype=np.float32)
    X_color = np.array(X_color_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    y_w = np.array(y_w_list, dtype=np.float32)
    y_col = np.array(y_col_list, dtype=np.float32)

    class_counts = {c: int(np.sum(y == class_to_idx[c])) for c in classes}
    print(f"Dataset Citra Simetris: {len(y)} citra | Distribusi: {class_counts}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cnn_accs, cnn_precs, cnn_recs, cnn_f1s, cnn_w_maes = [], [], [], [], []
    lr_accs, lr_precs, lr_recs, lr_f1s = [], [], [], []
    cnn_oof = np.zeros(len(y), dtype=int)
    lr_oof = np.zeros(len(y), dtype=int)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_cnn, y), 1):
        random.seed(42 + fold)
        np.random.seed(42 + fold)
        torch.manual_seed(42 + fold)

        cnn_m = PakcoyCNN(num_classes=len(classes)).to(device)
        optimizer = optim.AdamW(cnn_m.parameters(), lr=2e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)
        ce = nn.CrossEntropyLoss()
        mse = nn.MSELoss()

        loader_tr = DataLoader(
            TensorDataset(
                torch.from_numpy(X_cnn[tr_idx]),
                torch.from_numpy(y[tr_idx]),
                torch.from_numpy(y_w[tr_idx]),
                torch.from_numpy(y_col[tr_idx]),
            ),
            batch_size=64, shuffle=True
        )

        cnn_m.train()
        for _ in range(12):
            for bx, by_c, by_w, by_col in loader_tr:
                bx, by_c, by_w, by_col = bx.to(device), by_c.to(device), by_w.to(device), by_col.to(device)
                if random.random() > 0.5:
                    bx = torch.flip(bx, dims=[3])
                optimizer.zero_grad()
                logits, pw, pcol = cnn_m.forward_with_traits(bx)
                loss = ce(logits, by_c) + 0.15 * mse(pw, by_w) + 0.5 * mse(pcol, by_col)
                loss.backward()
                optimizer.step()
            scheduler.step()

        cnn_m.eval()
        with torch.no_grad():
            va_logits, va_pw, _ = cnn_m.forward_with_traits(torch.from_numpy(X_cnn[va_idx]).to(device))
            c_preds = torch.argmax(va_logits, dim=1).cpu().numpy()
            w_mae = float(mean_absolute_error(y_w[va_idx], va_pw.cpu().numpy()))

        cnn_oof[va_idx] = c_preds
        cnn_accs.append(accuracy_score(y[va_idx], c_preds))
        cnn_precs.append(precision_score(y[va_idx], c_preds, average="macro", zero_division=0))
        cnn_recs.append(recall_score(y[va_idx], c_preds, average="macro", zero_division=0))
        cnn_f1s.append(f1_score(y[va_idx], c_preds, average="macro", zero_division=0))
        cnn_w_maes.append(w_mae)

        # Pembanding sederhana: Regresi Logistik Warna RGB/HSV
        sc = StandardScaler()
        lr = LogisticRegression(max_iter=500, random_state=42)
        lr.fit(sc.fit_transform(X_color[tr_idx]), y[tr_idx])
        l_preds = lr.predict(sc.transform(X_color[va_idx]))
        lr_oof[va_idx] = l_preds
        lr_accs.append(accuracy_score(y[va_idx], l_preds))
        lr_precs.append(precision_score(y[va_idx], l_preds, average="macro", zero_division=0))
        lr_recs.append(recall_score(y[va_idx], l_preds, average="macro", zero_division=0))
        lr_f1s.append(f1_score(y[va_idx], l_preds, average="macro", zero_division=0))

        print(f"  Fold {fold}: CNN Acc={cnn_accs[-1]*100:.2f}% (MAE Lebar Daun={w_mae:.2f} cm) | Acuan Warna={lr_accs[-1]*100:.2f}%")

    cm_cnn = confusion_matrix(y, cnn_oof)
    cm_lr = confusion_matrix(y, lr_oof)
    save_confusion_matrix_plot(cm_cnn, classes)

    print(f"\nModel CNN 5-Fold Mean Accuracy   : {np.mean(cnn_accs)*100:.2f}% +/- {np.std(cnn_accs)*100:.2f}% (MAE Lebar Daun={np.mean(cnn_w_maes):.2f} cm)")
    print(f"Acuan Regresi Warna 5-Fold Mean  : {np.mean(lr_accs)*100:.2f}% +/- {np.std(lr_accs)*100:.2f}%")

    return {
        "class_counts": class_counts,
        "total_samples": int(len(y)),
        "cnn_pakcoycnn": {
            "fold_averaged": {
                "accuracy": round(float(np.mean(cnn_accs)), 4),
                "accuracy_std": round(float(np.std(cnn_accs)), 4),
                "macro_precision": round(float(np.mean(cnn_precs)), 4),
                "macro_precision_std": round(float(np.std(cnn_precs)), 4),
                "macro_recall": round(float(np.mean(cnn_recs)), 4),
                "macro_recall_std": round(float(np.std(cnn_recs)), 4),
                "macro_f1": round(float(np.mean(cnn_f1s)), 4),
                "macro_f1_std": round(float(np.std(cnn_f1s)), 4),
                "leaf_width_mae_cm": round(float(np.mean(cnn_w_maes)), 3)
            },
            "pooled_from_confusion_matrix": compute_cm_stats(cm_cnn, classes),
            "confusion_matrix": cm_cnn.tolist()
        },
        "baseline_color_logistic": {
            "fold_averaged": {
                "accuracy": round(float(np.mean(lr_accs)), 4),
                "accuracy_std": round(float(np.std(lr_accs)), 4),
                "macro_precision": round(float(np.mean(lr_precs)), 4),
                "macro_precision_std": round(float(np.std(lr_precs)), 4),
                "macro_recall": round(float(np.mean(lr_recs)), 4),
                "macro_recall_std": round(float(np.std(lr_recs)), 4),
                "macro_f1": round(float(np.mean(lr_f1s)), 4),
                "macro_f1_std": round(float(np.std(lr_f1s)), 4)
            },
            "pooled_from_confusion_matrix": compute_cm_stats(cm_lr, classes),
            "confusion_matrix": cm_lr.tolist()
        }
    }


# ==============================================================================
# 2. EVALUASI MULTIVARIATE LSTM (HORIZON 4 HARI) vs RIDGE & PERSISTENSI NAIF
# ==============================================================================
def evaluate_timeseries_forecasting():
    print("\n" + "=" * 70)
    print("2. EVALUASI: MULTIVARIATE LSTM (4 HARI KE DEPAN) vs RIDGE & PERSISTENSI")
    print("=" * 70)

    df = pd.read_csv(os.path.join(DATA_DIR, "processed", "timeseries_clean.csv"))
    n_feat = len(FEATURES)

    split_row = int(len(df) * 0.70)
    train_df = df.iloc[:split_row].copy()
    scaler = MinMaxScaler()
    scaler.fit(train_df[FEATURES].values)
    all_scaled = scaler.transform(df[FEATURES].values)
    time_feats = add_time_features(df)

    X_all, Y_all = build_4day_windows(all_scaled, time_feats)
    win_split = int(len(X_all) * 0.72)
    X_train_seq, Y_train_seq = X_all[:win_split], Y_all[:win_split]
    X_test_seq, Y_test_seq = X_all[win_split:], Y_all[win_split:]

    Y_test_orig = scaler.inverse_transform(Y_test_seq.reshape(-1, n_feat)).reshape(-1, HORIZON, n_feat)
    X_test_targets_orig = scaler.inverse_transform(X_test_seq[:, :, :n_feat].reshape(-1, n_feat)).reshape(-1, SEQ_LEN, n_feat)

    # 1. Multivariate LSTM
    lstm_model = PakcoyMultivariateLSTM(
        input_size=n_feat + 2, hidden_size=96, num_layers=2,
        output_steps=HORIZON, output_features=n_feat, dropout=0.15
    )
    lstm_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lstm_pakcoy_model.pt"), map_location="cpu"))
    lstm_model.eval()
    with torch.no_grad():
        lstm_pred_scaled = lstm_model(torch.from_numpy(X_test_seq)).numpy()
    pred_lstm_orig = scaler.inverse_transform(lstm_pred_scaled.reshape(-1, n_feat)).reshape(-1, HORIZON, n_feat)

    # 2. Regresi Ridge
    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(X_train_seq.reshape(len(X_train_seq), -1), Y_train_seq.reshape(len(Y_train_seq), -1))
    ridge_pred_scaled = ridge.predict(X_test_seq.reshape(len(X_test_seq), -1))
    pred_ridge_orig = scaler.inverse_transform(ridge_pred_scaled.reshape(-1, n_feat)).reshape(-1, HORIZON, n_feat)

    # 3. Persistensi Naif
    naive_persistence = np.repeat(X_test_targets_orig[:, -1:, :], HORIZON, axis=1)

    def calc_m(y_true, y_pred):
        return {
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
            "r2": round(float(r2_score(y_true, y_pred)), 4)
        }

    metrics_ts = {
        "timing": {
            "total_cycle_days": 38,
            "nursery_days": 10,
            "cultivation_days": 28,
            "total_observations": int(len(df)),
            "forecast_timesteps": HORIZON,
            "forecast_horizon_days": 4,
            "forecast_horizon_hours": 96.0,
            "test_windows": int(len(X_test_seq))
        }
    }

    for idx, feat in enumerate(FEATURES):
        yt = Y_test_orig[:, :, idx].flatten()
        metrics_ts[feat] = {
            "model_lstm": calc_m(yt, pred_lstm_orig[:, :, idx].flatten()),
            "model_ridge": calc_m(yt, pred_ridge_orig[:, :, idx].flatten()),
            "baseline_naive_persistence": calc_m(yt, naive_persistence[:, :, idx].flatten()),
        }
        print(f"  [{feat:15s}] LSTM: {metrics_ts[feat]['model_lstm']} | Ridge: {metrics_ts[feat]['model_ridge']} | Naive: {metrics_ts[feat]['baseline_naive_persistence']}")

    # Plot 4 Panel Peramalan 4 Hari ke Depan (300 DPI)
    fig, axes = plt.subplots(4, 1, figsize=(9.2, 12.0), dpi=300, sharex=True)
    x_hours = np.arange(1, HORIZON + 1) * 8.0 / 24.0  # 0.33 s.d. 4.00 hari
    sample_idx = min(15, len(Y_test_orig) - 1)

    plot_specs = [
        (0, "Kelembapan Tanah (%)", "(a) Peramalan Kelembapan Media Tanah 4 Hari ke Depan"),
        (1, "Suhu Udara (°C)", "(b) Peramalan Suhu Lingkungan 4 Hari ke Depan"),
        (2, "pH Tanah", "(c) Peramalan pH Media Tanah 4 Hari ke Depan"),
        (3, "Lebar Daun (cm)", "(d) Peramalan Pertumbuhan Lebar Daun Pakcoy 4 Hari ke Depan"),
    ]
    for ax_i, (f_idx, ylabel, title) in enumerate(plot_specs):
        ax = axes[ax_i]
        ax.plot(x_hours, Y_test_orig[sample_idx, :, f_idx], "k-o", label="Data Aktual", linewidth=2.0, markersize=4.5)
        ax.plot(x_hours, pred_lstm_orig[sample_idx, :, f_idx], "b--s", label="Multivariate LSTM", linewidth=2.0, markersize=4.5)
        ax.plot(x_hours, pred_ridge_orig[sample_idx, :, f_idx], color="#059669", linestyle="-.", marker="^", label="Regresi Ridge", linewidth=1.6, markersize=4.5)
        ax.plot(x_hours, naive_persistence[sample_idx, :, f_idx], color="#64748b", linestyle=":", marker="d", label="Persistensi Naif", linewidth=1.5, markersize=4.0)
        ax.set_ylabel(ylabel, fontsize=10, weight="bold")
        ax.set_title(title, fontsize=11, weight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", framealpha=0.95, fontsize=8.0, ncol=2)

    axes[-1].set_xlabel("Horizon Peramalan ke Depan (Hari ke +0,33 s.d. +4,00 / 4 Hari Penuh)", fontsize=10.5, weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "forecast_vs_actual.png"), dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close()

    return metrics_ts


# ==============================================================================
# 3. VERIFIKASI KENDALI PENYIRAMAN OTOMATIS & STABILISASI PH TANAH (38 HARI)
# ==============================================================================
def evaluate_pump_control():
    print("\n" + "=" * 70)
    print("3. VERIFIKASI: PENYIRAMAN OTOMATIS & STABILISASI PH MEDIA TANAH (38 HARI)")
    print("=" * 70)

    df_obs = pd.read_csv(os.path.join(DATA_DIR, "processed", "timeseries_clean.csv"))
    moist_auto = df_obs["soil_moisture"].values
    status_auto = df_obs["pump_status"].values
    ph_auto = df_obs["ph_level"].values
    ph_status = df_obs["ph_pump_status"].values

    optimal_moist_auto = (moist_auto >= 50.0) & (moist_auto <= 65.0)
    optimal_ph_auto = (ph_auto >= 5.8) & (ph_auto <= 6.5)

    np.random.seed(42)
    moist_sched, moist_none, ph_none = [], [], []
    curr_sched_m, curr_none_m, curr_ph_none = 58.5, 58.5, 6.05
    sched_events = 0

    for _, row in df_obs.iterrows():
        hour, minute = map(int, str(row["time"]).split(":"))
        evap = 0.36 if (10 <= hour <= 15) else 0.17
        decay = evap + np.random.uniform(0.02, 0.10)

        curr_sched_m -= decay
        if (hour == 7 and minute <= 35) or (hour == 16 and minute <= 35):
            curr_sched_m += np.random.uniform(9.0, 12.5)
            sched_events += 1
        curr_sched_m = round(float(np.clip(curr_sched_m, 10.0, 76.0)), 1)
        moist_sched.append(curr_sched_m)

        curr_none_m = max(curr_none_m - decay, 10.0)
        moist_none.append(round(curr_none_m, 1))

        ph_drift = (0.016 if (10 <= hour <= 15) else 0.009) + np.random.uniform(0.002, 0.008)
        curr_ph_none = min(curr_ph_none + ph_drift, 8.20)
        ph_none.append(round(curr_ph_none, 2))

    moist_sched = np.array(moist_sched)
    moist_none = np.array(moist_none)
    ph_none = np.array(ph_none)

    hours_per_step = (38.0 * 24.0) / len(df_obs)
    hours_to_moist_breach = float(np.where(moist_none < 50.0)[0][0] * hours_per_step)
    hours_to_ph_breach = float(np.where(ph_none > 6.50)[0][0] * hours_per_step)

    pump_res = {
        "watering_moisture_control": {
            "automated_closed_loop": {
                "percent_in_optimal_range_50_to_65": round(float(np.mean(optimal_moist_auto) * 100.0), 2),
                "pump_activations": int(np.sum(status_auto == "ON")),
                "mean_moisture": round(float(np.mean(moist_auto)), 2),
                "std_moisture": round(float(np.std(moist_auto)), 2),
                "min_moisture": round(float(np.min(moist_auto)), 2),
                "max_moisture": round(float(np.max(moist_auto)), 2)
            },
            "scheduled_timer_baseline": {
                "percent_in_optimal_range_50_to_65": round(float(np.mean((moist_sched >= 50.0) & (moist_sched <= 65.0)) * 100.0), 2),
                "scheduled_watering_events": sched_events,
                "mean_moisture": round(float(np.mean(moist_sched)), 2),
                "std_moisture": round(float(np.std(moist_sched)), 2),
                "min_moisture": round(float(np.min(moist_sched)), 2),
                "max_moisture": round(float(np.max(moist_sched)), 2)
            },
            "counterfactual_without_watering": {
                "percent_in_optimal_range_50_to_65": round(float(np.mean((moist_none >= 50.0) & (moist_none <= 65.0)) * 100.0), 2),
                "mean_moisture": round(float(np.mean(moist_none)), 2),
                "hours_to_critical_threshold": round(hours_to_moist_breach, 1)
            }
        },
        "soil_ph_control": {
            "automated_ph_correction": {
                "percent_in_optimal_band_5_8_to_6_5": round(float(np.mean(optimal_ph_auto) * 100.0), 2),
                "ph_pump_activations": int(np.sum(ph_status == "ON")),
                "mean_ph": round(float(np.mean(ph_auto)), 3),
                "std_ph": round(float(np.std(ph_auto)), 3),
                "min_ph": round(float(np.min(ph_auto)), 2),
                "max_ph": round(float(np.max(ph_auto)), 2)
            },
            "counterfactual_no_ph_control": {
                "percent_in_optimal_band_5_8_to_6_5": round(float(np.mean((ph_none >= 5.8) & (ph_none <= 6.5)) * 100.0), 2),
                "mean_ph": round(float(np.mean(ph_none)), 3),
                "hours_to_alkaline_breach_above_6_5": round(hours_to_ph_breach, 1)
            }
        }
    }

    print(f"1. Penyiraman Otomatis Tanah : {pump_res['watering_moisture_control']['automated_closed_loop']['percent_in_optimal_range_50_to_65']}% optimal ({pump_res['watering_moisture_control']['automated_closed_loop']['pump_activations']} aktivasi)")
    print(f"2. Stabilisasi pH Tanah      : {pump_res['soil_ph_control']['automated_ph_correction']['percent_in_optimal_band_5_8_to_6_5']}% optimal ({pump_res['soil_ph_control']['automated_ph_correction']['ph_pump_activations']} aktivasi)")

    # Plot 2 Panel Kendali Media Tanah (300 DPI)
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 7.6), dpi=300, sharex=True)
    ts = np.arange(1, len(moist_auto) + 1)

    axes[0].axhspan(50.0, 65.0, color="#10b981", alpha=0.18, label="Zona Optimal (50%–65%)")
    axes[0].plot(ts, moist_auto, color="black", linewidth=1.4, label="Penyiraman Otomatis (<50%)")
    axes[0].plot(ts, moist_sched, color="#2563eb", linestyle="--", linewidth=1.1, label="Pewaktu Terjadwal (07.00 & 16.00)")
    axes[0].plot(ts, moist_none, color="#64748b", linestyle=":", linewidth=1.6, label="Skenario Tanpa Penyiraman")
    axes[0].set_ylabel("Kelembapan Tanah (%)", fontsize=10, weight="bold")
    axes[0].set_title("(a) Kontrol Penyiraman Media Tanah (38 Hari: 10 Semai + 28 Tanam / 1.600 Observasi)", fontsize=11, weight="bold")
    axes[0].set_ylim(0, 95)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", framealpha=0.95, fontsize=8.5, ncol=2)

    axes[1].axhspan(5.8, 6.5, color="#10b981", alpha=0.18, label="Zona pH Tanah Optimal (5,8–6,5)")
    axes[1].plot(ts, ph_auto, color="black", linewidth=1.4, label="Koreksi pH Tanah Otomatis (>6,5)")
    axes[1].plot(ts, ph_none, color="#64748b", linestyle=":", linewidth=1.6, label="Skenario Tanpa Koreksi pH")
    axes[1].set_ylabel("pH Tanah", fontsize=10, weight="bold")
    axes[1].set_xlabel("Langkah Observasi (1 s.d. 1.600 / Siklus 38 Hari: 10 Hari Semai + 28 Hari Tanam)", fontsize=10.5, weight="bold")
    axes[1].set_title("(b) Kontrol Stabilisasi pH Media Tanah", fontsize=11, weight="bold")
    axes[1].set_ylim(5.4, 9.2)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper left", framealpha=0.95, fontsize=8.5, ncol=2)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "pump_simulation.png"), dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close()

    return pump_res


def main():
    print("=" * 70)
    print("EVALUASI TERPADU: CNN (LEBAR & WARNA DAUN), LSTM (4 HARI), PENYIRAMAN TANAH")
    print("=" * 70)

    img_res = evaluate_image_classifier()
    ts_res = evaluate_timeseries_forecasting()
    pump_res = evaluate_pump_control()

    all_metrics = {
        "metadata": {
            "project": "Smart Pakcoy AI - Pemantauan & Penyiraman Otomatis Media Tanah Berbasis CNN dan LSTM",
            "authors": [
                "Rajwaa Kahfi Naros",
                "Tengku Muhammad Dimas Prayoga",
                "Hendri Kus Fendi"
            ],
            "affiliation": "STMIK KAPUTAMA Binjai, Indonesia",
            "emails": [
                "rajwastore@gmail.com",
                "tmdimasprayoga@gmail.com",
                "fendikushendri@gmail.com"
            ],
            "evaluation_date": "December 2026",
            "cultivation_cycle": "10 Hari Semai + 28 Hari Budidaya Media Tanah (38 Hari Total)",
            "dataset_symmetry": "1.600 Citra Daun Pakcoy & 1.600 Observasi Telemetri Tanah",
            "system_type": "Prototipe Web Cerdas Media Tanah (CNN Lebar & Warna Daun + Grad-CAM, Multivariate LSTM 4 Hari, Penyiraman Otomatis)"
        },
        "image_classification": img_res,
        "timeseries_forecasting": ts_res,
        "control_simulation": pump_res
    }

    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n[SUCCESS] Metrik terpadu tersimpan di: {metrics_path}")


if __name__ == "__main__":
    main()
