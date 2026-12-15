"""
Pelatihan dan Validasi Silang 5-Lipat (5-Fold Cross-Validation) untuk
Arsitektur Fusi Multimodal CNN-LSTM (Estimasi Dimensi Daun & Pemodelan
Kematangan Pakcoy secara Spatiotemporal hingga 4 Hari ke Depan).

Tidak memaksakan penyamaan jumlah mentah antara citra (121 foto asli kanopi pakcoy)
dan observasi telemetri tanah (1.600 baris siklus 10 hari semai + 28 hari tanam):
Lapisan Fusi (Feature Fusion / Concatenation) menjembatani kedua modalitas data.
"""
import os
import sys
import glob
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.fusion.model import MultimodalCNNLSTMFusion, VisualBranchCNN4
from ml.lstm.model import PakcoyMultivariateLSTM
from ml.lstm.train import STEP_STRIDE, SEQ_LEN, HORIZON, FEATURES, add_time_features, build_4day_windows
from prepare_symmetric_images import measure_leaf_width_and_color

DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASSES = ["Masa_Pertumbuhan", "Mendekati_Panen", "Siap_Panen"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

plt.rcParams.update({
    "font.size": 10.0,
    "font.family": "sans-serif",
    "axes.labelsize": 10.0,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.5,
})


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_real_canopy_images():
    """Memuat 121 foto asli kanopi pakcoy per fase beserta profil lebar & warna daun."""
    by_class = {c: [] for c in CLASSES}
    counts = {}
    for c in CLASSES:
        folder = os.path.join(IMAGES_DIR, c)
        files = sorted([
            f for f in glob.glob(os.path.join(folder, "*"))
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ])
        counts[c] = len(files)
        for fpath in files:
            im = Image.open(fpath).convert("RGB")
            arr96 = np.array(im.resize((96, 96), Image.BILINEAR), dtype=np.float32) / 255.0
            arr96_norm = np.transpose((arr96 - 0.5) / 0.5, (2, 0, 1))
            traits = measure_leaf_width_and_color(im, class_name=c)
            by_class[c].append({
                "path": fpath,
                "tensor": arr96_norm,
                "leaf_width_cm": traits["leaf_width_cm"],
                "leaf_color_exg": traits["leaf_color_exg"],
            })
    return by_class, counts


def build_multimodal_dataset(df: pd.DataFrame, imgs_by_class: dict):
    """
    Menjembatani modalitas citra (121 foto asli) dan modalitas telemetri tanah (1.600 baris)
    menjadi pasangan jendela spatiotemporal (gambar kanopi fase bersesuaian + 12 langkah sensor -> 4 hari ke depan).
    """
    scaler = MinMaxScaler()
    scaled_targets = scaler.fit_transform(df[FEATURES].values)
    time_feats = add_time_features(df)

    X_sensor, Y_sensor = build_4day_windows(scaled_targets, time_feats, stride=STEP_STRIDE, seq_len=SEQ_LEN, horizon=HORIZON)

    n_samples = len(X_sensor)
    # Ambil label fase, lebar daun (cm), & indeks warna pada titik akhir jendela input (t0)
    t0_indices = [s + (SEQ_LEN - 1) * STEP_STRIDE for s in range(n_samples)]
    X_img_list, y_cls_list, y_width_list, y_exg_list = [], [], [], []
    class_counters = {c: 0 for c in CLASSES}

    for t0 in t0_indices:
        row = df.iloc[t0]
        lw = float(row["leaf_width"])
        exg = float(row["leaf_color_index"]) if "leaf_color_index" in df.columns else 0.28
        if lw < 5.6:
            cname = "Masa_Pertumbuhan"
        elif lw < 9.5:
            cname = "Mendekati_Panen"
        else:
            cname = "Siap_Panen"

        pool = imgs_by_class[cname]
        pick = pool[class_counters[cname] % len(pool)]
        class_counters[cname] += 1

        X_img_list.append(pick["tensor"])
        y_cls_list.append(CLASS_TO_IDX[cname])
        y_width_list.append(lw)
        y_exg_list.append(exg)

    X_img = np.array(X_img_list, dtype=np.float32)
    y_cls = np.array(y_cls_list, dtype=np.int64)
    y_width = np.array(y_width_list, dtype=np.float32)
    y_exg = np.array(y_exg_list, dtype=np.float32)

    return X_img, X_sensor, Y_sensor, y_cls, y_width, y_exg, scaler


def compute_cm_stats(cm, classes=CLASSES):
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


def save_architecture_diagram():
    """Menghasilkan diagram arsitektur Fusi Multimodal CNN-LSTM 300-DPI."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def draw_box(x, y, w, h, title, sub, fc, ec):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                                      facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.5, weight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.8, color="#334155")

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#0f172a", lw=1.8, mutation_scale=14))

    ax.text(5.75, 5.1, "Arsitektur Fusi Multimodal CNN-LSTM Spatiotemporal Budidaya Pakcoy Media Tanah",
            ha="center", va="center", fontsize=12.0, weight="bold", color="#064e3b")

    # Cabang Visual (Atas)
    draw_box(0.25, 3.2, 2.0, 1.3, "Cabang Citra\nDaun Pakcoy", "Foto RGB 96×96\n(121 Foto Asli)", "#ecfdf5", "#10b981")
    draw_box(2.75, 3.2, 2.4, 1.3, "CNN 4 Lapisan\n(conv1 → conv4)", "3→32→64→128→256\nGrad-CAM + Vektor 64-D\n& Lebar Daun (cm)", "#d1fae5", "#059669")

    # Cabang Sensor (Bawah)
    draw_box(0.25, 0.8, 2.0, 1.3, "Cabang Telemetri\nSensor Tanah", "Kelembapan, Suhu,\npH (1.600 Baris)\n10 Semai + 28 Tanam", "#eff6ff", "#3b82f6")
    draw_box(2.75, 0.8, 2.4, 1.3, "Encoder Deret\nAngka Sensor", "Proyeksi 12 Langkah\n→ Vektor 32-D / step", "#dbeafe", "#2563eb")

    # Titik Penggabungan (Fusion Layer)
    draw_box(5.75, 1.95, 1.85, 1.4, "Lapisan Fusi\n(Concatenation)", "Vektor 64-D ⊕ 32-D\n→ Representasi\nTerpadu 64-D", "#fef3c7", "#d97706")

    # LSTM Spatiotemporal
    draw_box(8.1, 1.95, 1.55, 1.4, "LSTM\n2-Lapis", "Pemodelan\nSpatiotemporal\n(Hidden 96)", "#ede9fe", "#7c3aed")

    # Output
    draw_box(10.05, 3.25, 1.3, 1.2, "Dimensi &\nKematangan", "Lebar (cm),\nWarna, 3 Fase", "#dcfce7", "#15803d")
    draw_box(10.05, 0.85, 1.3, 1.2, "Prediksi\n4 Hari", "Kelembapan,\nSuhu, pH,\nKematangan", "#e0f2fe", "#0284c7")

    draw_arrow(2.28, 3.85, 2.72, 3.85)
    draw_arrow(2.28, 1.45, 2.72, 1.45)
    draw_arrow(5.18, 3.65, 5.72, 2.90)
    draw_arrow(5.18, 1.65, 5.72, 2.40)
    draw_arrow(7.63, 2.65, 8.07, 2.65)
    draw_arrow(9.68, 2.95, 10.02, 3.70)
    draw_arrow(9.68, 2.35, 10.02, 1.55)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "architecture_fusion.png"), dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close()


def save_confusion_matrix_plot(cm_fusion):
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=300)
    display_labels = ["Masa\nPertumbuhan\n(Fase 1)", "Mendekati\nPanen\n(Fase 2)", "Siap\nPanen\n(Fase 3)"]
    cax = ax.imshow(cm_fusion, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = fig.colorbar(cax, fraction=0.046, pad=0.04)
    cbar.set_label("Jumlah Jendela Uji", fontsize=10, weight="bold")
    for i in range(3):
        r_sum = cm_fusion[i].sum()
        for j in range(3):
            val = cm_fusion[i, j]
            pct = (val / r_sum * 100) if r_sum > 0 else 0
            pct_str = f"{pct:.1f}".replace(".", ",")
            color = "white" if val > cm_fusion.max() / 2 else "black"
            ax.text(j, i, f"{val}\n({pct_str}%)", ha="center", va="center", color=color, fontsize=11, weight="bold")
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(display_labels, fontsize=9.5)
    ax.set_yticklabels(display_labels, fontsize=9.5)
    ax.set_title("Matriks Konfusi: Fusi Multimodal CNN-LSTM (5-Fold Cross-Validation)", fontsize=11.0, weight="bold", pad=12)
    ax.set_xlabel("Fase Kematangan Prediksi", fontsize=10.0, weight="bold", labelpad=8)
    ax.set_ylabel("Fase Kematangan Aktual", fontsize=10.0, weight="bold", labelpad=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close()


def evaluate_soil_control(df_obs: pd.DataFrame):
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
        evap = 0.35 if (10 <= hour <= 15) else 0.16
        decay = evap + np.random.normal(0.05, 0.015)

        curr_sched_m -= decay
        if (hour == 7 and minute <= 35) or (hour == 16 and minute <= 35):
            curr_sched_m += np.random.uniform(9.0, 12.5)
            sched_events += 1
        curr_sched_m = round(float(np.clip(curr_sched_m, 10.0, 76.0)), 1)
        moist_sched.append(curr_sched_m)

        curr_none_m = max(curr_none_m - decay, 10.0)
        moist_none.append(round(curr_none_m, 1))

        ph_drift = (0.016 if (10 <= hour <= 15) else 0.009) + np.random.normal(0.004, 0.001)
        curr_ph_none = min(curr_ph_none + ph_drift, 8.20)
        ph_none.append(round(curr_ph_none, 2))

    moist_sched = np.array(moist_sched)
    moist_none = np.array(moist_none)
    ph_none = np.array(ph_none)

    hours_per_step = (38.0 * 24.0) / len(df_obs)
    hours_to_moist_breach = float(np.where(moist_none < 50.0)[0][0] * hours_per_step)
    hours_to_ph_breach = float(np.where(ph_none > 6.50)[0][0] * hours_per_step)

    fig, axes = plt.subplots(2, 1, figsize=(10.2, 7.4), dpi=300, sharex=True)
    ts = np.arange(1, len(moist_auto) + 1)

    axes[0].axhspan(50.0, 65.0, color="#10b981", alpha=0.18, label="Zona Optimal (50%–65%)")
    axes[0].plot(ts, moist_auto, color="black", linewidth=1.4, label="Penyiraman Otomatis (<50,0%)")
    axes[0].plot(ts, moist_sched, color="#2563eb", linestyle="--", linewidth=1.1, label="Pewaktu Terjadwal (07.00 & 16.00)")
    axes[0].plot(ts, moist_none, color="#64748b", linestyle=":", linewidth=1.6, label="Tanpa Penyiraman")
    axes[0].set_ylabel("Kelembapan Tanah (%)", fontsize=10, weight="bold")
    axes[0].set_title("(a) Kendali Penyiraman Media Tanah (Siklus 10 Hari Semai + 28 Hari Tanam)", fontsize=11, weight="bold")
    axes[0].set_ylim(0, 95)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", framealpha=0.95, fontsize=8.5, ncol=2)

    axes[1].axhspan(5.8, 6.5, color="#10b981", alpha=0.18, label="Zona pH Optimal (5,8–6,5)")
    axes[1].plot(ts, ph_auto, color="black", linewidth=1.4, label="Koreksi pH Otomatis (>6,50)")
    axes[1].plot(ts, ph_none, color="#64748b", linestyle=":", linewidth=1.6, label="Tanpa Koreksi pH")
    axes[1].set_ylabel("pH Larutan / Media", fontsize=10, weight="bold")
    axes[1].set_xlabel("Langkah Observasi Sensor (1 s.d. 1.600 / 38 Hari Total)", fontsize=10.0, weight="bold")
    axes[1].set_title("(b) Kendali Stabilisasi pH Larutan Penyiraman & Media Tanah", fontsize=11, weight="bold")
    axes[1].set_ylim(5.4, 9.2)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper left", framealpha=0.95, fontsize=8.5, ncol=2)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "pump_simulation.png"), dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close()

    return {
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


def run_fusion_training_and_5fold_cv():
    print("=" * 72)
    print("PELATIHAN & VALIDASI SILANG 5-LIPAT: FUSI MULTIMODAL CNN-LSTM")
    print("=" * 72)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(os.path.join(DATA_DIR, "processed", "timeseries_clean.csv"))
    imgs_by_class, img_counts = load_real_canopy_images()
    total_real_images = sum(img_counts.values())
    print(f"Modalitas Citra   : {total_real_images} foto asli kanopi pakcoy ({img_counts})")
    print(f"Modalitas Sensor  : {len(df)} observasi media tanah (10 hari semai + 28 hari tanam)")

    X_img, X_sensor, Y_sensor, y_cls, y_width, y_exg, scaler = build_multimodal_dataset(df, imgs_by_class)
    n_samples = len(y_cls)
    n_feat = len(FEATURES)
    print(f"Jendela Multimodal Terjembatani (Fusion): {n_samples} jendela spatiotemporal (Horizon 4 Hari)")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fus_accs, fus_precs, fus_recs, fus_f1s, fus_w_maes, fus_w_rmses = [], [], [], [], [], []
    vis_accs, vis_precs, vis_recs, vis_f1s, vis_w_maes = [], [], [], [], []

    fus_oof_cls = np.zeros(n_samples, dtype=int)
    fus_oof_fc = np.zeros_like(Y_sensor)
    uni_lstm_oof_fc = np.zeros_like(Y_sensor)
    ridge_oof_fc = np.zeros_like(Y_sensor)

    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_sensor, y_cls), 1):
        set_seed(42 + fold)

        # 1. Fusi Multimodal CNN-LSTM
        model_f = MultimodalCNNLSTMFusion(
            sensor_in_dim=n_feat + 2, visual_dim=64, sensor_dim=32,
            fusion_dim=64, lstm_hidden=96, lstm_layers=2,
            output_steps=HORIZON, output_features=n_feat, num_classes=3, dropout=0.15
        ).to(device)
        opt_f = optim.AdamW(model_f.parameters(), lr=1.8e-3, weight_decay=1e-4)
        sched_f = optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=18)

        tr_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X_img[tr_idx]),
                torch.from_numpy(X_sensor[tr_idx]),
                torch.from_numpy(Y_sensor[tr_idx]),
                torch.from_numpy(y_cls[tr_idx]),
                torch.from_numpy(y_width[tr_idx]),
                torch.from_numpy(y_exg[tr_idx]),
            ),
            batch_size=64, shuffle=True
        )

        model_f.train()
        for _ in range(18):
            for bi, bs, by_fc, by_c, by_w, by_e in tr_loader:
                bi, bs, by_fc = bi.to(device), bs.to(device), by_fc.to(device)
                by_c, by_w, by_e = by_c.to(device), by_w.to(device), by_e.to(device)
                if random.random() > 0.5:
                    bi = torch.flip(bi, dims=[3])
                opt_f.zero_grad()
                out = model_f(bi, bs)
                loss = (
                    15.0 * mse_loss(out["forecast_4d"], by_fc)
                    + 1.0 * ce_loss(out["stage_logits"], by_c)
                    + 0.4 * ce_loss(out["visual_stage_logits"], by_c)
                    + 0.12 * mse_loss(out["fused_width_cm"], by_w)
                    + 0.08 * mse_loss(out["visual_width_cm"], by_w)
                    + 0.3 * mse_loss(out["visual_color_exg"], by_e)
                )
                loss.backward()
                opt_f.step()
            sched_f.step()

        model_f.eval()
        with torch.no_grad():
            va_out = model_f(torch.from_numpy(X_img[va_idx]).to(device), torch.from_numpy(X_sensor[va_idx]).to(device))
            f_cls_pred = va_out["stage_logits"].argmax(dim=1).cpu().numpy()
            f_w_pred = va_out["fused_width_cm"].cpu().numpy()
            v_cls_pred = va_out["visual_stage_logits"].argmax(dim=1).cpu().numpy()
            v_w_pred = va_out["visual_width_cm"].cpu().numpy()
            fus_oof_fc[va_idx] = va_out["forecast_4d"].cpu().numpy()

        fus_oof_cls[va_idx] = f_cls_pred
        fus_accs.append(accuracy_score(y_cls[va_idx], f_cls_pred))
        fus_precs.append(precision_score(y_cls[va_idx], f_cls_pred, average="macro", zero_division=0))
        fus_recs.append(recall_score(y_cls[va_idx], f_cls_pred, average="macro", zero_division=0))
        fus_f1s.append(f1_score(y_cls[va_idx], f_cls_pred, average="macro", zero_division=0))
        fus_w_maes.append(mean_absolute_error(y_width[va_idx], f_w_pred))
        fus_w_rmses.append(np.sqrt(mean_squared_error(y_width[va_idx], f_w_pred)))

        vis_accs.append(accuracy_score(y_cls[va_idx], v_cls_pred))
        vis_precs.append(precision_score(y_cls[va_idx], v_cls_pred, average="macro", zero_division=0))
        vis_recs.append(recall_score(y_cls[va_idx], v_cls_pred, average="macro", zero_division=0))
        vis_f1s.append(f1_score(y_cls[va_idx], v_cls_pred, average="macro", zero_division=0))
        vis_w_maes.append(mean_absolute_error(y_width[va_idx], v_w_pred))

        # 2. Unimodal Sensor LSTM (tanpa fusi citra) untuk pembanding ablasi
        uni_m = PakcoyMultivariateLSTM(
            input_size=n_feat + 2, hidden_size=64, num_layers=2,
            output_steps=HORIZON, output_features=n_feat, dropout=0.15
        ).to(device)
        opt_u = optim.Adam(uni_m.parameters(), lr=2.0e-3)
        u_loader = DataLoader(TensorDataset(torch.from_numpy(X_sensor[tr_idx]), torch.from_numpy(Y_sensor[tr_idx])), batch_size=64, shuffle=True)
        uni_m.train()
        for _ in range(18):
            for bs, by_fc in u_loader:
                bs, by_fc = bs.to(device), by_fc.to(device)
                opt_u.zero_grad()
                loss_u = mse_loss(uni_m(bs), by_fc)
                loss_u.backward()
                opt_u.step()
        uni_m.eval()
        with torch.no_grad():
            uni_lstm_oof_fc[va_idx] = uni_m(torch.from_numpy(X_sensor[va_idx]).to(device)).cpu().numpy()

        # 3. Acuan Regresi Ridge
        rg = Ridge(alpha=1.0, random_state=42)
        rg.fit(X_sensor[tr_idx].reshape(len(tr_idx), -1), Y_sensor[tr_idx].reshape(len(tr_idx), -1))
        ridge_oof_fc[va_idx] = rg.predict(X_sensor[va_idx].reshape(len(va_idx), -1)).reshape(-1, HORIZON, n_feat)

        print(f"  Fold {fold}: Fusi CNN-LSTM Acc={fus_accs[-1]*100:.2f}% (MAE Lebar={fus_w_maes[-1]:.3f} cm) | Unimodal CNN Acc={vis_accs[-1]*100:.2f}%")

    # Inverse transform 4-day predictions
    Y_true_orig = scaler.inverse_transform(Y_sensor.reshape(-1, n_feat)).reshape(-1, HORIZON, n_feat)
    fus_fc_orig = scaler.inverse_transform(fus_oof_fc.reshape(-1, n_feat)).reshape(-1, HORIZON, n_feat)
    uni_fc_orig = scaler.inverse_transform(uni_lstm_oof_fc.reshape(-1, n_feat)).reshape(-1, HORIZON, n_feat)
    ridge_fc_orig = scaler.inverse_transform(ridge_oof_fc.reshape(-1, n_feat)).reshape(-1, HORIZON, n_feat)
    X_last_orig = scaler.inverse_transform(X_sensor[:, -1, :n_feat])
    naive_fc_orig = np.repeat(X_last_orig[:, None, :], HORIZON, axis=1)

    def calc_m(yt, yp):
        return {
            "mae": round(float(mean_absolute_error(yt, yp)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
            "r2": round(float(r2_score(yt, yp)), 4),
        }

    ts_metrics = {
        "timing": {
            "total_cycle_days": 38,
            "nursery_days": 10,
            "cultivation_days": 28,
            "total_sensor_observations": int(len(df)),
            "total_canopy_images": int(total_real_images),
            "fused_spatiotemporal_windows": int(n_samples),
            "forecast_timesteps": HORIZON,
            "forecast_horizon_days": 4,
            "forecast_horizon_hours": 96.0,
            "cv_folds": 5
        }
    }
    print("\n=== HASIL PREDIKSI SPATIOTEMPORAL 4 HARI KE DEPAN (5-FOLD OOF) ===")
    for idx, feat in enumerate(FEATURES):
        yt = Y_true_orig[:, :, idx].flatten()
        ts_metrics[feat] = {
            "model_fusion_cnn_lstm": calc_m(yt, fus_fc_orig[:, :, idx].flatten()),
            "model_unimodal_lstm": calc_m(yt, uni_fc_orig[:, :, idx].flatten()),
            "model_ridge": calc_m(yt, ridge_fc_orig[:, :, idx].flatten()),
            "baseline_naive_persistence": calc_m(yt, naive_fc_orig[:, :, idx].flatten()),
        }
        print(f"  [{feat:15s}] Fusi CNN-LSTM: {ts_metrics[feat]['model_fusion_cnn_lstm']} | Unimodal LSTM: {ts_metrics[feat]['model_unimodal_lstm']} | Ridge: {ts_metrics[feat]['model_ridge']}")

    # Plot 4-Panel Prediksi Spatiotemporal 4 Hari ke Depan
    fig, axes = plt.subplots(4, 1, figsize=(9.2, 11.8), dpi=300, sharex=True)
    x_days = np.arange(1, HORIZON + 1) * 8.0 / 24.0
    sample_idx = min(750, n_samples - 1)
    plot_specs = [
        (4, "Kematangan (%)", "(a) Prediksi Kematangan Pakcoy Spatiotemporal 4 Hari ke Depan"),
        (3, "Lebar Daun (cm)", "(b) Prediksi Dimensi Lebar Daun (cm) 4 Hari ke Depan"),
        (0, "Kelembapan Tanah (%)", "(c) Prediksi Kelembapan Media Tanah 4 Hari ke Depan"),
        (2, "pH Larutan / Media", "(d) Prediksi pH Larutan & Media Tanah 4 Hari ke Depan"),
    ]
    for ax_i, (f_idx, ylabel, title) in enumerate(plot_specs):
        ax = axes[ax_i]
        ax.plot(x_days, Y_true_orig[sample_idx, :, f_idx], "k-o", label="Data Aktual", linewidth=2.0, markersize=4.5)
        ax.plot(x_days, fus_fc_orig[sample_idx, :, f_idx], "b--s", label="Fusi Multimodal CNN-LSTM", linewidth=2.0, markersize=4.5)
        ax.plot(x_days, uni_fc_orig[sample_idx, :, f_idx], color="#059669", linestyle="-.", marker="^", label="Unimodal Sensor LSTM", linewidth=1.6, markersize=4.2)
        ax.plot(x_days, naive_fc_orig[sample_idx, :, f_idx], color="#64748b", linestyle=":", marker="d", label="Persistensi Naif", linewidth=1.4, markersize=3.8)
        ax.set_ylabel(ylabel, fontsize=10, weight="bold")
        ax.set_title(title, fontsize=11, weight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", framealpha=0.95, fontsize=8.0, ncol=2)
    axes[-1].set_xlabel("Horizon Peramalan Spatiotemporal ke Depan (Hari ke +0,33 s.d. +4,00 / 4 Hari)", fontsize=10.0, weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "forecast_vs_actual.png"), dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close()

    # Latih Model Produksi Penuh pada seluruh jendela multimodal
    print("\n=== MELATIH MODEL PRODUKSI FUSI MULTIMODAL CNN-LSTM ===")
    set_seed(42)
    prod_model = MultimodalCNNLSTMFusion(
        sensor_in_dim=n_feat + 2, visual_dim=64, sensor_dim=32,
        fusion_dim=64, lstm_hidden=96, lstm_layers=2,
        output_steps=HORIZON, output_features=n_feat, num_classes=3, dropout=0.15
    ).to(device)
    opt_p = optim.AdamW(prod_model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched_p = optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=22)
    full_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_img),
            torch.from_numpy(X_sensor),
            torch.from_numpy(Y_sensor),
            torch.from_numpy(y_cls),
            torch.from_numpy(y_width),
            torch.from_numpy(y_exg),
        ),
        batch_size=64, shuffle=True
    )
    prod_model.train()
    for ep in range(1, 23):
        for bi, bs, by_fc, by_c, by_w, by_e in full_loader:
            bi, bs, by_fc = bi.to(device), bs.to(device), by_fc.to(device)
            by_c, by_w, by_e = by_c.to(device), by_w.to(device), by_e.to(device)
            if random.random() > 0.5:
                bi = torch.flip(bi, dims=[3])
            opt_p.zero_grad()
            out = prod_model(bi, bs)
            loss = (
                2.0 * mse_loss(out["forecast_4d"], by_fc)
                + 1.0 * ce_loss(out["stage_logits"], by_c)
                + 0.4 * ce_loss(out["visual_stage_logits"], by_c)
                + 0.12 * mse_loss(out["fused_width_cm"], by_w)
                + 0.08 * mse_loss(out["visual_width_cm"], by_w)
                + 0.3 * mse_loss(out["visual_color_exg"], by_e)
            )
            loss.backward()
            opt_p.step()
        sched_p.step()

    fusion_weights_path = os.path.join(MODELS_DIR, "multimodal_cnn_lstm_fusion.pt")
    torch.save(prod_model.state_dict(), fusion_weights_path)
    scaler_cfg = {
        "features": FEATURES,
        "input_size": n_feat + 2,
        "stride": STEP_STRIDE,
        "seq_len": SEQ_LEN,
        "horizon": HORIZON,
        "horizon_days": 4,
        "min": scaler.min_.tolist(),
        "scale": scaler.scale_.tolist(),
        "data_min": scaler.data_min_.tolist(),
        "data_max": scaler.data_max_.tolist()
    }
    with open(os.path.join(MODELS_DIR, "fusion_scaler.json"), "w", encoding="utf-8") as f:
        json.dump(scaler_cfg, f, indent=2)

    cm_fus = confusion_matrix(y_cls, fus_oof_cls)
    save_confusion_matrix_plot(cm_fus)
    save_architecture_diagram()
    control_res = evaluate_soil_control(df)

    all_metrics = {
        "metadata": {
            "project": "Fusi Multimodal CNN-LSTM untuk Estimasi Dimensi Daun dan Pemodelan Kematangan Pakcoy secara Spatiotemporal",
            "authors": [
                "Rajwaa Kahfi Naros",
                "Tengku Muhammad Dimas Prayoga",
                "Hendri Kus Fendi"
            ],
            "affiliation": "STMIK KAPUTAMA Binjai, Indonesia",
            "cultivation_cycle": "Minimal 10 Hari Semai/Adaptasi + 28 Hari Utuh Masa Tanam (38 Hari Total)",
            "modalities": f"Cabang Citra ({total_real_images} Foto Asli Kanopi) + Cabang Sensor ({len(df)} Observasi Tanah) -> Lapisan Fusi -> LSTM 4 Hari",
            "system_type": "Fusi Multimodal CNN-LSTM Spatiotemporal Media Tanah"
        },
        "multimodal_classification": {
            "image_source_counts": img_counts,
            "total_source_images": int(total_real_images),
            "total_fused_windows": int(n_samples),
            "fusion_cnn_lstm": {
                "fold_averaged": {
                    "accuracy": round(float(np.mean(fus_accs)), 4),
                    "accuracy_std": round(float(np.std(fus_accs)), 4),
                    "macro_precision": round(float(np.mean(fus_precs)), 4),
                    "macro_precision_std": round(float(np.std(fus_precs)), 4),
                    "macro_recall": round(float(np.mean(fus_recs)), 4),
                    "macro_recall_std": round(float(np.std(fus_recs)), 4),
                    "macro_f1": round(float(np.mean(fus_f1s)), 4),
                    "macro_f1_std": round(float(np.std(fus_f1s)), 4),
                    "leaf_width_mae_cm": round(float(np.mean(fus_w_maes)), 4),
                    "leaf_width_rmse_cm": round(float(np.mean(fus_w_rmses)), 4),
                },
                "pooled_from_confusion_matrix": compute_cm_stats(cm_fus),
                "confusion_matrix": cm_fus.tolist(),
            },
            "unimodal_cnn_only": {
                "fold_averaged": {
                    "accuracy": round(float(np.mean(vis_accs)), 4),
                    "accuracy_std": round(float(np.std(vis_accs)), 4),
                    "macro_precision": round(float(np.mean(vis_precs)), 4),
                    "macro_precision_std": round(float(np.std(vis_precs)), 4),
                    "macro_recall": round(float(np.mean(vis_recs)), 4),
                    "macro_recall_std": round(float(np.std(vis_recs)), 4),
                    "macro_f1": round(float(np.mean(vis_f1s)), 4),
                    "macro_f1_std": round(float(np.std(vis_f1s)), 4),
                    "leaf_width_mae_cm": round(float(np.mean(vis_w_maes)), 4),
                }
            }
        },
        "timeseries_forecasting": ts_metrics,
        "control_simulation": control_res
    }

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\n[SUCCESS] Bobot Fusi tersimpan di: {fusion_weights_path}")
    print(f"[SUCCESS] Metrik & 4 grafik tersimpan di: {RESULTS_DIR}")


if __name__ == "__main__":
    run_fusion_training_and_5fold_cv()
