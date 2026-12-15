import os
import glob
import json
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.cm as cm
from scipy.ndimage import gaussian_filter
import torch

from database.db import get_connection
from ml.fusion.model import MultimodalCNNLSTMFusion
from services.lstm_service import format_cycle_stage, NURSERY_DAYS
from services.cnn_service import (
    get_species_cnn_model,
    SPECIES_CLASSES,
    SPECIES_INFO,
    CLASS_NAMES,
    CLASS_LABELS,
    DESCRIPTIONS,
)
from prepare_symmetric_images import measure_leaf_width_and_color

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FUSION_MODEL_PATH = os.path.join(MODELS_DIR, "multimodal_cnn_lstm_fusion.pt")
FUSION_SCALER_PATH = os.path.join(MODELS_DIR, "fusion_scaler.json")
IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")

_fusion_model = None
_fusion_scaler = None


def get_fusion_model():
    """Memuat model Fusi Multimodal CNN-LSTM dan parameter MinMaxScaler."""
    global _fusion_model, _fusion_scaler
    if _fusion_model is None and os.path.exists(FUSION_MODEL_PATH) and os.path.exists(FUSION_SCALER_PATH):
        try:
            with open(FUSION_SCALER_PATH, "r", encoding="utf-8") as f:
                sc_cfg = json.load(f)
            n_feat = len(sc_cfg.get("features", []))
            in_size = int(sc_cfg.get("input_size", n_feat + 2))
            m = MultimodalCNNLSTMFusion(
                sensor_in_dim=in_size,
                visual_dim=64,
                sensor_dim=32,
                fusion_dim=64,
                lstm_hidden=96,
                lstm_layers=2,
                output_steps=12,
                output_features=n_feat,
                num_classes=3,
                dropout=0.15,
            )
            m.load_state_dict(torch.load(FUSION_MODEL_PATH, map_location="cpu"))
            m.eval()
            _fusion_model = m
            _fusion_scaler = sc_cfg
        except Exception:
            _fusion_model = None
            _fusion_scaler = None
    return _fusion_model, _fusion_scaler


def _pick_default_canopy_image(day_val: int) -> str:
    if day_val <= 22:
        cat = "Masa_Pertumbuhan"
    elif day_val <= 31:
        cat = "Mendekati_Panen"
    else:
        cat = "Siap_Panen"
    files = sorted(glob.glob(os.path.join(IMAGES_DIR, cat, "*.jpg")))
    return files[0] if files else ""


def generate_fusion_gradcam(img_orig: Image.Image, fusion_model, sensor_tensor, pred_idx: int = 0):
    """Menghasilkan peta aktivasi spasial Grad-CAM dari lapisan conv4 Cabang Visual CNN."""
    im_rgb = img_orig.convert("RGB").resize((224, 224))
    arr_vis = np.array(im_rgb, dtype=np.float32) / 255.0
    is_true_gradcam = False
    heatmap = None

    if fusion_model is not None:
        try:
            arr96 = np.array(img_orig.convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0
            arr96 = (arr96 - 0.5) / 0.5
            inp_i = torch.from_numpy(np.transpose(arr96, (2, 0, 1))).unsqueeze(0)
            inp_i.requires_grad_(True)

            fusion_model.zero_grad()
            out = fusion_model(inp_i, sensor_tensor)
            score = out["stage_logits"][0, int(pred_idx)]
            score.backward()

            grads = fusion_model.visual_branch.get_activations_gradient()
            acts = fusion_model.visual_branch.get_activations()
            if grads is not None and acts is not None:
                weights = grads.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * acts).sum(dim=1)).squeeze(0).detach().cpu().numpy()
                if cam.max() > 1e-6:
                    cam = (cam - cam.min()) / (cam.max() - cam.min())
                    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
                    heatmap = np.array(cam_img, dtype=np.float32) / 255.0
                    is_true_gradcam = True
        except Exception:
            is_true_gradcam = False

    if heatmap is None:
        exg = 2.0 * arr_vis[:, :, 1] - arr_vis[:, :, 0] - arr_vis[:, :, 2]
        hm = np.clip((exg - exg.min()) / (exg.max() - exg.min() + 1e-6), 0.0, 1.0)
        heatmap = gaussian_filter(hm, sigma=6)

    colored = cm.jet(heatmap)[:, :, :3]
    overlay = np.clip(0.58 * arr_vis + 0.42 * colored, 0.0, 1.0)
    return Image.fromarray((overlay * 255).astype(np.uint8)), is_true_gradcam


def run_multimodal_fusion_inference(plant_id: str = "PCK-FULL38", img_input=None):
    """
    Menjalankan inferensi terpadu Fusi Multimodal CNN-LSTM:
      - Cabang Visual (4-Layer CNN): ekstraksi vektor visual 64-D + lebar daun (cm) + warna daun
      - Cabang Sensor (Deret Angka): 12 langkah telemetri tanah (kelembapan, suhu, pH) -> 32-D/step
      - Lapisan Fusi (Concatenation): [64-D || 32-D] -> representasi terpadu 64-D
      - LSTM Spatiotemporal: klasifikasi kematangan + estimasi lebar daun (cm) + prediksi 4 hari ke depan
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

    # Muat citra daun pakcoy (dari unggahan pengguna atau sampel fase aktif)
    if img_input is None:
        default_path = _pick_default_canopy_image(latest_day)
        img_orig = Image.open(default_path).convert("RGB") if default_path else Image.new("RGB", (96, 96), (34, 139, 34))
    elif isinstance(img_input, str):
        img_orig = Image.open(img_input).convert("RGB")
    elif isinstance(img_input, Image.Image):
        img_orig = img_input.convert("RGB")
    else:
        img_orig = Image.open(img_input).convert("RGB")

    arr96 = np.array(img_orig.convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0
    arr96_norm = (arr96 - 0.5) / 0.5
    img_tensor = torch.from_numpy(np.transpose(arr96_norm, (2, 0, 1))).unsqueeze(0)

    # Verifikasi spesies (tolak Seledri / Bayam / Selada)
    species_cnn = get_species_cnn_model()
    species_code = "Pakcoy"
    species_conf = 99.0
    species_probs_dict = {}
    if species_cnn is not None:
        with torch.no_grad():
            sp_probs = torch.softmax(species_cnn(img_tensor), dim=1).squeeze(0).numpy()
        sp_idx = int(np.argmax(sp_probs))
        species_code = SPECIES_CLASSES[sp_idx]
        species_conf = float(sp_probs[sp_idx] * 100.0)
        species_probs_dict = {
            SPECIES_INFO[c]["name"].split(" — ")[0]: round(float(sp_probs[i]), 4)
            for i, c in enumerate(SPECIES_CLASSES)
        }

    is_pakcoy = (species_code == "Pakcoy")
    color_stats = measure_leaf_width_and_color(img_orig, class_name=None)

    fusion_model, sc_cfg = get_fusion_model()
    features = ["soil_moisture", "temperature", "ph_level", "leaf_width", "maturity_level"]
    input_vals = recent_df[features].values.astype(np.float32)
    hours = recent_df["time"].apply(lambda t: int(str(t).split(":")[0]) + int(str(t).split(":")[1]) / 60.0).values
    time_feats = np.column_stack([
        np.sin(2.0 * np.pi * hours / 24.0),
        np.cos(2.0 * np.pi * hours / 24.0),
    ]).astype(np.float32)

    if fusion_model is not None and sc_cfg is not None:
        scale_arr = np.array(sc_cfg["scale"], dtype=np.float32)
        min_arr = np.array(sc_cfg["min"], dtype=np.float32)
        scaled_in = input_vals * scale_arr + min_arr
        sensor_tensor = torch.from_numpy(np.hstack([scaled_in, time_feats])).unsqueeze(0)

        with torch.no_grad():
            out = fusion_model(img_tensor, sensor_tensor)
            pred_scaled = out["forecast_4d"].squeeze(0).cpu().numpy()
            stage_probs = torch.softmax(out["stage_logits"], dim=1).squeeze(0).cpu().numpy()
            fused_w = float(out["fused_width_cm"].squeeze().item())
            vis_w = float(out["visual_width_cm"].squeeze().item())
            vis_exg = float(out["visual_color_exg"].squeeze().item())
            v_dim = int(out["visual_embed"].shape[-1])
            f_dim = int(out["fused_seq"].shape[-1])

        pred_orig = (pred_scaled - min_arr) / np.where(scale_arr == 0, 1.0, scale_arr)
        pred_idx = int(np.argmax(stage_probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(stage_probs[pred_idx] * 100.0)
        gradcam_img, is_true_gradcam = generate_fusion_gradcam(img_orig, fusion_model, sensor_tensor, pred_idx=pred_idx)
        model_used = "Fusi Multimodal CNN-LSTM Spatiotemporal"
    else:
        pred_orig = np.repeat(input_vals[-1:, :], 12, axis=0)
        stage_probs = np.array([0.34, 0.33, 0.33], dtype=np.float32)
        pred_idx, pred_class, confidence = 0, "Masa_Pertumbuhan", 50.0
        fused_w = color_stats["leaf_width_cm"]
        vis_w = color_stats["leaf_width_cm"]
        vis_exg = color_stats["leaf_color_exg"]
        v_dim, f_dim = 64, 64
        gradcam_img, is_true_gradcam = generate_fusion_gradcam(img_orig, None, None, pred_idx=0)
        model_used = "Fusi Multimodal CNN-LSTM (Fallback)"

    # Susun tabel prediksi 4 hari ke depan (12 langkah)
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

        lw_val = round(float(np.clip(max(cur_lw, float(pred_orig[i, 3])), 1.5, 12.4)), 2)
        cur_lw = lw_val

        mat_val = round(float(np.clip(max(cur_mat, float(pred_orig[i, 4])), 5.0, 98.8)), 1)
        mat_delta = round(mat_val - latest_mat, 2)
        cur_mat = mat_val

        status = "Optimal"
        if moist_val < 50.0:
            status = "Perlu Penyiraman"
        elif ph_val > 6.5:
            status = "pH > 6,5 (Koreksi)"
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
            "Estimasi Lebar Daun (cm)": f"{end_lw:.2f} cm",
            "Prediksi Kematangan (%)": f"{end_mat:.1f}%",
            "Pertambahan": f"+{diff_harian:.2f}%",
            "Kelembapan Tanah": f"{sub['soil_moisture'].mean():.1f}%",
            "pH Larutan / Media": f"{sub['ph_level'].mean():.2f}",
            "Suhu Udara": f"{sub['temperature'].mean():.1f}°C",
            "Status Penyiraman": sub["status"].iloc[-1],
            "Status Siklus (10+28 Hari)": phase_lbl,
        })

    final_leaf_width_cm = round(float(np.clip(fused_w, 1.6, 12.5)), 2)
    exg_val = round(float(0.5 * vis_exg + 0.5 * color_stats["leaf_color_exg"]), 3)
    if exg_val < 0.14:
        warna_label, warna_status = "Hijau Kekuningan (Indikasi Klorosis)", "Perlu Perhatian"
    elif pred_class == "Masa_Pertumbuhan":
        warna_label, warna_status = "Hijau Muda Segar (Fase Pertumbuhan)", "Sehat / Optimal"
    elif pred_class == "Mendekati_Panen":
        warna_label, warna_status = "Hijau Segar Merata (Fase Mendekati Panen)", "Sehat / Optimal"
    else:
        warna_label, warna_status = "Hijau Tua Pekat (Klorofil Tinggi / Siap Panen)", "Optimal Panen"

    return {
        "plant_id": plant_id,
        "model_used": model_used,
        "is_pakcoy": is_pakcoy,
        "species_code": species_code,
        "species_name": SPECIES_INFO[species_code]["name"],
        "species_reason": SPECIES_INFO[species_code]["reason"],
        "species_confidence": round(species_conf, 1),
        "species_probabilities": species_probs_dict,
        "predicted_class": pred_class,
        "predicted_label": CLASS_LABELS[pred_class],
        "confidence": round(confidence, 1),
        "probabilities": {CLASS_LABELS[c]: round(float(stage_probs[i]), 4) for i, c in enumerate(CLASS_NAMES)},
        "leaf_width_cm": final_leaf_width_cm,
        "visual_leaf_width_cm": round(vis_w, 2),
        "leaf_color": {
            "label": warna_label,
            "status": warna_status,
            "exg": exg_val,
            "rgb": (color_stats["mean_r"], color_stats["mean_g"], color_stats["mean_b"]),
            "hsv": (color_stats["mean_h"], color_stats["mean_s"], color_stats["mean_v"]),
        },
        "fusion_vector_info": {
            "visual_cnn_dim": v_dim,
            "sensor_branch_dim": 32,
            "concatenated_dim": v_dim + 32,
            "fused_representation_dim": f_dim,
            "lstm_hidden_dim": 96,
        },
        "visual_features": DESCRIPTIONS[pred_class],
        "gradcam_image": gradcam_img,
        "is_true_gradcam": is_true_gradcam,
        "original_image": img_orig,
        "base_day": latest_day,
        "base_dap": latest_dap,
        "latest_maturity": latest_mat,
        "latest_leaf_width": latest_lw,
        "detailed_forecast_df": pred_df,
        "daily_summary_df": pd.DataFrame(daily_summary),
    }
