import os
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from scipy.ndimage import gaussian_filter
import torch

from ml.cnn.model import PakcoyCNN
from prepare_symmetric_images import measure_leaf_width_and_color

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
CNN_MODEL_PATH = os.path.join(MODELS_DIR, "cnn_pakcoy_pytorch.pt")
SPECIES_CNN_PATH = os.path.join(MODELS_DIR, "cnn_species_pakcoy.pt")

SPECIES_CLASSES = ["Pakcoy", "Seledri", "Bayam", "Non_Pakcoy_Lainnya"]
SPECIES_INFO = {
    "Pakcoy": {
        "name": "Pakcoy / Sawi Sendok (Brassica rapa subsp. chinensis)",
        "reason": "Helai daun tunggal berbentuk sendok licin dengan pelepah pangkal tebal."
    },
    "Seledri": {
        "name": "Seledri / Daun Sup (Apium graveolens) — BUKAN PAKCOY",
        "reason": "Terdeteksi daun majemuk menyirip bertoreh/bergerigi dengan tangkai ramping panjang khas seledri, bukan daun sendok tunggal pakcoy."
    },
    "Bayam": {
        "name": "Bayam (Amaranthus sp.) — BUKAN PAKCOY",
        "reason": "Terdeteksi struktur daun menyirip tipis bertangkai ramping tanpa pelepah sendok putih tebal khas pakcoy."
    },
    "Non_Pakcoy_Lainnya": {
        "name": "Selada / Tanaman Non-Pakcoy Lainnya — BUKAN PAKCOY",
        "reason": "Tepi daun bergelombang/keriting atau morfologi daun tidak sesuai dengan karakteristik tanaman pakcoy."
    },
}

CLASS_NAMES = ["Masa_Pertumbuhan", "Mendekati_Panen", "Siap_Panen"]
CLASS_LABELS = {
    "Masa_Pertumbuhan": "Masa Pertumbuhan (Lebar Daun < 5,6 cm)",
    "Mendekati_Panen": "Mendekati Panen (Lebar Daun 5,6 – 9,5 cm)",
    "Siap_Panen": "Siap Panen (Lebar Daun ≥ 9,6 cm)"
}

DESCRIPTIONS = {
    "Masa_Pertumbuhan": {
        "kondisi_daun": "Helai daun muda berwarna hijau muda segar dengan lebar daun rata-rata 2,0–5,5 cm.",
        "bentuk_kanopi": "Tajuk masih renggang pada fase semai (1–10 hari) hingga vegetatif awal (1–12 HST).",
        "rekomendasi_visual": "Pertahankan kelembapan tanah 50%–65% melalui penyiraman otomatis dan jaga pH tanah 5,8–6,5."
    },
    "Mendekati_Panen": {
        "kondisi_daun": "Helai daun melebar signifikan (5,6–9,5 cm), warna hijau segar merata, tangkai mulai menebal.",
        "bentuk_kanopi": "Roset daun memadat pada fase 13–21 HST (Hari ke-23 s.d. ke-31).",
        "rekomendasi_visual": "Jaga kestabilan penyiraman tanah agar daun tidak layu menjelang panen dalam 4–7 hari."
    },
    "Siap_Panen": {
        "kondisi_daun": "Helai daun lebar optimal (≥ 9,6 cm), warna hijau tua pekat berklorofil tinggi, tekstur renyah.",
        "bentuk_kanopi": "Roset menutup penuh pada fase 22–28 HST (Hari ke-32 s.d. ke-38).",
        "rekomendasi_visual": "Tanaman telah mencapai kriteria lebar dan warna daun siap panen. Lakukan pemanenan segera."
    }
}

_cnn_model = None
_species_cnn_model = None


def get_cnn_model():
    """Memuat model CNN 4-Blok (PakcoyCNN) untuk kematangan, lebar daun (cm), & warna daun."""
    global _cnn_model
    if _cnn_model is None and os.path.exists(CNN_MODEL_PATH):
        try:
            m = PakcoyCNN(num_classes=3)
            m.load_state_dict(torch.load(CNN_MODEL_PATH, map_location="cpu"))
            m.eval()
            _cnn_model = m
        except Exception:
            _cnn_model = None
    return _cnn_model


def get_species_cnn_model():
    """Memuat model CNN 4-Blok Verifikasi Spesies (Pakcoy vs Seledri vs Bayam vs Non-Pakcoy)."""
    global _species_cnn_model
    if _species_cnn_model is None and os.path.exists(SPECIES_CNN_PATH):
        try:
            m = PakcoyCNN(num_classes=len(SPECIES_CLASSES))
            m.load_state_dict(torch.load(SPECIES_CNN_PATH, map_location="cpu"))
            m.eval()
            _species_cnn_model = m
        except Exception:
            _species_cnn_model = None
    return _species_cnn_model


def generate_gradcam_overlay(img_orig: Image.Image, cnn_model=None, pred_idx: int = 0):
    """Menghasilkan overlay peta aktivasi spasial Grad-CAM dari lapisan conv4 CNN."""
    im_rgb = img_orig.convert("RGB").resize((224, 224))
    arr_vis = np.array(im_rgb, dtype=np.float32) / 255.0

    is_true_gradcam = False
    heatmap = None

    if cnn_model is not None:
        try:
            arr96 = np.array(img_orig.convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0
            arr96 = (arr96 - 0.5) / 0.5
            inp = torch.from_numpy(np.transpose(arr96, (2, 0, 1))).unsqueeze(0)
            inp.requires_grad_(True)

            cnn_model.zero_grad()
            logits = cnn_model(inp)
            score = logits[0, int(pred_idx)]
            score.backward()

            grads = cnn_model.get_activations_gradient()
            acts = cnn_model.get_activations()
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


def analyze_image_with_gradcam(img_input):
    """
    Analisis citra daun menggunakan arsitektur CNN 4-Blok:
    1. Verifikasi spesies CNN: Pakcoy vs Seledri vs Bayam vs Tanaman Non-Pakcoy Lainnya.
    2. Jika Pakcoy: klasifikasi 3 fase kematangan + prediksi lebar daun (cm) + analisis warna daun + Grad-CAM.
    3. Jika Seledri / Bayam / Non-Pakcoy: tolak sebagai Bukan Pakcoy dengan penjelasan morfologi + Grad-CAM.
    """
    if isinstance(img_input, str):
        img_orig = Image.open(img_input).convert("RGB")
    elif isinstance(img_input, Image.Image):
        img_orig = img_input.convert("RGB")
    else:
        img_orig = Image.open(img_input).convert("RGB")

    arr96 = np.array(img_orig.convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0
    arr96_norm = (arr96 - 0.5) / 0.5
    inp_t = torch.from_numpy(np.transpose(arr96_norm, (2, 0, 1))).unsqueeze(0)

    # Tahap 1: Verifikasi Spesies dengan CNN 4-Blok
    species_cnn = get_species_cnn_model()
    species_code = "Pakcoy"
    species_conf = 99.0
    species_probs_dict = {}
    species_idx = 0

    if species_cnn is not None:
        with torch.no_grad():
            sp_logits = species_cnn(inp_t)
            sp_probs = torch.softmax(sp_logits, dim=1).squeeze(0).numpy()
        species_idx = int(np.argmax(sp_probs))
        species_code = SPECIES_CLASSES[species_idx]
        species_conf = float(sp_probs[species_idx] * 100.0)
        species_probs_dict = {
            SPECIES_INFO[c]["name"].split(" — ")[0]: round(float(sp_probs[i]), 4)
            for i, c in enumerate(SPECIES_CLASSES)
        }

    is_pakcoy = (species_code == "Pakcoy")
    color_stats = measure_leaf_width_and_color(img_orig, class_name=None)

    # Jika terdeteksi Seledri / Bayam / Non-Pakcoy Lainnya
    if not is_pakcoy:
        gradcam_img, is_true_gradcam = generate_gradcam_overlay(img_orig, cnn_model=species_cnn, pred_idx=species_idx)
        sp_meta = SPECIES_INFO[species_code]
        biometrics = {
            "leaf_width_cm": 0.0,
            "leaf_color_label": color_stats["leaf_color_label"],
            "leaf_color_status": "Bukan Pakcoy",
            "leaf_color_exg": color_stats["leaf_color_exg"],
            "mean_rgb": (color_stats["mean_r"], color_stats["mean_g"], color_stats["mean_b"]),
            "mean_hsv": (color_stats["mean_h"], color_stats["mean_s"], color_stats["mean_v"]),
            "canopy_coverage_pct": round(color_stats["canopy_ratio"] * 100.0, 1),
            "estimated_cycle_range": "Tidak berlaku (Bukan Pakcoy)",
            "days_to_harvest": "-",
        }
        return {
            "is_pakcoy": False,
            "model_architecture": "Convolutional Neural Network (CNN Verifikasi Spesies) + Grad-CAM",
            "is_true_gradcam": is_true_gradcam,
            "species_code": species_code,
            "species_name": sp_meta["name"],
            "species_confidence": round(species_conf, 1),
            "species_probabilities": species_probs_dict,
            "predicted_class": species_code,
            "predicted_label": sp_meta["name"],
            "confidence": round(species_conf, 1),
            "probabilities": species_probs_dict,
            "visual_features": {
                "kondisi_daun": sp_meta["reason"],
                "bentuk_kanopi": "Morfologi tanaman teridentifikasi sebagai non-pakcoy oleh CNN.",
                "rekomendasi_visual": "Silakan unggah foto daun tanaman Pakcoy (Brassica rapa subsp. chinensis) untuk analisis lebar daun (cm) dan kematangan."
            },
            "biometrics": biometrics,
            "leaf_width_cm": 0.0,
            "leaf_color": {
                "label": color_stats["leaf_color_label"],
                "status": "Bukan Pakcoy",
                "exg": color_stats["leaf_color_exg"],
                "rgb": biometrics["mean_rgb"],
                "hsv": biometrics["mean_hsv"],
            },
            "gradcam_image": gradcam_img,
            "original_image": img_orig,
        }

    # Tahap 2: Jika Pakcoy -> Klasifikasi Kematangan + Lebar Daun (cm) + Warna Daun
    cnn_model = get_cnn_model()
    pred_idx = 0
    pred_class = "Masa_Pertumbuhan"
    confidence = 0.0
    probs = np.array([0.34, 0.33, 0.33], dtype=np.float32)
    cnn_leaf_width_cm = color_stats["leaf_width_cm"]
    cnn_color_exg = color_stats["leaf_color_exg"]

    if cnn_model is not None:
        with torch.no_grad():
            logits, pred_w, pred_exg = cnn_model.forward_with_traits(inp_t)
            probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
            cnn_leaf_width_cm = float(pred_w.squeeze().item())
            cnn_color_exg = float(pred_exg.squeeze().item())
        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx] * 100.0)

    final_leaf_width_cm = round(float(np.clip(0.75 * cnn_leaf_width_cm + 0.25 * color_stats["leaf_width_cm"], 1.8, 12.5)), 2)

    exg_val = round(float(0.5 * cnn_color_exg + 0.5 * color_stats["leaf_color_exg"]), 3)
    if exg_val < 0.14:
        warna_label = "Hijau Kekuningan (Indikasi Klorosis)"
        warna_status = "Perlu Perhatian"
    elif pred_class == "Masa_Pertumbuhan":
        warna_label = "Hijau Muda Segar (Fase Pertumbuhan)"
        warna_status = "Sehat / Optimal"
    elif pred_class == "Mendekati_Panen":
        warna_label = "Hijau Segar Merata (Fase Mendekati Panen)"
        warna_status = "Sehat / Optimal"
    else:
        warna_label = "Hijau Tua Pekat (Klorofil Tinggi / Siap Panen)"
        warna_status = "Optimal Panen"

    if pred_class == "Masa_Pertumbuhan":
        est_phase_days = "Hari ke-1 s.d. ke-22 (10 Hari Semai + 1–12 HST)"
        days_to_harvest = "16 – 28 hari lagi"
    elif pred_class == "Mendekati_Panen":
        est_phase_days = "Hari ke-23 s.d. ke-31 (13 – 21 HST)"
        days_to_harvest = "7 – 15 hari lagi"
    else:
        est_phase_days = "Hari ke-32 s.d. ke-38 (22 – 28 HST)"
        days_to_harvest = "Siap Panen (0 – 6 hari)"

    prob_dict = {CLASS_LABELS[c]: round(float(probs[i]), 4) for i, c in enumerate(CLASS_NAMES)}
    gradcam_img, is_true_gradcam = generate_gradcam_overlay(img_orig, cnn_model=cnn_model, pred_idx=pred_idx)

    biometrics = {
        "leaf_width_cm": final_leaf_width_cm,
        "leaf_color_label": warna_label,
        "leaf_color_status": warna_status,
        "leaf_color_exg": exg_val,
        "mean_rgb": (color_stats["mean_r"], color_stats["mean_g"], color_stats["mean_b"]),
        "mean_hsv": (color_stats["mean_h"], color_stats["mean_s"], color_stats["mean_v"]),
        "canopy_coverage_pct": round(color_stats["canopy_ratio"] * 100.0, 1),
        "estimated_cycle_range": est_phase_days,
        "days_to_harvest": days_to_harvest,
    }

    return {
        "is_pakcoy": True,
        "model_architecture": "Convolutional Neural Network (PakcoyCNN 4-Blok) + Grad-CAM",
        "is_true_gradcam": is_true_gradcam,
        "species_code": "Pakcoy",
        "species_name": SPECIES_INFO["Pakcoy"]["name"],
        "species_confidence": round(species_conf, 1),
        "species_probabilities": species_probs_dict,
        "predicted_class": pred_class,
        "predicted_label": CLASS_LABELS[pred_class],
        "confidence": round(confidence, 1),
        "probabilities": prob_dict,
        "visual_features": DESCRIPTIONS[pred_class],
        "biometrics": biometrics,
        "leaf_width_cm": final_leaf_width_cm,
        "leaf_color": {
            "label": warna_label,
            "status": warna_status,
            "exg": exg_val,
            "rgb": biometrics["mean_rgb"],
            "hsv": biometrics["mean_hsv"],
        },
        "gradcam_image": gradcam_img,
        "original_image": img_orig,
    }
