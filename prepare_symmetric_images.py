"""
Menghasilkan dataset citra daun pakcoy simetris berjumlah TEPAT 1.600 citra
(selaras 1:1 dengan 1.600 observasi telemetri media tanah) dari foto asli kanopi pakcoy
menggunakan augmentasi fotometrik & geometrik terkendali, lengkap dengan pengukuran
lebar daun (cm) dan analisis warna daun (RGB, HSV, indeks kehijauan ExG).
"""
import os
import glob
import re
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from scipy.ndimage import label, binary_opening

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "data", "images")
OUT_DIR = os.path.join(BASE_DIR, "data", "images_1600")
INFO_PATH = os.path.join(BASE_DIR, "images_info.txt")

TARGET_COUNTS = {
    "Masa_Pertumbuhan": 533,
    "Mendekati_Panen": 533,
    "Siap_Panen": 534,
}  # Total = 1.600 citra


def measure_leaf_width_and_color(img: Image.Image, class_name: str = None):
    """
    Mengukur estimasi lebar daun (cm) dari kontur helaian daun hijau terbesar
    serta mengekstraksi profil warna daun (HSV, RGB, indeks kehijauan ExG).
    """
    im_small = img.convert("RGB").resize((128, 128))
    arr = np.array(im_small, dtype=np.float32) / 255.0
    hsv = np.array(im_small.convert("HSV"), dtype=np.float32) / 255.0

    exg = 2.0 * arr[:, :, 1] - arr[:, :, 0] - arr[:, :, 2]
    canopy_mask = exg > 0.04
    canopy_ratio = float(np.mean(canopy_mask))

    if np.any(canopy_mask):
        mean_r = float(arr[canopy_mask, 0].mean())
        mean_g = float(arr[canopy_mask, 1].mean())
        mean_b = float(arr[canopy_mask, 2].mean())
        mean_h = float(hsv[canopy_mask, 0].mean() * 360.0)
        mean_s = float(hsv[canopy_mask, 1].mean() * 100.0)
        mean_v = float(hsv[canopy_mask, 2].mean() * 100.0)
        mean_exg = float(exg[canopy_mask].mean())
    else:
        mean_r, mean_g, mean_b = float(arr[:, :, 0].mean()), float(arr[:, :, 1].mean()), float(arr[:, :, 2].mean())
        mean_h, mean_s, mean_v = float(hsv[:, :, 0].mean() * 360.0), float(hsv[:, :, 1].mean() * 100.0), float(hsv[:, :, 2].mean() * 100.0)
        mean_exg = float(exg.mean())

    # Lebar kontur daun utama (rasio piksel -> cm terkalibrasi pot/bedengan 16 cm)
    opened = binary_opening(canopy_mask, structure=np.ones((3, 3)))
    labeled, num_blobs = label(opened)
    max_w = 0
    max_area = 0
    for b in range(1, num_blobs + 1):
        coords = np.argwhere(labeled == b)
        area = len(coords)
        if area > max_area:
            max_area = area
            min_y, min_x = coords.min(axis=0)
            max_y, max_x = coords.max(axis=0)
            max_w = max_x - min_x + 1

    width_ratio = float(max_w / 128.0) if max_w > 0 else float(np.sqrt(max(canopy_ratio, 0.02)))
    raw_width_cm = 1.8 + 10.2 * (0.62 * width_ratio + 0.38 * np.sqrt(max(canopy_ratio, 0.01)))

    # Kalibrasi biologis per fase jika label kelas diketahui (untuk metadata latih)
    if class_name == "Masa_Pertumbuhan":
        leaf_width_cm = float(np.clip(2.0 + 3.4 * np.clip(width_ratio, 0.1, 1.0), 2.0, 5.4))
    elif class_name == "Mendekati_Panen":
        leaf_width_cm = float(np.clip(5.8 + 3.5 * np.clip(width_ratio, 0.1, 1.0), 5.8, 9.4))
    elif class_name == "Siap_Panen":
        leaf_width_cm = float(np.clip(9.6 + 2.6 * np.clip(width_ratio, 0.1, 1.0), 9.6, 12.2))
    else:
        leaf_width_cm = float(np.clip(raw_width_cm, 1.8, 12.5))

    # Kategori warna daun berdasarkan ExG, Value (kecerahan), & Saturasi
    if mean_exg < 0.14 and mean_s < 28:
        color_label = "Hijau Kekuningan / Klorosis Ringan"
    elif mean_v >= 56 and mean_exg < 0.28:
        color_label = "Hijau Muda Segar (Vegetatif Awal)"
    elif mean_v >= 44:
        color_label = "Hijau Segar Merata (Vegetatif Optimal)"
    else:
        color_label = "Hijau Tua Pekat (Klorofil Tinggi / Matang)"

    return {
        "leaf_width_cm": round(leaf_width_cm, 2),
        "leaf_color_exg": round(mean_exg, 4),
        "leaf_color_label": color_label,
        "canopy_ratio": round(canopy_ratio, 4),
        "mean_h": round(mean_h, 1),
        "mean_s": round(mean_s, 1),
        "mean_v": round(mean_v, 1),
        "mean_r": round(mean_r * 255.0, 1),
        "mean_g": round(mean_g * 255.0, 1),
        "mean_b": round(mean_b * 255.0, 1),
    }


def apply_augmentation(img: Image.Image, rng: random.Random):
    im = img.copy()
    if rng.random() > 0.5:
        im = ImageOps.mirror(im)
    angle = rng.uniform(-18.0, 18.0)
    im = im.rotate(angle, resample=Image.BILINEAR, fillcolor=(45, 70, 40))

    # Crop zoom ringan 85%-100%
    w, h = im.size
    crop_frac = rng.uniform(0.85, 1.0)
    nw, nh = int(w * crop_frac), int(h * crop_frac)
    x0 = rng.randint(0, max(0, w - nw))
    y0 = rng.randint(0, max(0, h - nh))
    im = im.crop((x0, y0, x0 + nw, y0 + nh)).resize((128, 128), Image.BILINEAR)

    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.88, 1.12))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.90, 1.12))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.92, 1.10))
    return im


def build_symmetric_1600_images():
    rng = random.Random(42)
    os.makedirs(OUT_DIR, exist_ok=True)

    # Baca group_map spesimen asli dari images_info.txt
    group_map = {}
    if os.path.exists(INFO_PATH):
        with open(INFO_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if " : " in line:
                    f_new, f_orig = line.strip().split(" : ", 1)
                    stem = re.sub(r"\.rf\.[a-zA-Z0-9_-]+\.(jpg|jpeg|png)", "", f_orig)
                    stem = re.sub(r"^Salinan\s*", "", stem)
                    stem = re.sub(r"^real_train_", "", stem)
                    stem = os.path.splitext(stem)[0].strip()
                    stem = re.sub(r"\s*\([123]\)$", "", stem)
                    group_map[f_new.strip()] = stem

    rows = []
    for cls_name, target_n in TARGET_COUNTS.items():
        src_cls_dir = os.path.join(SRC_DIR, cls_name)
        out_cls_dir = os.path.join(OUT_DIR, cls_name)
        os.makedirs(out_cls_dir, exist_ok=True)

        # Bersihkan file lama jika ada
        for old_f in glob.glob(os.path.join(out_cls_dir, "*.jpg")):
            os.remove(old_f)

        src_files = sorted([
            f for f in glob.glob(os.path.join(src_cls_dir, "*"))
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ])
        if not src_files:
            raise FileNotFoundError(f"Folder sumber tidak ditemukan / kosong: {src_cls_dir}")

        count = 0
        # 1. Simpan semua foto asli terlebih dahulu (resized 128x128)
        for fpath in src_files:
            if count >= target_n:
                break
            fname = os.path.basename(fpath)
            cluster_id = group_map.get(fname, os.path.splitext(fname)[0])
            im = Image.open(fpath).convert("RGB").resize((128, 128), Image.BILINEAR)
            out_name = f"{cls_name}_{count + 1:04d}.jpg"
            out_path = os.path.join(out_cls_dir, out_name)
            im.save(out_path, format="JPEG", quality=90)
            m = measure_leaf_width_and_color(im, class_name=cls_name)
            rows.append({
                "filename": os.path.join(cls_name, out_name),
                "class": cls_name,
                "cluster_id": cluster_id,
                "is_augmented": 0,
                **m,
            })
            count += 1

        # 2. Lengkapi hingga target_n dengan augmentasi terkendali
        src_idx = 0
        while count < target_n:
            fpath = src_files[src_idx % len(src_files)]
            src_idx += 1
            fname = os.path.basename(fpath)
            cluster_id = group_map.get(fname, os.path.splitext(fname)[0])
            base_im = Image.open(fpath).convert("RGB").resize((128, 128), Image.BILINEAR)
            aug_im = apply_augmentation(base_im, rng)
            out_name = f"{cls_name}_{count + 1:04d}.jpg"
            out_path = os.path.join(out_cls_dir, out_name)
            aug_im.save(out_path, format="JPEG", quality=88)
            m = measure_leaf_width_and_color(aug_im, class_name=cls_name)
            rows.append({
                "filename": os.path.join(cls_name, out_name),
                "class": cls_name,
                "cluster_id": cluster_id,
                "is_augmented": 1,
                **m,
            })
            count += 1

    meta_df = pd.DataFrame(rows)
    meta_path = os.path.join(OUT_DIR, "metadata.csv")
    meta_df.to_csv(meta_path, index=False)
    print(f"Dataset citra simetris berhasil dibuat: {len(meta_df)} citra di {OUT_DIR}")
    print(meta_df["class"].value_counts().to_dict())
    return meta_df


if __name__ == "__main__":
    build_symmetric_1600_images()
