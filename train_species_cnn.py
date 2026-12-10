"""
Melatih model CNN 4-Blok Verifikasi Spesies (Pakcoy vs Seledri vs Bayam vs Non-Pakcoy Lainnya)
agar sistem dapat membedakan dengan tegas Seledri, Bayam, dan tanaman lain bukan Pakcoy.
"""
import os
import sys
import json
import glob
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.cnn.model import PakcoyCNN

IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")
MODELS_DIR = os.path.join(BASE_DIR, "models")
SPECIES_CLASSES = ["Pakcoy", "Seledri", "Bayam", "Non_Pakcoy_Lainnya"]


def _aug_image(img: Image.Image, rng: random.Random) -> Image.Image:
    im = img.copy()
    if rng.random() > 0.5:
        im = ImageOps.mirror(im)
    im = im.rotate(rng.uniform(-18, 18), resample=Image.BILINEAR)
    w, h = im.size
    frac = rng.uniform(0.84, 1.0)
    nw, nh = int(w * frac), int(h * frac)
    x0 = rng.randint(0, max(0, w - nw))
    y0 = rng.randint(0, max(0, h - nh))
    im = im.crop((x0, y0, x0 + nw, y0 + nh)).resize((96, 96), Image.BILINEAR)
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.88, 1.12))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.90, 1.12))
    return im


def _to_tensor_arr(im: Image.Image) -> np.ndarray:
    arr = np.array(im.convert("RGB").resize((96, 96), Image.BILINEAR), dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))


def _collect_files(folders):
    out = []
    for folder in folders:
        if os.path.isdir(folder):
            for f in sorted(glob.glob(os.path.join(folder, "*"))):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    out.append(f)
    return out


def train_species_cnn(target_per_class=260, epochs=22):
    rng = random.Random(42)
    np.random.seed(42)
    torch.manual_seed(42)

    class_folders = {
        "Pakcoy": [
            os.path.join(IMAGES_DIR, "Masa_Pertumbuhan"),
            os.path.join(IMAGES_DIR, "Mendekati_Panen"),
            os.path.join(IMAGES_DIR, "Siap_Panen"),
        ],
        "Seledri": [
            os.path.join(IMAGES_DIR, "non_pakcoy", "Seledri"),
        ],
        "Bayam": [
            os.path.join(IMAGES_DIR, "non_pakcoy", "Bayam"),
            os.path.join(IMAGES_DIR, "non_pakcoy", "Bibit_Bayam"),
            os.path.join(IMAGES_DIR, "non_pakcoy", "Daun_Bayam"),
        ],
        "Non_Pakcoy_Lainnya": [
            os.path.join(IMAGES_DIR, "non_pakcoy", "Bibit_Selada"),
            os.path.join(IMAGES_DIR, "non_pakcoy", "Daun_Selada"),
            os.path.join(IMAGES_DIR, "non_pakcoy", "Selada"),
            os.path.join(IMAGES_DIR, "non_pakcoy", "Daun_Lainnya"),
        ],
    }

    X_list, y_list = [], []
    for cls_idx, cls_name in enumerate(SPECIES_CLASSES):
        files = _collect_files(class_folders[cls_name])
        print(f"  [{cls_name:18s}] Sumber asli: {len(files)} foto")
        imgs_cache = []
        for f in files:
            try:
                im = Image.open(f).convert("RGB").resize((128, 128), Image.BILINEAR)
                imgs_cache.append((f, im))
            except Exception:
                continue

        # 1. Masukkan semua foto asli (beri bobot ekstra pada foto user_*)
        count = 0
        for f, im in imgs_cache:
            X_list.append(_to_tensor_arr(im))
            y_list.append(cls_idx)
            count += 1
            if "user_" in os.path.basename(f):
                for _ in range(8):
                    X_list.append(_to_tensor_arr(_aug_image(im, rng)))
                    y_list.append(cls_idx)
                    count += 1

        # 2. Lengkapi hingga target_per_class dengan augmentasi seimbang
        idx = 0
        while count < target_per_class and imgs_cache:
            _, im = imgs_cache[idx % len(imgs_cache)]
            idx += 1
            X_list.append(_to_tensor_arr(_aug_image(im, rng)))
            y_list.append(cls_idx)
            count += 1

    X = torch.from_numpy(np.array(X_list, dtype=np.float32))
    y = torch.from_numpy(np.array(y_list, dtype=np.int64))
    print(f"Total dataset latih CNN Verifikasi Spesies: {len(y)} citra")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PakcoyCNN(num_classes=len(SPECIES_CLASSES)).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

    print(f"=== MELATIH CNN VERIFIKASI SPESIES ({epochs} EPOCH) ===")
    for epoch in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            if random.random() > 0.5:
                bx = torch.flip(bx, dims=[3])
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(dim=1) == by).sum().item())
            total += len(by)
        scheduler.step()
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Epoch [{epoch:02d}/{epochs}] - Acc: {correct / total * 100:.2f}%")

    os.makedirs(MODELS_DIR, exist_ok=True)
    out_path = os.path.join(MODELS_DIR, "cnn_species_pakcoy.pt")
    torch.save(model.state_dict(), out_path)

    model.eval()
    with torch.no_grad():
        fit_acc = float((model(X.to(device)).argmax(dim=1).cpu() == y).float().mean().item())

    meta = {
        "model_type": "Convolutional Neural Network (CNN Verifikasi Spesies 4-Kelas)",
        "classes": SPECIES_CLASSES,
        "total_samples": int(len(y)),
        "train_accuracy": round(fit_acc, 4),
    }
    with open(os.path.join(MODELS_DIR, "species_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Model CNN Verifikasi Spesies tersimpan di {out_path} (Fit Acc={fit_acc*100:.2f}%)")


if __name__ == "__main__":
    train_species_cnn()
