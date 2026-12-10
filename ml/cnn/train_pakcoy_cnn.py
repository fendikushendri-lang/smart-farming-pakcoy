import os
import sys
import json
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.cnn.model import PakcoyCNN

IMG_1600_DIR = os.path.join(BASE_DIR, "data", "images_1600")
MODELS_DIR = os.path.join(BASE_DIR, "models")
CLASSES = ["Masa_Pertumbuhan", "Mendekati_Panen", "Siap_Panen"]


def train_full_cnn(epochs=25):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    meta_path = os.path.join(IMG_1600_DIR, "metadata.csv")
    df_meta = pd.read_csv(meta_path)
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}

    X, y_cls, y_w, y_col = [], [], [], []
    for _, row in df_meta.iterrows():
        fpath = os.path.join(IMG_1600_DIR, row["filename"])
        arr = np.array(Image.open(fpath).convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        X.append(np.transpose(arr, (2, 0, 1)))
        y_cls.append(class_to_idx[row["class"]])
        y_w.append(float(row["leaf_width_cm"]))
        y_col.append(float(row["leaf_color_exg"]))

    X = torch.from_numpy(np.array(X, dtype=np.float32))
    y_cls = torch.from_numpy(np.array(y_cls, dtype=np.int64))
    y_w = torch.from_numpy(np.array(y_w, dtype=np.float32))
    y_col = torch.from_numpy(np.array(y_col, dtype=np.float32))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PakcoyCNN(num_classes=len(CLASSES)).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    loader = DataLoader(TensorDataset(X, y_cls, y_w, y_col), batch_size=32, shuffle=True)

    print(f"=== MELATIH MODEL CNN PRODUKSI (1.600 CITRA DAUN PAKCOY, {epochs} EPOCH) ===")
    for epoch in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for bx, by_c, by_w, by_col in loader:
            bx, by_c, by_w, by_col = bx.to(device), by_c.to(device), by_w.to(device), by_col.to(device)
            if random.random() > 0.5:
                bx = torch.flip(bx, dims=[3])
            optimizer.zero_grad()
            logits, pred_w, pred_col = model.forward_with_traits(bx)
            loss = ce_loss(logits, by_c) + 0.15 * mse_loss(pred_w, by_w) + 0.5 * mse_loss(pred_col, by_col)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(dim=1) == by_c).sum().item())
            total += len(by_c)
        scheduler.step()
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Epoch [{epoch:02d}/{epochs}] - Train Acc: {correct / total * 100:.2f}%")

    os.makedirs(MODELS_DIR, exist_ok=True)
    out_path = os.path.join(MODELS_DIR, "cnn_pakcoy_pytorch.pt")
    torch.save(model.state_dict(), out_path)

    model.eval()
    with torch.no_grad():
        logits, pred_w, pred_col = model.forward_with_traits(X.to(device))
        fit_acc = float((logits.argmax(dim=1).cpu() == y_cls).float().mean().item())
        w_mae = float(torch.abs(pred_w.cpu() - y_w).mean().item())

    metrics = {
        "model_type": "Convolutional Neural Network (PakcoyCNN 4-Blok + Grad-CAM)",
        "classes": CLASSES,
        "total_samples": int(len(y_cls)),
        "train_accuracy": round(fit_acc, 4),
        "leaf_width_mae_cm": round(w_mae, 4),
    }
    with open(os.path.join(MODELS_DIR, "cnn_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Model CNN produksi tersimpan di {out_path} (Fit Acc={fit_acc*100:.2f}%, MAE Lebar Daun={w_mae:.2f} cm)")


if __name__ == "__main__":
    train_full_cnn(epochs=25)
