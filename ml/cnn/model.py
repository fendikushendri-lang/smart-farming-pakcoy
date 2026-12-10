import torch
import torch.nn as nn
import torch.nn.functional as F


class PakcoyCNN(nn.Module):
    """
    Arsitektur Convolutional Neural Network (CNN) 4-Blok untuk Klasifikasi
    Kematangan Pakcoy Media Tanah berdasarkan Lebar Daun (cm) dan Warna Daun:
    - Masa_Pertumbuhan
    - Mendekati_Panen
    - Siap_Panen
    Dilengkapi kepala prediksi lebar daun (cm) & indeks warna daun (ExG)
    serta kait Grad-CAM pada lapisan conv4.
    """
    def __init__(self, num_classes=3):
        super(PakcoyCNN, self).__init__()

        # Block 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        # Block 4 (Target layer for Grad-CAM)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)

        # Global Pooling & Shared Representation
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(256, 64)

        # Classification Head (3 Kelas Kematangan)
        self.fc2 = nn.Linear(64, num_classes)

        # Auxiliary Regression Head: [leaf_width_cm_norm, leaf_color_exg]
        self.fc_traits = nn.Linear(64, 2)

        # Gradient holders for Grad-CAM
        self.gradients = None
        self.activations = None

    def activations_hook(self, grad):
        self.gradients = grad

    def _extract_features(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)

        x = F.relu(self.bn4(self.conv4(x)))
        self.activations = x
        if x.requires_grad:
            x.register_hook(self.activations_hook)

        x = self.pool4(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        feat = F.relu(self.fc1(x))
        return feat

    def forward(self, x):
        feat = self._extract_features(x)
        return self.fc2(feat)

    def forward_with_traits(self, x):
        feat = self._extract_features(x)
        logits = self.fc2(feat)
        traits = self.fc_traits(feat)
        # traits[:, 0] -> lebar daun (cm) dalam rentang [1.5, 13.0]
        # traits[:, 1] -> indeks warna daun ExG dalam rentang [0.05, 0.55]
        leaf_width_cm = 1.5 + 11.5 * torch.sigmoid(traits[:, 0])
        leaf_color_exg = 0.05 + 0.50 * torch.sigmoid(traits[:, 1])
        return logits, leaf_width_cm, leaf_color_exg

    def get_activations_gradient(self):
        return self.gradients

    def get_activations(self):
        return self.activations
