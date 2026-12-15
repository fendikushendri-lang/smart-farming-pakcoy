import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualBranchCNN4(nn.Module):
    """
    Cabang Visual (4-Layer CNN):
    Mengekstrak citra daun pakcoy (RGB 96x96) melalui 4 blok konvolusi (3->32->64->128->256)
    menjadi vektor fitur numerik representasi warna & morfologi daun (visual_dim=64),
    sekaligus mengestimasi dimensi lebar daun (cm) dan indeks warna daun (ExG)
    dengan dukungan kait Grad-CAM pada lapisan conv4.
    """
    def __init__(self, visual_dim=64):
        super().__init__()
        # Block 1: Tepi daun, kontur dasar, gradasi hijau awal
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # Block 2: Tekstur permukaan daun, urat daun, kecerahan warna
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # Block 3: Morfologi daun sendok, kerapatan roset, proporsi lebar daun
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        # Block 4: Fitur semantik kematangan + target Grad-CAM
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.25)
        self.fc_embed = nn.Linear(256, visual_dim)

        # Estimasi dimensi lebar daun (cm) & indeks warna daun (ExG) dari fitur visual
        self.fc_leaf_width = nn.Linear(visual_dim, 1)
        self.fc_leaf_color = nn.Linear(visual_dim, 1)
        self.fc_stage_aux = nn.Linear(visual_dim, 3)

        self.gradients = None
        self.activations = None

    def activations_hook(self, grad):
        self.gradients = grad

    def forward(self, img_x):
        x = self.pool1(F.relu(self.bn1(self.conv1(img_x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = F.relu(self.bn4(self.conv4(x)))
        self.activations = x
        if x.requires_grad:
            x.register_hook(self.activations_hook)
        x = self.pool4(x)
        x = torch.flatten(self.global_pool(x), 1)
        v_embed = F.relu(self.fc_embed(self.dropout(x)))

        leaf_width_cm = 1.5 + 11.5 * torch.sigmoid(self.fc_leaf_width(v_embed)).squeeze(-1)
        leaf_color_exg = 0.05 + 0.50 * torch.sigmoid(self.fc_leaf_color(v_embed)).squeeze(-1)
        stage_logits = self.fc_stage_aux(v_embed)
        return v_embed, leaf_width_cm, leaf_color_exg, stage_logits

    def get_activations_gradient(self):
        return self.gradients

    def get_activations(self):
        return self.activations


class SensorBranchEncoder(nn.Module):
    """
    Cabang Telemetri Sensor (Deret Angka):
    Memproyeksikan deret angka pembacaan sensor media tanah
    [soil_moisture, temperature, ph_level, leaf_width, maturity_level, sin_h, cos_h]
    menjadi vektor fitur numerik per langkah waktu (sensor_dim=32).
    """
    def __init__(self, sensor_in_dim=7, sensor_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sensor_in_dim, 48),
            nn.ReLU(),
            nn.Linear(48, sensor_dim),
            nn.ReLU(),
        )

    def forward(self, sensor_seq):
        # sensor_seq: (B, T, sensor_in_dim) -> (B, T, sensor_dim)
        return self.net(sensor_seq)


class MultimodalCNNLSTMFusion(nn.Module):
    """
    Arsitektur Fusi Multimodal CNN-LSTM untuk Estimasi Dimensi Daun dan
    Pemodelan Kematangan Pakcoy secara Spatiotemporal:
      1. Cabang Visual (CNN 4 Lapisan) -> visual_embed (64) + estimasi lebar daun (cm)
      2. Cabang Sensor (Deret Angka)   -> sensor_embed (T x 32)
      3. Lapisan Fusi (Concatenation)  -> concat([visual_embed, sensor_embed]) = (T x 96) -> fused (T x 64)
      4. Pemodelan Temporal (LSTM)     -> prediksi 4 hari ke depan (12 langkah x 5 variabel)
                                          + klasifikasi kematangan multimodal (3 kelas)
                                          + estimasi dimensi lebar daun terfusi (cm)
    """
    def __init__(
        self,
        sensor_in_dim=7,
        visual_dim=64,
        sensor_dim=32,
        fusion_dim=64,
        lstm_hidden=96,
        lstm_layers=2,
        output_steps=12,
        output_features=5,
        num_classes=3,
        dropout=0.15,
    ):
        super().__init__()
        self.output_steps = output_steps
        self.output_features = output_features
        self.visual_dim = visual_dim
        self.sensor_dim = sensor_dim
        self.fusion_dim = fusion_dim

        # 1. Cabang Visual (4-Layer CNN)
        self.visual_branch = VisualBranchCNN4(visual_dim=visual_dim)

        # 2. Cabang Sensor (Deret Angka)
        self.sensor_branch = SensorBranchEncoder(sensor_in_dim=sensor_in_dim, sensor_dim=sensor_dim)

        # 3. Lapisan Fusi Eksplisit (Feature Fusion / Concatenation Layer)
        # Proyeksi fitur visual (64 -> 16) agar seimbang dengan deret sensor (32 + 7 skip)
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, 16),
            nn.ReLU(),
        )
        self.fusion_layer = nn.Sequential(
            nn.Linear(16 + sensor_dim + sensor_in_dim, fusion_dim),
            nn.ReLU(),
        )

        # 4. Pemodelan Temporal Spatiotemporal (LSTM 2-Lapis)
        self.lstm = nn.LSTM(
            input_size=fusion_dim + sensor_in_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # Kepala Prediksi Temporal 4 Hari ke Depan (Residual Multi-Step)
        self.forecast_head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden),
            nn.ReLU(),
            nn.Linear(lstm_hidden, output_steps * output_features),
        )

        # Kepala Klasifikasi Kematangan Multimodal (3 Kelas)
        self.maturity_classifier = nn.Sequential(
            nn.Linear(lstm_hidden + visual_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

        # Kepala Estimasi Dimensi Lebar Daun Terfusi (cm)
        self.fused_width_head = nn.Sequential(
            nn.Linear(lstm_hidden + visual_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, img_x, sensor_seq):
        """
        img_x: (B, 3, 96, 96)
        sensor_seq: (B, T=12, sensor_in_dim=7)
        """
        B, T, _ = sensor_seq.shape

        # 1. Ekstraksi fitur visual dari Cabang CNN 4 Lapisan
        v_embed, vis_width_cm, vis_color_exg, vis_stage_logits = self.visual_branch(img_x)

        # 2. Ekstraksi fitur numerik dari Cabang Sensor
        s_embed = self.sensor_branch(sensor_seq)  # (B, T, sensor_dim)

        # 3. Lapisan Fusi (Concatenation): menyatukan vektor visual & sensor secara seimbang
        v_compact = self.visual_proj(v_embed).unsqueeze(1).expand(B, T, 16)
        concat_vec = torch.cat([v_compact, s_embed, sensor_seq], dim=-1)
        fused_seq = self.fusion_layer(concat_vec)  # (B, T, fusion_dim)

        # 4. Pemodelan Temporal (LSTM) dengan preservasi sinyal diurnal sensor
        lstm_in = torch.cat([fused_seq, sensor_seq], dim=-1)
        _, (hn, _) = self.lstm(lstm_in)
        temporal_ctx = hn[-1]  # (B, lstm_hidden)

        # Prediksi 4 hari ke depan (koneksi residual dari pengamatan sensor terakhir)
        delta = self.forecast_head(temporal_ctx).view(B, self.output_steps, self.output_features)
        last_sensor = sensor_seq[:, -1:, :self.output_features]
        forecast_4d = last_sensor + delta

        # Representasi fusi akhir untuk klasifikasi kematangan & dimensi lebar daun
        joint_repr = torch.cat([temporal_ctx, v_embed], dim=-1)
        stage_logits = self.maturity_classifier(joint_repr)
        fused_width_cm = 1.5 + 11.5 * torch.sigmoid(self.fused_width_head(joint_repr)).squeeze(-1)

        return {
            "forecast_4d": forecast_4d,
            "stage_logits": stage_logits,
            "fused_width_cm": fused_width_cm,
            "visual_width_cm": vis_width_cm,
            "visual_color_exg": vis_color_exg,
            "visual_stage_logits": vis_stage_logits,
            "visual_embed": v_embed,
            "fused_seq": fused_seq,
            "temporal_ctx": temporal_ctx,
        }
