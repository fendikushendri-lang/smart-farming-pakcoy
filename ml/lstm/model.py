import torch
import torch.nn as nn


class PakcoyMultivariateLSTM(nn.Module):
    """
    Multivariate LSTM 2-Lapis dengan Koneksi Residual untuk Peramalan 4 Hari ke Depan
    (12 langkah @ 8 jam = 96 jam) pada budidaya pakcoy media tanah.
    Input: [soil_moisture, temperature, ph_level, leaf_width, maturity_level] (5 fitur)
    Sequence input: 12 langkah historis (4 hari terakhir)
    Output: 12 langkah x 5 fitur ke depan (4 hari ke depan)
    """
    def __init__(self, input_size=5, hidden_size=64, num_layers=2, output_steps=12, output_features=5, dropout=0.2):
        super(PakcoyMultivariateLSTM, self).__init__()
        self.output_steps = output_steps
        self.output_features = output_features

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_steps * output_features)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        _, (hn, _) = self.lstm(x)
        last_hidden = hn[-1]
        delta = self.fc(last_hidden).view(-1, self.output_steps, self.output_features)
        # Residual dari titik pengamatan terakhir menjaga kestabilan tren biologis & siklik
        last_obs = x[:, -1:, :self.output_features]
        return last_obs + delta
