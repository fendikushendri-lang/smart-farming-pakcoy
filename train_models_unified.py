"""
Skrip pelatihan terpadu hanya untuk model utama CNN (lebar & warna daun)
dan Multivariate LSTM (horizon 4 hari ke depan pada media tanah).
"""
from ml.cnn.train_pakcoy_cnn import train_full_cnn
from ml.lstm.train import train_lstm


if __name__ == "__main__":
    train_full_cnn(epochs=25)
    train_lstm()
