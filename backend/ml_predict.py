import logging
import os

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ==============================
# Load Model & Scaler saat Startup
# ==============================
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "lstm_model.h5")
scaler_path = os.path.join(base_dir, "scaler.pkl")
rf_model_path = os.path.join(base_dir, "rf_flood_classifier.pkl")

lstm_model = None
scaler = None
rf_model = None

# Load LSTM model & scaler dengan error handling
try:
    import tensorflow as tf
    from tensorflow.keras.losses import MeanSquaredError
    from tensorflow.keras.models import load_model

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        custom_objects = {"mse": MeanSquaredError()}
        lstm_model = load_model(model_path, custom_objects=custom_objects)
        scaler = joblib.load(scaler_path)
        logger.info("LSTM model & scaler loaded successfully.")
    else:
        logger.warning("File LSTM model atau scaler tidak ditemukan di: %s", base_dir)
except ImportError:
    logger.warning("TensorFlow tidak tersedia — LSTM prediction dinonaktifkan.")
except Exception as e:
    logger.error("Gagal memuat LSTM model: %s", e)

# Load Random Forest model dengan error handling
try:
    if os.path.exists(rf_model_path):
        rf_model = joblib.load(rf_model_path)
        logger.info("Random Forest model loaded successfully.")
    else:
        logger.warning("File Random Forest model tidak ditemukan di: %s", base_dir)
except Exception as e:
    logger.error("Gagal memuat Random Forest model: %s", e)

# ==============================
# Konfigurasi Fitur
# ==============================
selected_features = ["suhu_celsius", "featureX", "featureY"]
window_size = 5


# ==============================
# Prediction Functions
# ==============================

def prepare_input(data: pd.DataFrame) -> np.ndarray:
    """Mempersiapkan data input untuk prediksi LSTM."""
    if lstm_model is None or scaler is None:
        raise RuntimeError("LSTM model atau scaler belum dimuat dengan benar.")

    if not all(feature in data.columns for feature in selected_features):
        missing_cols = [f for f in selected_features if f not in data.columns]
        raise ValueError(f"Kolom berikut tidak ada: {missing_cols}")

    data_filtered = data[selected_features]
    scaled = scaler.transform(data_filtered)

    if len(scaled) < window_size:
        raise ValueError(f"Butuh minimal {window_size} baris data, hanya ada {len(scaled)}.")

    X_input = scaled[-window_size:]
    X_input = np.expand_dims(X_input, axis=0)
    return X_input


def predict_lstm(data: pd.DataFrame) -> float:
    """Prediksi waktu surut banjir menggunakan LSTM model."""
    X_input = prepare_input(data)
    y_pred = lstm_model.predict(X_input, verbose=0)
    return float(y_pred[0][0])


def predict_flood(data: pd.DataFrame) -> int:
    """Prediksi banjir (0/1) menggunakan Random Forest model."""
    if rf_model is None:
        raise RuntimeError("Random Forest model belum dimuat dengan benar.")
    prediction = rf_model.predict(data)
    return int(prediction[0])