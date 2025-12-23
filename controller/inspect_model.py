import joblib
import tensorflow as tf
import numpy as np

try:
    scaler = joblib.load("scaler.pkl")
    print(f"Scaler expected features: {getattr(scaler, 'n_features_in_', 'Unknown')}")
except Exception as e:
    print(f"Error loading scaler: {e}")

try:
    model = tf.keras.models.load_model("model.h5")
    print(f"Model input shape: {model.input_shape}")
except Exception as e:
    print(f"Error loading model: {e}")
