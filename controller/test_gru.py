# Test script for the trained GRU model
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import os

LOOKBACK = 10
MODEL_FILE = "model.h5"
SCALER_FILE = "scaler.pkl"
TRAIN_FILE = "logs/training_data.csv"

def load_data():
    if not os.path.exists(TRAIN_FILE):
        print(f"❌ Error: {TRAIN_FILE} not found.")
        return None, None
    df = pd.read_csv(TRAIN_FILE)
    features = [
        "density_N", "density_S", "density_E", "density_W",
        "queue_N", "queue_S", "queue_E", "queue_W",
        "speed_N", "speed_S", "speed_E", "speed_W"
    ]
    data = df[features].values
    return data, features

def build_input_sequence(data, scaler):
    # take last LOOKBACK rows
    if len(data) < LOOKBACK:
        print(f"⚠️ Not enough data. Need {LOOKBACK} rows, got {len(data)}")
        return None
        
    seq = data[-LOOKBACK:]
    seq_scaled = scaler.transform(seq)
    seq_scaled = seq_scaled.reshape(1, LOOKBACK, 12)  # batch=1, time=LOOKBACK, features=12
    return seq_scaled

def main():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
        print("❌ Model or scaler not found. Train the model first.")
        return

    # Load model + scaler
    try:
        model = tf.keras.models.load_model(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
    except Exception as e:
        print(f"❌ Error loading model/scaler: {e}")
        return

    # Load data
    data, features = load_data()
    if data is None: return

    # Prepare input sequence
    input_seq = build_input_sequence(data, scaler)
    if input_seq is None: return

    # Predict
    try:
        pred_scaled = model.predict(input_seq, verbose=0)
        pred = scaler.inverse_transform(pred_scaled)[0]

        # Print results
        print("\n📌 **Predicted next densities:**")
        for i, f in enumerate(features):
            print(f"  {f}: {pred[i]:.3f}")
    except Exception as e:
        print(f"❌ Prediction error: {e}")

if __name__ == "__main__":
    main()
