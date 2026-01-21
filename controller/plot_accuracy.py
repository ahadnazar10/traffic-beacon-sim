import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import os
import argparse

LOOKBACK = 10
TRAIN_FILE = "logs/training_data.csv"

def create_dataset(dataset, look_back=1):
    X, Y = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), :]
        X.append(a)
        Y.append(dataset[i + look_back, :])
    return np.array(X), np.array(Y)

def main():
    parser = argparse.ArgumentParser(description="Plot Actual vs Predicted Accuracy")
    parser.add_argument("--model", default="model.h5", help="Path to model file")
    parser.add_argument("--scaler", default="scaler.pkl", help="Path to scaler file")
    parser.add_argument("--output", default="logs/prediction_accuracy.png", help="Output image path")
    args = parser.parse_args()

    if not os.path.exists(TRAIN_FILE):
        print(f"❌ Error: {TRAIN_FILE} not found.")
        return
    if not os.path.exists(args.model):
        print(f"❌ Error: Model file {args.model} not found.")
        return
    if not os.path.exists(args.scaler):
        print(f"❌ Error: Scaler file {args.scaler} not found.")
        return

    print(f"Loading model: {args.model}...")
    model = tf.keras.models.load_model(args.model)
    scaler = joblib.load(args.scaler)

    print("Loading data...")
    df = pd.read_csv(TRAIN_FILE)
    
    features = [
        "density_N", "density_S", "density_E", "density_W",
        "queue_N", "queue_S", "queue_E", "queue_W",
        "speed_N", "speed_S", "speed_E", "speed_W"
    ]
    
    for f in features:
        if f not in df.columns:
            print(f"❌ Missing column {f} in data.")
            return

    data = df[features].values
    
    data_scaled = scaler.transform(data)
    
    X, Y = create_dataset(data_scaled, LOOKBACK)
    
    X = np.reshape(X, (X.shape[0], LOOKBACK, len(features)))
    
    print(f"Predicting on {len(X)} samples...")
    predictions_scaled = model.predict(X, verbose=1)
    
    predictions = scaler.inverse_transform(predictions_scaled)
    actuals = scaler.inverse_transform(Y)
    
    print("Plotting...")
    directions = ["North", "South", "East", "West"]
    plt.figure(figsize=(15, 10))
    
    for i in range(4): 
        plt.subplot(2, 2, i+1)
        plt.plot(actuals[:, i], label="Actual", alpha=0.7)
        plt.plot(predictions[:, i], label="Predicted", alpha=0.7)
        plt.title(f"{directions[i]} Density: Actual vs Predicted")
        plt.xlabel("Time Steps")
        plt.ylabel("Density")
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(args.output)
    print(f"✅ Graph saved to {args.output}")

if __name__ == "__main__":
    main()
