import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GRU, Dropout
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# Constants
LOOKBACK = 10  # Number of previous steps to use for prediction
TRAIN_FILE = "logs/training_data.csv"
MODEL_FILE = "model.h5"
SCALER_FILE = "scaler.pkl"

def create_dataset(dataset, look_back=1):
    X, Y = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), :]
        X.append(a)
        Y.append(dataset[i + look_back, :])
    return np.array(X), np.array(Y)

def main():
    if not os.path.exists(TRAIN_FILE):
        print(f"Error: {TRAIN_FILE} not found. Run simulation with --collect_data first.")
        return

    print("Loading data...")
    df = pd.read_csv(TRAIN_FILE)
    
    # Select features
    features = [
        "density_N", "density_S", "density_E", "density_W",
        "queue_N", "queue_S", "queue_E", "queue_W",
        "speed_N", "speed_S", "speed_E", "speed_W"
    ]
    # Check if columns exist
    for f in features:
        if f not in df.columns:
            print(f"Missing column {f} in training data. Re-run data collection.")
            return

    data = df[features].values
    
    # Normalize data
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)
    
    # Save scaler for inference
    joblib.dump(scaler, SCALER_FILE)
    
    # Create sequences
    X, Y = create_dataset(data_scaled, LOOKBACK)
    
    # Reshape input to be [samples, time steps, features]
    # X shape: (samples, lookback, features)
    X = np.reshape(X, (X.shape[0], LOOKBACK, len(features)))
    
    # Split into train/test
    train_size = int(len(X) * 0.8)
    trainX, testX = X[0:train_size], X[train_size:len(X)]
    trainY, testY = Y[0:train_size], Y[train_size:len(X)]
    
    print(f"Training samples: {len(trainX)}, Test samples: {len(testX)}")
    
    # Build GRU model
    print(f"Building model with input shape: {trainX.shape[1:]}")
    model = Sequential([
        GRU(64, return_sequences=True, input_shape=(LOOKBACK, len(features))),
        Dropout(0.2),
        GRU(32, return_sequences=False),
        Dropout(0.2),
        Dense(len(features))
    ])
    
    model.compile(loss='mean_squared_error', optimizer='adam')
    
    # Train
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(trainX, trainY, epochs=50, batch_size=32, validation_split=0.1, callbacks=[early_stop], verbose=2)
    
    # Evaluate
    print("\nEvaluating model...")
    # Predict on test data
    testPredict = model.predict(testX)
    
    # Inverse transform to get actual values
    testPredict_inv = scaler.inverse_transform(testPredict)
    testY_inv = scaler.inverse_transform(testY)
    
    # Calculate metrics
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import math
    import matplotlib.pyplot as plt
    
    mse = mean_squared_error(testY_inv, testPredict_inv)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(testY_inv, testPredict_inv)
    r2 = r2_score(testY_inv, testPredict_inv)
    
    print(f"\nModel Accuracy Metrics (on original scale):")
    print(f"------------------------------------------")
    print(f"MSE (Mean Squared Error):    {mse:.4f}")
    print(f"RMSE (Root Mean Sq Error):   {rmse:.4f}")
    print(f"MAE (Mean Absolute Error):   {mae:.4f}")
    print(f"R2 Score:                    {r2:.4f}")
    print(f"------------------------------------------")
    print("Interpretation: On average, the prediction is off by approx {:.2f} units.".format(mae))

    # Save model
    model.save(MODEL_FILE)
    print(f"\nModel saved to {MODEL_FILE}")

    # Plotting
    # We have 12 features now, but let's just plot the densities (first 4) for clarity
    directions = ["North", "South", "East", "West"]
    plt.figure(figsize=(15, 10))
    for i in range(4): # Only plot the first 4 features (densities)
        plt.subplot(2, 2, i+1)
        plt.plot(testY_inv[:, i], label="Actual", alpha=0.7)
        plt.plot(testPredict_inv[:, i], label="Predicted", alpha=0.7)
        plt.title(f"{directions[i]} Density: Actual vs Predicted")
        plt.xlabel("Time Steps")
        plt.ylabel("Density")
        plt.legend()
    
    plt.tight_layout()
    plt.savefig("logs/prediction_accuracy.png")
    print("Graph saved to logs/prediction_accuracy.png")

if __name__ == "__main__":
    main()
