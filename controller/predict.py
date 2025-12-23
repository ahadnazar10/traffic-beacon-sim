from collections import defaultdict, deque
import numpy as np
import os

class Predictor:
    def __init__(self, horizon_s=300):
        self.h = horizon_s
        self.hist = { }
        self.model = None
        self.scaler = None
        self.lookback = 10
        
        # Try loading model
        try:
            import tensorflow as tf
            import joblib
            if os.path.exists("model.h5") and os.path.exists("scaler.pkl"):
                self.model = tf.keras.models.load_model("model.h5")
                self.scaler = joblib.load("scaler.pkl")
                print("[Predictor] ✅ Loaded GRU model")
            else:
                print("[Predictor] ⚠️ Model not found, using naive predictor")
        except ImportError:
            print("[Predictor] ⚠️ TensorFlow/Scikit-learn not installed, using naive predictor")
        except Exception as e:
            print(f"[Predictor] ⚠️ Error loading model: {e}")

    def predict(self, curr):
        # Update history
        for e, val in curr.items():
            q = self.hist.setdefault(e, deque(maxlen=self.lookback))
            q.append(val)
            
        # Use Model if available
        if self.model and self.scaler:
            return self._predict_model(curr)
        else:
            return self._predict_naive(curr)

    def _predict_model(self, curr):
        # Prepare input
        # Feature order must match training:
        # density_N/S/E/W, queue_N/S/E/W, speed_N/S/E/W
        features = [
            "density_N", "density_S", "density_E", "density_W",
            "queue_N", "queue_S", "queue_E", "queue_W",
            "speed_N", "speed_S", "speed_E", "speed_W"
        ]
        
        # Check if we have enough history for all features
        input_data = []
        for f in features:
            q = self.hist.get(f, [])
            if len(q) < self.lookback:
                return self._predict_naive(curr) # Not enough data yet
            input_data.append(list(q))
            
        # input_data shape: [12, lookback]
        # Transpose to [lookback, 12]
        input_arr = np.array(input_data).T 
        
        # Normalize
        # Scaler expects [samples, features] -> we have [lookback, 12]
        # We can pass the whole sequence as "samples" to normalize each step
        input_scaled = self.scaler.transform(input_arr)
        
        # Reshape for GRU [1, lookback, 12]
        input_reshaped = input_scaled.reshape(1, self.lookback, 12)
        
        # Predict
        # Optimization: use model(..., training=False) instead of .predict()
        # .predict() has overhead for batch processing, direct call is faster for single items
        pred_scaled = self.model(input_reshaped, training=False).numpy()
        
        # Inverse transform
        pred = self.scaler.inverse_transform(pred_scaled)[0]
        
        # Output: first 4 values are densities
        return {
            "N": max(0.0, pred[0]),
            "S": max(0.0, pred[1]),
            "E": max(0.0, pred[2]),
            "W": max(0.0, pred[3])
        }

    def _predict_naive(self, curr):
        # naive: persistence + linear trend using last few points
        # fallback uses density keys if available, or tries to map from new keys
        out = {}
        # Map new keys to simple N/S/E/W for fallback logic if needed, 
        # but the controller expects N/S/E/W keys in the output.
        
        directions = ["N", "S", "E", "W"]
        for d in directions:
            key = f"density_{d}"
            val = curr.get(key, 0.0)
            q = self.hist.get(key, [])
            
            if len(q) >= 2:
                trend = q[-1] - q[0]
            else:
                trend = 0.0
            
            forecast = max(0.0, val + 0.2*trend)
            out[d] = forecast
        return out
