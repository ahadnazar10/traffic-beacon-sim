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
        for e, val in curr.items():
            q = self.hist.setdefault(e, deque(maxlen=self.lookback))
            q.append(val)
            
        if self.model and self.scaler:
            return self._predict_model(curr)
        else:
            return self._predict_naive(curr)

    def _predict_model(self, curr):
        features = [
            "density_N", "density_S", "density_E", "density_W",
            "queue_N", "queue_S", "queue_E", "queue_W",
            "speed_N", "speed_S", "speed_E", "speed_W"
        ]
        
        input_data = []
        for f in features:
            q = self.hist.get(f, [])
            if len(q) < self.lookback:
                return self._predict_naive(curr) # Not enough data yet
            input_data.append(list(q))
            
        input_arr = np.array(input_data).T 
        
        input_scaled = self.scaler.transform(input_arr)
        
        input_reshaped = input_scaled.reshape(1, self.lookback, 12)
        
        pred_scaled = self.model(input_reshaped, training=False).numpy()
        
        pred = self.scaler.inverse_transform(pred_scaled)[0]
        
        return {
            "N": max(0.0, pred[0]),
            "S": max(0.0, pred[1]),
            "E": max(0.0, pred[2]),
            "W": max(0.0, pred[3])
        }

    def _predict_naive(self, curr):
        out = {}
        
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
