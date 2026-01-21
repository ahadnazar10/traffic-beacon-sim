# Traffic Beacon Sim: AI-Powered Adaptive Traffic Control

This project implements a smart traffic light controller that uses **V2I (Vehicle-to-Infrastructure)** beacon data and **Deep Learning (GRU)** to optimize traffic flow in real-time.

## Key Features
-   **AI Prediction**: Uses a GRU (Gated Recurrent Unit) neural network to predict future traffic density.
-   **Secure V2I**: Encrypts vehicle beacons using AES-256 (GCM).
-   **Adaptive Control**: Adjusts signal phases based on Queue Length, Wait Time, and AI Predictions.
-   **High Performance**: Optimized inference loop with near-zero latency (~0.03ms).

---

## 🚀 Getting Started

### 1. Prerequisites
-   **Python 3.9+**
-   **SUMO (Simulation of Urban MObility)**: [Download Here](https://eclipse.dev/sumo/)
    -   Ensure `sumo-gui` is in your system PATH.
-   **Git**

### 2. Installation

Clone the repository:
```bash
git clone https://github.com/ahadnazar10/traffic-beacon-sim.git
cd traffic-beacon-sim
```

Create and activate a virtual environment (Recommended):
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Mac/Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r controller/requirements.txt
```

---

## 🚦 Running the Simulation

To run the adaptive controller with the SUMO GUI:

```bash
python controller/main.py --sumo sumo-gui --config sumo/cfg.sumocfg --w_pred 0.8
```

**Arguments:**
-   `--w_pred 0.8`: Sets the weight of the AI prediction (0.0 = Ignore AI, 1.0 = Fully trust AI).
-   `--sumo sumo-gui`: Runs with visualization. Use `sumo` for headless mode.

---

## 🧠 ML Model (Training & Testing)

The project comes with a pre-trained model (`model.h5`). If you want to retrain it:

**1. Collect Training Data:**
Run the simulation in data collection mode:
```bash
python controller/main.py --collect_data
```
This saves data to `logs/training_data.csv`.

**2. Train the GRU Model:**
```bash
python controller/train_gru.py
```
This will train the model and save `model.h5` and `scaler.pkl`.

**3. Test the Model (Standalone):**
To see what the model predicts without running SUMO:
```bash
python controller/test_gru.py
```

---

## ⚡ Performance Verification

To verify that the AI is running efficiently (low overhead):

1.  Run the simulation (it logs performance to `logs/performance.csv`).
2.  Run the plotter:
```bash
python controller/plot_performance.py
```
This generates a graph at `logs/performance_graph.png`.

---

## 📂 Project Structure
-   `controller/main.py`: Main control loop.
-   `controller/train_gru.py`: Model training script.
-   `controller/predict.py`: Inference engine.
-   `controller/secure_v2i.py`: Encryption module.
-   `sumo/`: SUMO network files.
-   `logs/`: Simulation logs and graphs.