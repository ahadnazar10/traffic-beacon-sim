import pandas as pd
import os

def analyze(file_path, label):
    if not os.path.exists(file_path):
        print(f"❌ {label} file not found: {file_path}")
        return None
    
    df = pd.read_csv(file_path)
    
    # Calculate metrics
    avg_wait = df[["avg_wait_N", "avg_wait_S", "avg_wait_E", "avg_wait_W"]].mean().mean()
    avg_queue = df[["qN", "qS", "qE", "qW"]].mean().mean()
    avg_speed = df["avg_speed"].mean()
    
    print(f"\n📊 {label} Results:")
    print(f"  Avg Wait Time: {avg_wait:.2f} s")
    print(f"  Avg Queue Len: {avg_queue:.2f} veh")
    print(f"  Avg Speed:     {avg_speed:.2f} m/s")
    
    return {"wait": avg_wait, "queue": avg_queue, "speed": avg_speed}

def main():
    naive = analyze("logs/kpis_naive.csv", "Non-ML (Naive)")
    ml = analyze("logs/kpis_ml.csv", "ML (GRU)")
    
    if naive and ml:
        print("\n🏆 Comparison (ML improvement):")
        wait_imp = (naive["wait"] - ml["wait"]) / naive["wait"] * 100
        queue_imp = (naive["queue"] - ml["queue"]) / naive["queue"] * 100
        speed_imp = (ml["speed"] - naive["speed"]) / naive["speed"] * 100
        
        print(f"  Wait Time Improvement: {wait_imp:+.1f}%")
        print(f"  Queue Reduction:       {queue_imp:+.1f}%")
        print(f"  Speed Increase:        {speed_imp:+.1f}%")

if __name__ == "__main__":
    main()
