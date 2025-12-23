import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_performance():
    log_path = "logs/performance.csv"
    if not os.path.exists(log_path):
        print(f"❌ Log file not found: {log_path}")
        return

    try:
        df = pd.read_csv(log_path)
    except Exception as e:
        print(f"❌ Error reading log file: {e}")
        return

    if df.empty:
        print("⚠️ Log file is empty.")
        return

    # Calculate averages
    avg_encrypt = df["encrypt_ms"].mean()
    avg_predict = df["predict_ms"].mean()
    avg_decision = df["decision_ms"].mean()
    avg_total = df["total_step_ms"].mean()

    print(f"📊 Average Performance Metrics:")
    print(f"  - Encryption: {avg_encrypt:.3f} ms")
    print(f"  - Prediction: {avg_predict:.3f} ms")
    print(f"  - Decision:   {avg_decision:.3f} ms")
    print(f"  - Total Step: {avg_total:.3f} ms")

    # Plotting
    plt.figure(figsize=(10, 6))
    
    # Plot components
    plt.plot(df["sim_time"], df["encrypt_ms"], label=f"Encryption (avg {avg_encrypt:.2f}ms)", alpha=0.7)
    plt.plot(df["sim_time"], df["predict_ms"], label=f"Prediction (avg {avg_predict:.2f}ms)", linewidth=2)
    plt.plot(df["sim_time"], df["decision_ms"], label=f"Decision (avg {avg_decision:.2f}ms)", alpha=0.7)
    
    plt.xlabel("Simulation Time (s)")
    plt.ylabel("Execution Time (ms)")
    plt.title("Controller Performance Overhead")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale("log") # Log scale to see small values like prediction time
    
    output_path = "logs/performance_graph.png"
    plt.savefig(output_path)
    print(f"✅ Performance graph saved to {output_path}")

if __name__ == "__main__":
    plot_performance()
