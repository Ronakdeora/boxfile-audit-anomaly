"""
End-to-end demo: generate data → train → export → run inference.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def run_demo():
    print("=" * 60)
    print("BoxFile Audit Anomaly Detection — End-to-End Demo")
    print("=" * 60)

    # Step 1: Generate synthetic audit data
    print("\n[1/4] Generating synthetic audit data...")
    from generate_data import generate
    df = generate()

    # Step 2: Train autoencoder on normal patterns
    print("\n[2/4] Training PyTorch autoencoder...")
    from train import main as train_main
    train_main()

    # Step 3: Export to ONNX
    print("\n[3/4] Exporting model to ONNX...")
    from export_onnx import export
    export()

    # Step 4: Run ONNX Runtime inference
    print("\n[4/4] Running ONNX Runtime inference...")
    from inference import AuditAnomalyDetector
    from train import FEATURE_COLS

    detector = AuditAnomalyDetector(device="cpu")

    # Grab some normal and anomalous samples
    data_path = Path(__file__).parent / "data" / "audit_logs.csv"
    df = pd.read_csv(data_path)

    normal_sample = df[df["label"] == 0].head(100)[FEATURE_COLS].values.astype(np.float32)
    anomaly_sample = df[df["label"] == 1].head(100)[FEATURE_COLS].values.astype(np.float32)

    print("\n--- Normal audit records (100 samples) ---")
    result_normal = detector.predict(normal_sample)
    n_flagged = result_normal["is_anomaly"].sum()
    print(f"  Flagged as anomaly: {n_flagged}/100")
    print(f"  Mean error: {result_normal['errors'].mean():.6f}")
    print(f"  Inference latency: {result_normal['latency_ms']:.2f} ms")

    print("\n--- Anomalous audit records (100 samples) ---")
    result_anomaly = detector.predict(anomaly_sample)
    n_detected = result_anomaly["is_anomaly"].sum()
    print(f"  Detected as anomaly: {n_detected}/100")
    print(f"  Mean error: {result_anomaly['errors'].mean():.6f}")
    print(f"  Inference latency: {result_anomaly['latency_ms']:.2f} ms")

    print(f"\n  Threshold: {detector.threshold:.6f}")

    # Throughput benchmark
    print("\n--- Throughput benchmark (10K records) ---")
    big_batch = df.head(10000)[FEATURE_COLS].values.astype(np.float32)
    result_bench = detector.predict(big_batch)
    throughput = result_bench["batch_size"] / (result_bench["latency_ms"] / 1000)
    print(f"  10K records in {result_bench['latency_ms']:.2f} ms")
    print(f"  Throughput: {throughput:,.0f} records/sec")

    print("\n" + "=" * 60)
    print("Demo complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
