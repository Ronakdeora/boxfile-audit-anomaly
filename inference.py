"""
ONNX Runtime inference engine for audit anomaly detection.
Supports CPU and GPU execution providers, simulating edge deployment.
"""

import numpy as np
import onnxruntime as ort
from pathlib import Path
import json
import time


class AuditAnomalyDetector:
    """Runs anomaly detection using ONNX Runtime on CPU or GPU."""

    def __init__(self, artifacts_dir=None, device="cpu"):
        artifacts_dir = Path(artifacts_dir or Path(__file__).parent / "artifacts")

        with open(artifacts_dir / "meta.json") as f:
            self.meta = json.load(f)

        self.threshold = self.meta["threshold"]
        self.scaler_mean = np.array(self.meta["scaler_mean"], dtype=np.float32)
        self.scaler_scale = np.array(self.meta["scaler_scale"], dtype=np.float32)
        self.feature_cols = self.meta["feature_cols"]

        # Select execution provider
        if device == "gpu":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(artifacts_dir / "model.onnx"),
            providers=providers,
        )
        active = self.session.get_providers()
        print(f"ONNX Runtime providers: {active}")

    def preprocess(self, raw_features: np.ndarray) -> np.ndarray:
        """Apply the same scaling used during training."""
        return ((raw_features - self.scaler_mean) / self.scaler_scale).astype(np.float32)

    def predict(self, features: np.ndarray) -> dict:
        """
        Run inference on a batch of audit records.
        Returns reconstruction errors and anomaly flags.
        """
        scaled = self.preprocess(features)

        start = time.perf_counter()
        (reconstruction,) = self.session.run(None, {"audit_features": scaled})
        latency_ms = (time.perf_counter() - start) * 1000

        errors = np.mean((reconstruction - scaled) ** 2, axis=1)
        is_anomaly = errors > self.threshold

        return {
            "errors": errors,
            "is_anomaly": is_anomaly,
            "threshold": self.threshold,
            "latency_ms": latency_ms,
            "batch_size": len(features),
        }
