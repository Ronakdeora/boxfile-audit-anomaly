"""
Train a PyTorch autoencoder on normal audit patterns.
Anomalies are detected by high reconstruction error.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import json


FEATURE_COLS = [
    "hour", "action", "department", "role",
    "failed_attempts", "records_accessed", "session_duration_min",
    "sequence_gap", "missing_signature",
]

LATENT_DIM = 4
HIDDEN_DIM = 16
EPOCHS = 50
BATCH_SIZE = 256
LR = 1e-3


class AuditAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def load_and_preprocess(data_path):
    df = pd.read_csv(data_path)

    # Train only on normal data (label=0)
    normal = df[df["label"] == 0][FEATURE_COLS].values.astype(np.float32)
    all_data = df[FEATURE_COLS].values.astype(np.float32)
    labels = df["label"].values

    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal)
    all_scaled = scaler.transform(all_data)

    return normal_scaled, all_scaled, labels, scaler


def train(normal_data, device="cpu"):
    tensor = torch.tensor(normal_data, dtype=torch.float32)
    loader = DataLoader(TensorDataset(tensor), batch_size=BATCH_SIZE, shuffle=True)

    model = AuditAutoencoder(input_dim=normal_data.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for (batch,) in loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        avg_loss = total_loss / len(tensor)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}  loss={avg_loss:.6f}")

    return model


def compute_threshold(model, normal_data, device="cpu", percentile=99):
    """Set threshold at the 99th percentile of reconstruction error on normal data."""
    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(normal_data, dtype=torch.float32).to(device)
        recon = model(tensor)
        errors = ((recon - tensor) ** 2).mean(dim=1).cpu().numpy()
    threshold = float(np.percentile(errors, percentile))
    print(f"Threshold (p{percentile}): {threshold:.6f}")
    return threshold


def evaluate(model, all_data, labels, threshold, device="cpu"):
    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(all_data, dtype=torch.float32).to(device)
        recon = model(tensor)
        errors = ((recon - tensor) ** 2).mean(dim=1).cpu().numpy()

    predictions = (errors > threshold).astype(int)
    tp = ((predictions == 1) & (labels == 1)).sum()
    fp = ((predictions == 1) & (labels == 0)).sum()
    fn = ((predictions == 0) & (labels == 1)).sum()
    tn = ((predictions == 0) & (labels == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n--- Evaluation ---")
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"Precision={precision:.3f}  Recall={recall:.3f}  F1={f1:.3f}")
    return {"precision": precision, "recall": recall, "f1": f1}


def main():
    data_path = Path(__file__).parent / "data" / "audit_logs.csv"
    out_dir = Path(__file__).parent / "artifacts"
    out_dir.mkdir(exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    normal_data, all_data, labels, scaler = load_and_preprocess(data_path)
    print(f"Training on {len(normal_data)} normal samples, evaluating on {len(all_data)} total")

    model = train(normal_data, device)
    threshold = compute_threshold(model, normal_data, device)
    metrics = evaluate(model, all_data, labels, threshold, device)

    # Save model weights
    torch.save(model.state_dict(), out_dir / "model.pt")

    # Save scaler params and threshold for inference
    meta = {
        "input_dim": int(normal_data.shape[1]),
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": LATENT_DIM,
        "threshold": threshold,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "feature_cols": FEATURE_COLS,
        "metrics": {k: float(v) for k, v in metrics.items()},
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nArtifacts saved to {out_dir}/")


if __name__ == "__main__":
    main()
