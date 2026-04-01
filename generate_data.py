"""
Synthetic audit data generator for BoxFile audit anomaly detection.
Generates realistic audit log patterns with normal and anomalous entries.
"""

import numpy as np
import pandas as pd
from pathlib import Path


ACTIONS = ["view", "edit", "delete", "download", "share", "print", "sign", "approve"]
DEPARTMENTS = ["finance", "legal", "compliance", "operations", "hr"]
ROLES = ["analyst", "manager", "director", "auditor", "admin"]

NUM_USERS = 50
NORMAL_SAMPLES = 10000
ANOMALY_SAMPLES = 500


def _hour_distribution(rng, n, anomalous=False):
    """Normal users work 8-18; anomalous access happens at odd hours."""
    if anomalous:
        return rng.choice([0, 1, 2, 3, 4, 5, 22, 23], size=n)
    return rng.normal(loc=13, scale=2.5, size=n).clip(6, 20).astype(int)


def _action_distribution(rng, n, anomalous=False):
    """Normal: mostly views/edits. Anomalous: heavy deletes, bulk downloads."""
    if anomalous:
        weights = [0.05, 0.05, 0.35, 0.35, 0.05, 0.05, 0.05, 0.05]
    else:
        weights = [0.35, 0.25, 0.02, 0.08, 0.10, 0.08, 0.07, 0.05]
    return rng.choice(len(ACTIONS), size=n, p=weights)


def _failed_attempts(rng, n, anomalous=False):
    """Anomalous entries have more failed auth/access attempts."""
    if anomalous:
        return rng.poisson(lam=4.0, size=n)
    return rng.poisson(lam=0.3, size=n)


def _records_accessed(rng, n, anomalous=False):
    """Anomalous: bulk record access in a single session."""
    if anomalous:
        return rng.exponential(scale=150, size=n).astype(int).clip(50, 1000)
    return rng.exponential(scale=5, size=n).astype(int).clip(1, 50)


def _session_duration_minutes(rng, n, anomalous=False):
    """Anomalous sessions are either very short (scripted) or very long."""
    if anomalous:
        short = rng.uniform(0.1, 1.0, size=n // 2)
        long_ = rng.uniform(300, 600, size=n - n // 2)
        durations = np.concatenate([short, long_])
        rng.shuffle(durations)
        return durations
    return rng.exponential(scale=30, size=n).clip(2, 180)


def _sequence_gap_flag(rng, n, anomalous=False):
    """1 if the audit sequence has missing/out-of-order entries."""
    if anomalous:
        return rng.binomial(1, 0.6, size=n)
    return rng.binomial(1, 0.02, size=n)


def _missing_signature(rng, n, anomalous=False):
    """1 if a required signature is missing."""
    if anomalous:
        return rng.binomial(1, 0.5, size=n)
    return rng.binomial(1, 0.01, size=n)


def generate(seed=42):
    rng = np.random.default_rng(seed)

    def build_block(n, anomalous, label):
        return pd.DataFrame({
            "hour": _hour_distribution(rng, n, anomalous),
            "action": _action_distribution(rng, n, anomalous),
            "department": rng.choice(len(DEPARTMENTS), size=n),
            "role": rng.choice(len(ROLES), size=n),
            "failed_attempts": _failed_attempts(rng, n, anomalous),
            "records_accessed": _records_accessed(rng, n, anomalous),
            "session_duration_min": _session_duration_minutes(rng, n, anomalous),
            "sequence_gap": _sequence_gap_flag(rng, n, anomalous),
            "missing_signature": _missing_signature(rng, n, anomalous),
            "user_id": rng.choice(NUM_USERS, size=n),
            "label": label,  # 0=normal, 1=anomaly
        })

    normal = build_block(NORMAL_SAMPLES, anomalous=False, label=0)
    anomalous = build_block(ANOMALY_SAMPLES, anomalous=True, label=1)

    df = pd.concat([normal, anomalous], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "audit_logs.csv", index=False)
    print(f"Generated {len(df)} audit records ({NORMAL_SAMPLES} normal, {ANOMALY_SAMPLES} anomalous)")
    print(f"Saved to {out_dir / 'audit_logs.csv'}")
    return df


if __name__ == "__main__":
    generate()
