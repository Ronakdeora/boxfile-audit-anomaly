# BoxFile Audit Anomaly Detection Engine

Real-time anomaly detection system for audit logs using a PyTorch autoencoder, exported to ONNX and served via ONNX Runtime for edge deployment on facility-local devices.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Architecture Overview](#architecture-overview)
- [Why an Autoencoder?](#why-an-autoencoder)
- [Data Pipeline](#data-pipeline)
- [Model Design](#model-design)
- [ONNX Export & Optimization](#onnx-export--optimization)
- [Inference Engine](#inference-engine)
- [Results](#results)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Design Decisions & Trade-offs](#design-decisions--trade-offs)
- [Potential Interview Questions & Answers](#potential-interview-questions--answers)

---

## Problem Statement

BoxFile processes 200K+ lines of audit data across its platform. Facilities need to detect suspicious audit activity — unauthorized access, bulk data exfiltration, missing signatures, tampered sequences — in real time, on local hardware without depending on cloud round-trips.

**Constraints:**
- Must run on facility-local devices (CPU-first, optional GPU)
- Low latency: near real-time detection on streaming audit logs
- Small footprint: model must be lightweight enough for edge hardware
- High recall: missing a real anomaly is far worse than a false alarm

---

## Architecture Overview

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Audit Logs  │────▶│  Feature     │────▶│  PyTorch     │────▶│  ONNX Export     │
│  (raw data)  │     │  Engineering │     │  Training    │     │  (opset 17)      │
└──────────────┘     └──────────────┘     └──────────────┘     └────────┬─────────┘
                                                                        │
                                                                        ▼
                                                               ┌──────────────────┐
                                                               │  ONNX Runtime    │
                                                               │  Inference       │
                                                               │  (CPU/GPU)       │
                                                               └────────┬─────────┘
                                                                        │
                                                                        ▼
                                                               ┌──────────────────┐
                                                               │  Anomaly Flag +  │
                                                               │  Error Score     │
                                                               └──────────────────┘
```

---

## Why an Autoencoder?

| Approach | Pros | Cons | Verdict |
|----------|------|------|---------|
| **Autoencoder** | Learns "normal" without labeled anomalies; reconstruction error is interpretable; tiny model | Less effective on subtle feature-level anomalies | **Selected** — best fit for unsupervised anomaly detection at the edge |
| Isolation Forest | Fast, no deep learning needed | Doesn't capture sequential/relational patterns well | Good baseline, but less expressive |
| LSTM/Transformer | Captures temporal sequences | Heavier model, harder to export to ONNX efficiently, overkill for tabular features | Future enhancement if sequence modeling is needed |
| Supervised classifier | High precision if labels exist | Requires labeled anomaly data which is scarce in audit domains | Not viable — anomalies are rare and evolving |

**Key insight:** In audit domains, we have abundant "normal" data but very few labeled anomalies. An autoencoder trained only on normal patterns naturally flags anything it can't reconstruct — making it ideal for this use case.

---

## Data Pipeline

### Features (9 dimensions)

| Feature | Type | Normal Pattern | Anomalous Pattern |
|---------|------|---------------|-------------------|
| `hour` | int | 8–18 (business hours) | 0–5, 22–23 (off-hours) |
| `action` | categorical | Mostly view/edit | Heavy delete/download |
| `department` | categorical | Uniform | Uniform |
| `role` | categorical | Uniform | Uniform |
| `failed_attempts` | int | ~0.3 avg (Poisson) | ~4.0 avg (Poisson) |
| `records_accessed` | int | 1–50 | 50–1000 (bulk access) |
| `session_duration_min` | float | 2–180 min | <1 min (scripted) or 300–600 min |
| `sequence_gap` | binary | 2% chance | 60% chance |
| `missing_signature` | binary | 1% chance | 50% chance |

### Why synthetic data?

- Real audit logs are sensitive/proprietary — synthetic data lets us demonstrate the full pipeline
- Distributions are modeled after real-world audit patterns
- The same pipeline works identically on real data — just swap the CSV

### Preprocessing

- **StandardScaler** (z-score normalization) fitted on normal training data only
- Scaler parameters saved in `meta.json` so inference applies the exact same transform
- No data leakage: anomalous data is never seen during scaling or training

---

## Model Design

```
Input (9) ──▶ Linear(9→16) ──▶ ReLU ──▶ Linear(16→4) ──▶ ReLU
                                              │ (latent space)
Output (9) ◀── Linear(16→9) ◀── ReLU ◀── Linear(4→16) ◀──┘
```

### Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Hidden dim | 16 | Enough capacity for 9 input features without overfitting |
| Latent dim | 4 | Bottleneck forces the model to learn compressed normal patterns |
| Epochs | 50 | Loss plateaus around epoch 40–50 |
| Batch size | 256 | Standard for tabular data of this size |
| Learning rate | 1e-3 | Adam default, stable convergence |
| Loss function | MSE | Directly measures reconstruction quality |

### Threshold Selection

- Compute reconstruction error on all normal training samples
- Set threshold at the **99th percentile** — anything above this is flagged
- Why 99th and not 95th? High recall is critical in audit/compliance contexts. A false positive triggers a review; a missed anomaly is a compliance violation.

---

## ONNX Export & Optimization

### Why ONNX?

- **Framework-agnostic**: Train in PyTorch, deploy anywhere
- **Edge-friendly**: ONNX Runtime is optimized for CPU inference on ARM/x86
- **No Python dependency at deploy time**: ONNX Runtime has C++/C#/Java bindings for production
- **Graph optimizations**: Operator fusion, constant folding applied automatically

### Export Details

| Property | Value |
|----------|-------|
| Opset version | 17 (latest stable) |
| Dynamic axes | Batch dimension is dynamic — handles 1 or 10K records |
| Shape inference | Applied post-export for downstream tooling compatibility |
| Model size | **3.5 KB** — trivially deployable on any edge device |
| Validation | `onnx.checker.check_model()` passes |

### Why not TensorRT / OpenVINO?

- TensorRT requires NVIDIA GPU — not guaranteed on facility devices
- OpenVINO is Intel-specific — limits hardware flexibility
- ONNX Runtime supports **both** CPU and CUDA via execution providers, keeping deployment flexible

---

## Inference Engine

### Execution Provider Selection

```python
# GPU path (if CUDA available)
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

# CPU path (default for edge)
providers = ["CPUExecutionProvider"]
```

ONNX Runtime automatically falls back from CUDA to CPU if GPU isn't available — no code changes needed between environments.

### Inference Flow

1. Raw features come in as a NumPy array
2. Apply saved scaler transform (z-score normalization)
3. Run ONNX Runtime session
4. Compute MSE between input and reconstruction
5. Compare against threshold → anomaly flag

### Performance

| Metric | Value |
|--------|-------|
| Single record latency | <0.01 ms |
| Batch (100 records) | ~0.02 ms |
| Batch (10K records) | ~0.3 ms |
| Throughput | **~30M records/sec** on Apple M-series CPU |

---

## Results

| Metric | Value |
|--------|-------|
| Precision | 0.832 |
| Recall | 0.992 |
| F1 Score | 0.905 |
| True Positives | 496 / 500 |
| False Positives | 100 / 10,000 |
| False Negatives | 4 / 500 |
| Model Size | 3.5 KB |

### Interpreting the metrics

- **High recall (0.992)**: Only 4 out of 500 anomalies missed — critical for compliance
- **Precision (0.832)**: 1% false positive rate on normal data — manageable with human review
- **Trade-off**: We intentionally favor recall over precision. In audit contexts, missing a real anomaly has regulatory consequences; a false alarm just means an extra review.

---

## How to Run

```bash
# Clone and enter project
cd ~/projects/boxfile-audit-anomaly

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run end-to-end demo
python3 demo.py
```

### Run individual steps

```bash
python3 generate_data.py    # Generate synthetic audit data
python3 train.py            # Train autoencoder
python3 export_onnx.py      # Export to ONNX
python3 demo.py             # Full pipeline + benchmarks
```

---

## Project Structure

```
boxfile-audit-anomaly/
├── requirements.txt        # Dependencies (torch, onnx, onnxruntime, sklearn, pandas)
├── generate_data.py        # Synthetic audit log generator
├── train.py                # PyTorch autoencoder training + evaluation
├── export_onnx.py          # ONNX export with validation
├── inference.py            # ONNX Runtime inference engine (CPU/GPU)
├── demo.py                 # End-to-end demo script
├── data/
│   └── audit_logs.csv      # Generated audit dataset
└── artifacts/
    ├── model.pt            # PyTorch weights
    ├── model.onnx          # ONNX model (3.5 KB)
    └── meta.json           # Scaler params, threshold, metrics
```

---

## Design Decisions & Trade-offs

### 1. Why train only on normal data?

Anomalies in audit systems are rare, diverse, and constantly evolving. Training a supervised classifier requires labeled anomalies that may not represent future attack patterns. The autoencoder approach generalizes — any deviation from learned "normal" is flagged, including novel anomaly types never seen during training.

### 2. Why not a deeper network?

The input is 9 tabular features, not images or sequences. A 9→16→4→16→9 architecture has enough capacity to learn the feature correlations without overfitting. Deeper networks would add latency and size with no accuracy benefit on this data shape.

### 3. Why MSE loss instead of BCE?

Features are continuous (after scaling), not binary. MSE directly measures reconstruction fidelity in the normalized feature space. BCE would require sigmoid outputs and works better for binary/probability outputs.

### 4. Why StandardScaler and not MinMaxScaler?

StandardScaler (z-score) is more robust to outliers in the training data. Since we're training on "normal" data that may have some natural variance, z-score normalization preserves the distribution shape better than squishing everything to [0,1].

### 5. Why save scaler params in JSON instead of pickle?

- Pickle files are not portable across Python versions
- JSON is human-readable and auditable — important for compliance
- The inference engine can be reimplemented in any language using the JSON config

### 6. Why 99th percentile threshold?

This is a tunable parameter. 95th would catch more anomalies but increase false positives. 99.9th would reduce false alarms but miss subtle anomalies. 99th is a standard starting point for anomaly detection in high-stakes domains. In production, this would be tuned based on the facility's tolerance for false positives vs. missed detections.

---

## Potential Interview Questions & Answers

### Model & ML

**Q: Why an autoencoder instead of a classification model?**
A: Audit anomalies are rare and diverse — we don't have enough labeled examples of every possible anomaly type. An autoencoder learns what "normal" looks like and flags anything it can't reconstruct. This catches novel anomaly types that a classifier trained on known anomalies would miss.

**Q: How do you handle concept drift (normal patterns changing over time)?**
A: Periodic retraining on recent normal data. The training pipeline is lightweight enough (~seconds on CPU) to retrain weekly or monthly. The threshold can also be recalibrated independently of model retraining.

**Q: What if the anomalies are very subtle and close to normal patterns?**
A: The latent dimension (4) controls sensitivity. A smaller bottleneck forces more compression, making subtle deviations more visible in reconstruction error. We could also use a variational autoencoder (VAE) to model the latent distribution and flag samples in low-probability regions.

**Q: How would you handle class imbalance if you switched to supervised learning?**
A: SMOTE for oversampling anomalies, focal loss to down-weight easy normal examples, or ensemble methods. But the unsupervised approach avoids this problem entirely.

**Q: Why not use an ensemble of models?**
A: For edge deployment, we optimize for simplicity and size. A single 3.5 KB model is preferable to an ensemble that's 10x larger. If accuracy needs to improve, I'd first try feature engineering or architecture changes before adding model complexity.

### ONNX & Deployment

**Q: Why ONNX over TorchScript or TensorFlow Lite?**
A: ONNX is framework-agnostic — the model can be consumed by C++, C#, Java, or Rust runtimes without Python. TorchScript still requires the PyTorch runtime. TFLite would require converting from PyTorch to TF first, adding a fragile conversion step.

**Q: What ONNX optimizations are applied?**
A: ONNX Runtime applies graph-level optimizations automatically — constant folding, operator fusion, memory planning. For this model size, the gains are minimal, but the same pipeline scales to larger models. We also use dynamic axes so the model handles variable batch sizes without recompilation.

**Q: How would you deploy this to a facility with no GPU?**
A: That's the default path. ONNX Runtime's CPU provider is highly optimized (uses MLAS/OpenMP for parallelism). The model runs at 30M records/sec on CPU — more than sufficient for real-time audit processing.

**Q: How would you serve this in production?**
A: Wrap the `AuditAnomalyDetector` class in a FastAPI endpoint or gRPC service. For streaming, connect to a Kafka consumer that processes audit events in micro-batches. The ONNX model is thread-safe, so multiple worker threads can share one loaded session.

**Q: What if the ONNX export breaks with a new PyTorch version?**
A: Pin the opset version (17), run `onnx.checker.check_model()` in CI, and keep a test that verifies PyTorch and ONNX outputs match within tolerance. ONNX opset versions are backward-compatible, so opset 17 models work on any runtime supporting opset ≥17.

### Data & Features

**Q: Why synthetic data instead of real audit logs?**
A: Real audit data is sensitive/proprietary. The synthetic generator models the same statistical distributions — the pipeline is identical with real data, just swap the CSV input. In production, the generator would be replaced by an ETL pipeline reading from the actual audit database.

**Q: How did you choose these specific features?**
A: Based on common audit anomaly indicators from compliance frameworks (SOX, ISO 27001): access timing, action types, failed authentication, bulk access patterns, sequence integrity, and signature completeness. These cover the OWASP top audit red flags.

**Q: Would you add more features in production?**
A: Yes — user behavioral baselines (deviation from personal patterns), IP geolocation anomalies, cross-user correlation (coordinated suspicious activity), and temporal features (day of week, proximity to quarter-end). The model architecture handles additional features with no structural changes.

**Q: How do you prevent data leakage?**
A: The scaler is fit exclusively on normal training data. Anomalous data is never seen during preprocessing or training. The threshold is set on training data reconstruction errors. Evaluation uses the full dataset including held-out anomalies.

### System Design

**Q: How would this scale to millions of audit records per day?**
A: The model processes 30M records/sec on a single CPU core. For millions per day, a single instance is more than sufficient. For higher scale, batch processing with ONNX Runtime's parallel execution mode or horizontal scaling behind a load balancer.

**Q: How would you monitor this system in production?**
A: Track reconstruction error distributions over time — if the mean error on "normal" data drifts upward, the model needs retraining. Alert on anomaly rate spikes. Log all flagged records with their error scores for human review and feedback loops.

**Q: How would you handle model updates without downtime?**
A: Blue-green deployment — load the new ONNX model into a second inference session, swap the active session pointer, then release the old one. ONNX Runtime supports loading multiple models simultaneously.

**Q: Why not run this in the cloud instead of at the edge?**
A: Audit data often has data residency requirements — it can't leave the facility's network. Edge inference keeps sensitive data local. Also eliminates network latency and cloud dependency for a compliance-critical system.

### Code Quality

**Q: Why separate files instead of one script?**
A: Separation of concerns — each file has one responsibility. In production, `generate_data.py` is replaced by real data ingestion, `train.py` runs in a training pipeline, `export_onnx.py` runs in CI/CD, and `inference.py` is the deployed artifact. They evolve independently.

**Q: Why JSON for metadata instead of a database?**
A: For a single-model deployment, JSON is simple, portable, and auditable. A model registry (MLflow, Weights & Biases) would replace this in a multi-model production environment.

**Q: How would you test this system?**
A: Unit tests for each pipeline stage (data generation distributions, model output shapes, ONNX export validity). Integration test running the full pipeline. Property-based tests ensuring anomalous inputs always produce higher reconstruction error than normal inputs. CI runs the full demo on every commit.
