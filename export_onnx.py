"""
Export the trained PyTorch autoencoder to ONNX format with optimizations.
"""

import torch
import onnx
from onnx import shape_inference
from pathlib import Path
import json

from train import AuditAutoencoder


def export(artifacts_dir=None):
    artifacts_dir = artifacts_dir or Path(__file__).parent / "artifacts"

    with open(artifacts_dir / "meta.json") as f:
        meta = json.load(f)

    model = AuditAutoencoder(
        input_dim=meta["input_dim"],
        hidden_dim=meta["hidden_dim"],
        latent_dim=meta["latent_dim"],
    )
    model.load_state_dict(torch.load(artifacts_dir / "model.pt", weights_only=True))
    model.eval()

    dummy_input = torch.randn(1, meta["input_dim"])
    onnx_path = artifacts_dir / "model.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["audit_features"],
        output_names=["reconstruction"],
        dynamic_axes={
            "audit_features": {0: "batch_size"},
            "reconstruction": {0: "batch_size"},
        },
        opset_version=17,
    )

    # Validate and apply shape inference
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    onnx_model = shape_inference.infer_shapes(onnx_model)
    onnx.save(onnx_model, str(onnx_path))

    size_kb = onnx_path.stat().st_size / 1024
    print(f"ONNX model exported: {onnx_path} ({size_kb:.1f} KB)")
    print(f"Opset version: 17")
    print(f"Dynamic batch: yes")
    print(f"Inputs:  {[i.name for i in onnx_model.graph.input]}")
    print(f"Outputs: {[o.name for o in onnx_model.graph.output]}")


if __name__ == "__main__":
    export()
