"""Verify a v3 geometry feature file against a real pretrained H0 checkpoint."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from algorithm.training.no_hand_surrogate import load_no_hand_checkpoint
from algorithm.training.surface_hand_surrogate import SurfaceHandConfig, SurfaceHandSurrogate


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--features", default="outputs/surface_hand_v3_features/geometry_000000.npz")
    parser.add_argument("--base", default="outputs/no_hand_train_v1/best.pt")
    parser.add_argument("--output", default="outputs/surface_hand_v3_features/model_verification.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    base = load_no_hand_checkpoint(args.base)
    with np.load(args.features) as data:
        arrays = {key: torch.from_numpy(data[key]).unsqueeze(0) for key in
                  ("targets_m", "points_m", "normals", "areas_m2", "path_sdf_m")}
        if not np.allclose(data["centers_m"], base.centers_m.numpy(), atol=1e-8, rtol=0):
            raise ValueError("Feature emitter order/geometry differs from H0")
    model = SurfaceHandSurrogate(base, SurfaceHandConfig(ray_samples=arrays["path_sdf_m"].shape[-1]))
    model.eval()
    result = model(arrays["targets_m"], arrays["points_m"], arrays["normals"],
                   arrays["areas_m2"], path_sdf_m=arrays["path_sdf_m"])
    if not torch.equal(result["response"], base(arrays["targets_m"])):
        raise AssertionError("Zero initialization does not preserve H0")
    # Connectivity check only: no optimizer, no label, and no checkpoint changes.
    result["response"].abs().square().mean().backward()
    report = {
        "architecture": "surface_ray_v3", "status": "structure_verified_not_trained",
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "surface_points": arrays["points_m"].shape[1], "response_shape": list(result["response"].shape),
        "finite_response": bool(torch.isfinite(result["response"]).all()),
        "initialization_exactly_h0": True,
        "density_head_gradient_nonzero": bool(model.density_head.weight.grad.abs().sum() > 0),
        "ray_head_gradient_nonzero": bool(model.ray_head.weight.grad.abs().sum() > 0),
        "base_has_no_parameter_gradients": all(p.grad is None for p in model.base.parameters()),
        "response_labels_read": False, "optimizer_steps": 0,
    }
    if not all(report[key] for key in ("finite_response", "density_head_gradient_nonzero",
                                       "ray_head_gradient_nonzero", "base_has_no_parameter_gradients")):
        raise AssertionError("Model connectivity check failed")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
