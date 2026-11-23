"""Prepare v3 geometry inputs for one existing scene, without opening labels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from algorithm.training.surface_hand_geometry import (
    load_closed_surface, mesh_signed_distance, ray_sample_points, sample_surface,
)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", default="outputs/hand_phase_surrogate_bem_trajectory_v1")
    parser.add_argument("--geometry-id", type=int, default=0)
    parser.add_argument("--surface-points", type=int, default=512)
    parser.add_argument("--ray-samples", type=int, default=48)
    parser.add_argument("--max-targets", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--output-dir", default="outputs/surface_hand_v3_features")
    args = parser.parse_args()
    folder = Path(args.dataset) / "geometry" / f"{args.geometry_id:06d}"
    mesh_path = folder / "hand.vtk"
    # Geometry inputs are distinct from the samples/ response-label files.
    with np.load(folder / "inputs.npz") as inputs:
        targets = inputs["target_world_m"].astype(np.float32)
    if args.max_targets:
        targets = targets[:args.max_targets]
    with np.load(Path(args.dataset) / "array_metadata.npz") as array:
        centers = array["centers_m"].astype(np.float32)
    mesh = load_closed_surface(mesh_path)
    points, normals, areas = sample_surface(mesh.points, mesh.faces.reshape(-1, 4)[:, 1:],
                                            args.surface_points, args.seed)
    path_values = []
    for start in range(0, len(targets), 8):
        rays = ray_sample_points(torch.from_numpy(targets[start:start+8]),
                                 torch.from_numpy(centers), args.ray_samples)
        path_values.append(mesh_signed_distance(mesh, rays.numpy()))
    sdf = np.concatenate(path_values)
    if not np.isfinite(sdf).all():
        raise FloatingPointError("Nonfinite ray SDF")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"geometry_{args.geometry_id:06d}"
    metadata = {
        "schema_version": 1, "architecture": "surface_ray_v3", "geometry_id": args.geometry_id,
        "mesh_sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        "targets_sha256": hashlib.sha256(targets.tobytes()).hexdigest(),
        "centers_sha256": hashlib.sha256(centers.tobytes()).hexdigest(),
        "seed": args.seed, "surface_points": len(points), "ray_samples": args.ray_samples,
        "targets": len(targets), "emitters": len(centers), "coordinate_frame": "world_m",
        "normal_convention": "outward into air, unit vectors",
        "sdf_convention": "meters; negative inside, positive outside; exact mesh preprocessing",
        "sampling": "stratified area samples; ray interval midpoints",
        "total_surface_area_m2": float(areas.sum()), "sdf_range_m": [float(sdf.min()), float(sdf.max())],
        "response_labels_read": False,
    }
    np.savez_compressed(out / f"{name}.npz", points_m=points, normals=normals, areas_m2=areas,
                        path_sdf_m=sdf, targets_m=targets, centers_m=centers)
    (out / f"{name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
