"""Reusable articulation SDF cache and rigid transformations for v3 training."""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CACHE_DEFAULT = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "ultrasound_solver" / "surface_hand_v3_cache"
sys.path.insert(0, str(ROOT / "src"))
from algorithm.training.surface_hand_geometry import (
    load_closed_surface, mesh_signed_distance, sample_sdf_volume, sample_surface,
)


def hybrid_sdf(points, grid, lo, hi, mesh):
    """Interpolate away from sign boundaries; query the mesh in mixed-sign cells.

    This training-time geometry lookup preserves the legacy mesh-SDF convention.
    Mesh corrections are CPU preprocessing, not differentiable pose geometry.
    """
    distance = sample_sdf_volume(points, grid, lo, hi)
    unsigned = sample_sdf_volume(points, grid.abs(), lo, hi)
    mixed = unsigned-distance.abs() > 1e-5
    count = int(mixed.sum())
    if count:
        exact = mesh_signed_distance(mesh, points[mixed].detach().cpu().numpy())
        distance = distance.clone()
        distance[mixed] = torch.as_tensor(exact, device=points.device, dtype=points.dtype)
    return distance, count


def rigid_fit(reference, moved):
    """Row-vector convention: moved = reference @ rotation + translation."""
    if reference.shape != moved.shape:
        raise ValueError("Rigid variants have different vertex counts")
    a, b = reference.mean(0), moved.mean(0)
    u, _, vh = np.linalg.svd((reference-a).T @ (moved-b))
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    rotation = u @ vh
    translation = b-a @ rotation
    error = np.linalg.norm(reference @ rotation+translation-moved, axis=-1).max()
    if error > 1e-5:
        raise ValueError(f"Geometry is not the expected rigid variant: error {error}m")
    return rotation, translation, float(error)


def source_signature(dataset, splits):
    files = [dataset / "array_metadata.npz", dataset / "dataset.json"]
    for split in splits:
        for sample in sorted((dataset / "samples" / split).glob("*.npz")):
            gid = int(sample.stem.split("_")[-1])
            folder = dataset / "geometry" / f"{gid:06d}"
            files.extend([sample, folder / "hand.vtk", folder / "scene.yaml"])
    entries = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def _build_articulation(job):
    import pyvista as pv
    torch.set_num_threads(1)
    started = time.perf_counter()
    dataset, out = Path(job["dataset"]), Path(job["out"])
    ids = job["ids"]
    folder = dataset / "geometry" / f"{ids[0]:06d}"
    raw = pv.read(folder / "hand.vtk")
    reference = np.asarray(raw.points, dtype=np.float64)
    mesh = load_closed_surface(folder / "hand.vtk")
    vertices = np.asarray(mesh.points)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    centers = np.load(dataset / "array_metadata.npz")["centers_m"].astype(np.float64)
    rotations, translations, endpoints = [], [], []
    max_error = 0.
    for gid, sample in zip(ids, job["samples"]):
        moved = np.asarray(pv.read(dataset / "geometry" / f"{gid:06d}" / "hand.vtk").points, dtype=np.float64)
        rotation, translation, error = rigid_fit(reference, moved)
        rotations.append(rotation)
        translations.append(translation)
        max_error = max(max_error, error)
        with np.load(dataset / sample) as data:
            x = data["target_world_m"]
        endpoints.extend([(x-translation) @ rotation.T, (centers-translation) @ rotation.T])
    endpoints = np.concatenate(endpoints)
    lo, hi = endpoints.min(0)-.010, endpoints.max(0)+.010
    points, normals, areas = sample_surface(vertices, faces, job["points"], job["seed"]+job["articulation"])
    rng = np.random.default_rng(job["seed"]+job["articulation"])
    near = points + normals*rng.uniform(-.006, .006, (len(points), 1))
    near = near[((near >= lo) & (near <= hi)).all(-1)]
    queries = np.concatenate([rng.uniform(lo, hi, (1024, 3)), near]).astype(np.float32)
    exact = mesh_signed_distance(mesh, queries)
    for resolution in (64, 96, 128):
        axes = [np.linspace(lo[d], hi[d], resolution) for d in (2, 1, 0)]
        z, y, x = np.meshgrid(*axes, indexing="ij")
        xyz = np.stack([x, y, z], -1)
        values = mesh_signed_distance(mesh, xyz)
        interpolated_tensor, corrections = hybrid_sdf(
            torch.from_numpy(queries)[None], torch.from_numpy(values)[None, None],
            torch.tensor(lo, dtype=torch.float32)[None], torch.tensor(hi, dtype=torch.float32)[None], mesh)
        interpolated = interpolated_tensor[0].numpy()
        error = np.abs(interpolated-exact)
        error_p95, error_max = float(np.quantile(error, .95)), float(error.max())
        if error_p95 <= .00075 and error_max <= .003:
            break
    else:
        worst = int(error.argmax())
        diagnostic = {"articulation": job["articulation"], "p95": error_p95, "max": error_max,
                      "query": queries[worst].tolist(), "exact": float(exact[worst]),
                      "interpolated": float(interpolated[worst])}
        (out / f"accuracy_failure_{job['articulation']:04d}.json").write_text(json.dumps(diagnostic, indent=2))
        raise ValueError(f"SDF interpolation did not pass accuracy gate: {diagnostic}")
    path = out / f"articulation_{job['articulation']:04d}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, points=points, normals=normals, areas=areas,
                        vertices=vertices, faces=faces, sdf=values, lo=lo.astype(np.float32),
                        hi=hi.astype(np.float32), ids=np.asarray(ids), rotations=np.asarray(rotations, np.float32),
                        translations=np.asarray(translations, np.float32))
    temp.replace(path)
    report = {"articulation": job["articulation"], "geometries": len(ids), "resolution": resolution,
              "sdf_error_p95_m": error_p95, "sdf_error_max_m": error_max, "rigid_error_max_m": max_error,
              "mesh_corrections_in_quality_check": corrections, "quality_queries": len(queries),
              "seconds": time.perf_counter()-started, "file": path.name}
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def prepare_cache(dataset, out, surface_points=512, seed=20261123, workers=4):
    dataset, out = Path(dataset), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    signature = source_signature(dataset, ("train", "validation"))
    settings = {"version": 2, "signature": signature, "surface_points": surface_points, "seed": seed,
                "sdf_lookup": "trilinear_with_exact_mesh_in_sign_mixed_cells"}
    config = out / "settings.json"
    if config.exists():
        old = json.loads(config.read_text())
        compatible_v1 = old == {k: settings[k] for k in ("signature", "surface_points", "seed")} | {"version": 1}
        if old != settings and not compatible_v1:
            raise ValueError("Cache source/config changed; use a new cache directory")
    config.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    groups = {}
    for split in ("train", "validation"):
        for path in sorted((dataset / "samples" / split).glob("*.npz")):
            with np.load(path) as sample:
                a, gid = int(sample["articulation_index"]), int(sample["geometry_id"])
            group = groups.setdefault(a, {"dataset": str(dataset.resolve()), "out": str(out.resolve()),
                                         "ids": [], "samples": [], "points": surface_points,
                                         "seed": seed, "articulation": a, "split": split})
            if group["split"] != split:
                raise ValueError("Articulation leaked across splits")
            group["ids"].append(gid)
            group["samples"].append(str(path.relative_to(dataset)))
    reports, missing = [], []
    for a, job in groups.items():
        path = out / f"articulation_{a:04d}.npz"
        if path.exists() and path.with_suffix(".json").exists():
            reports.append(json.loads(path.with_suffix(".json").read_text()))
        else:
            missing.append(job)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_build_articulation, job) for job in missing]
        for future in as_completed(futures):
            result = future.result()
            reports.append(result)
            print(f"CACHE {len(reports)}/{len(groups)} {json.dumps(result)}", flush=True)
    summary = {"settings": settings, "articulations": len(groups),
               "geometries": sum(len(j["ids"]) for j in groups.values()), "records": sorted(reports, key=lambda x: x["articulation"]),
               "test_features_prepared": False}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class SurfaceTrainingBank:
    def __init__(self, dataset, cache, split, device):
        self.device = device
        self.grids, self.meshes, mapping = {}, {}, {}
        self.mesh_corrections, self.sdf_queries = 0, 0
        import pyvista as pv
        for path in sorted(Path(cache).glob("articulation_*.npz")):
            with np.load(path) as a:
                key = int(path.stem.split("_")[-1])
                self.grids[key] = tuple(torch.as_tensor(a[k], device=device).float()
                                       for k in ("sdf", "lo", "hi"))
                faces = np.column_stack([np.full(len(a["faces"]), 3), a["faces"]])
                self.meshes[key] = pv.PolyData(a["vertices"], faces.ravel())
                for j, gid in enumerate(a["ids"]):
                    rotation, translation = a["rotations"][j], a["translations"][j]
                    mapping[int(gid)] = (key, a["points"] @ rotation+translation,
                                         a["normals"] @ rotation, a["areas"], rotation, translation)
        fields = {k: [] for k in ("targets", "response", "points", "normals", "areas", "rotations", "translations")}
        self.ids, self.articulations = [], []
        for path in sorted((Path(dataset) / "samples" / split).glob("*.npz")):
            with np.load(path) as a:
                gid = int(a["geometry_id"])
                key, p, n, area, rotation, translation = mapping[gid]
                fields["targets"].append(a["target_world_m"])
                fields["response"].append(a["response_real"]+1j*a["response_imag"])
                for name, value in zip(("points", "normals", "areas", "rotations", "translations"),
                                       (p, n, area, rotation, translation)):
                    fields[name].append(value)
                self.ids.append(gid)
                self.articulations.append(key)
        self.data = {k: torch.from_numpy(np.stack(v)).to(device) for k, v in fields.items()}
        if not all(torch.isfinite(v).all() for v in self.data.values()):
            raise ValueError("Nonfinite training bank")
        self.centers = torch.from_numpy(np.load(Path(dataset) / "array_metadata.npz")["centers_m"]).to(device)

    def batch(self, indices, target_indices):
        from algorithm.training.surface_hand_geometry import ray_sample_points
        index = torch.as_tensor(indices, device=self.device)
        t = torch.as_tensor(target_indices, device=self.device)
        if t.ndim == 1:
            t = t[None].expand(len(indices), -1)
        x, y = self.data["targets"][index[:, None], t], self.data["response"][index[:, None], t]
        return x, y, [self.data[k][index] for k in ("points", "normals", "areas")]

    def path_sdf(self, indices, targets, samples):
        from algorithm.training.surface_hand_geometry import ray_sample_points
        index = torch.as_tensor(indices, device=self.device)
        rays = ray_sample_points(targets, self.centers, samples)
        rotation = self.data["rotations"][index]
        translation = self.data["translations"][index]
        local = torch.einsum("btesj,bkj->btesk", rays-translation[:, None, None, None], rotation)
        values = []
        for i, g in enumerate(indices):
            key = self.articulations[g]
            sdf, count = hybrid_sdf(local[i:i+1], self.grids[key][0][None, None],
                                    self.grids[key][1][None], self.grids[key][2][None], self.meshes[key])
            self.mesh_corrections += count
            self.sdf_queries += sdf.numel()
            values.append(sdf)
        return torch.cat(values, 0)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", default="outputs/hand_phase_surrogate_bem_trajectory_v1")
    parser.add_argument("--output-dir", default=str(CACHE_DEFAULT))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare_cache(args.dataset, args.output_dir, workers=args.workers)
