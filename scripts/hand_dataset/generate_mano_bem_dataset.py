"""Generate a resumable MANO-to-BEM complex-response dataset.

Each completed geometry is stored independently so interrupted runs can resume
without rebuilding existing labels.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyvista as pv


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from algorithm.bem.realtime import FocusSession  # noqa: E402
from algorithm.bem.scene_solver import BemSceneSolver, obstacle_surface, planes_from_config  # noqa: E402
from algorithm.config import SimulationConfig  # noqa: E402
from algorithm.hand.mano_model import (  # noqa: E402
    MANOHandModel,
    cap_open_boundaries,
    place_mano_mesh,
    polydata_from_arrays,
    write_vtk,
)
from algorithm.hand.procedural_rig import rotation_matrix_xyz  # noqa: E402
from algorithm.physics.transducer_array import TransducerArray  # noqa: E402
from run_ok_hand_bem_demo import _build_config, _write_yaml  # noqa: E402


SCHEMA_VERSION = 1
TARGET_CATEGORIES = {"uniform": 0, "near_hand": 1, "trajectory": 2}
WORKSPACE_LO = np.array([0.020, 0.020, 0.025], dtype=np.float64)
WORKSPACE_HI = np.array([0.160, 0.160, 0.145], dtype=np.float64)
# cupy.cuda.memory.OutOfMemoryError subclasses MemoryError; OOM surfaces are skipped
# per articulation instead of aborting the whole generation run.
RECOVERABLE_BEM_ERRORS = (FloatingPointError, np.linalg.LinAlgError, RuntimeError, ValueError, MemoryError)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default=str(ROOT / "data/freihand/training_mano.json"))
    parser.add_argument("--mano-model-dir", default=str(ROOT / "models/mano"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/hand_phase_surrogate_pilot_v1"))
    parser.add_argument("--num-geometries", type=int, default=500)
    parser.add_argument("--targets-per-geometry", type=int, default=64)
    parser.add_argument("--articulations", type=int, default=0,
                        help="Number of distinct hand articulations. When positive, overrides num-geometries as "
                             "articulations * rigid-variants-per-articulation.")
    parser.add_argument("--rigid-variants-per-articulation", type=int, default=1,
                        help="Rigid pose variants sampled for each fixed hand articulation.")
    parser.add_argument("--targets-per-variant", type=int, default=0,
                        help="Targets sampled for each rigid variant. When positive with --articulations, overrides "
                             "--targets-per-geometry.")
    parser.add_argument("--num-shapes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--teacher-backend", choices=["focus_session", "scene"], default="focus_session",
                        help="BEM response backend. focus_session matches the realtime 33.3/7.7 FPS path; "
                             "scene uses BemSceneSolver.target_response directly.")
    parser.add_argument("--teacher-profile", choices=["pilot", "high"], default="pilot")
    parser.add_argument("--obstacle-remesh", action=argparse.BooleanOptionalAction, default=False,
                        help="Remesh the closed MANO obstacle before BEM assembly")
    parser.add_argument("--bem-elements-per-wavelength", type=float, default=2.0,
                        help="BEM surface element density used when remeshing; 4.0 means about lambda/4")
    parser.add_argument("--target-mode", choices=["uniform", "trajectory", "mixed"], default="uniform",
                        help="Target sampling mode. trajectory samples an ordered moving target path for "
                             "FocusSession warm starts; uniform samples independent workspace targets; "
                             "mixed keeps the legacy uniform/near_hand/trajectory mixture.")
    parser.add_argument("--target-clearance-m", type=float, default=0.005)
    parser.add_argument("--max-bem-elements", type=int, default=0,
                        help="Skip an articulation when its remeshed BEM surface exceeds this element count; "
                             "0 disables the guard.")
    parser.add_argument("--slow-articulation-seconds", type=float, default=0.0,
                        help="Skip the remaining variants of an articulation after a completed geometry exceeds "
                             "this wall-clock time in seconds; 0 disables the guard.")
    parser.add_argument("--max-new", type=int, default=0,
                        help="Stop after this many new geometries; 0 processes all missing geometries")
    parser.add_argument("--stage", choices=["all", "geometry", "labels"], default="all",
                        help=argparse.SUPPRESS)
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def _normalize_dataset_args(args: argparse.Namespace) -> None:
    if args.articulations > 0:
        if args.rigid_variants_per_articulation <= 0:
            raise SystemExit("--rigid-variants-per-articulation must be positive")
        targets_per_variant = args.targets_per_variant or args.targets_per_geometry
        if targets_per_variant <= 0:
            raise SystemExit("--targets-per-variant must be positive")
        args.num_geometries = int(args.articulations) * int(args.rigid_variants_per_articulation)
        args.targets_per_geometry = int(targets_per_variant)
    else:
        args.articulations = int(args.num_geometries)
        args.rigid_variants_per_articulation = 1
        args.targets_per_variant = int(args.targets_per_geometry)


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            process_query_limited_information, False, int(pid)
        )
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _acquire_dataset_lock(output_dir: Path) -> Path:
    lock_path = output_dir / ".generation.lock"
    for _ in range(2):
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump({"pid": os.getpid(), "created_unix_s": time.time()}, stream)
            atexit.register(lambda: lock_path.unlink(missing_ok=True))
            return lock_path
        except FileExistsError:
            try:
                lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
                owner_pid = int(lock_data.get("pid", 0))
            except Exception:
                owner_pid = 0
            if _pid_is_running(owner_pid):
                raise RuntimeError(
                    f"Dataset generation is already running for {output_dir} (PID {owner_pid})"
                )
            lock_path.unlink(missing_ok=True)
    raise RuntimeError(f"Could not acquire dataset lock: {lock_path}")


def _load_freihand(path: Path) -> np.ndarray:
    annotations = json.loads(path.read_text(encoding="utf-8"))
    rows = [sample[0] if len(sample) == 1 and isinstance(sample[0], list) else sample
            for sample in annotations]
    values = np.asarray(rows, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 61:
        raise ValueError(f"Expected FreiHAND rows with at least 61 values, got {values.shape}")
    if not np.isfinite(values[:, :61]).all():
        raise ValueError("FreiHAND annotations contain NaN or Inf")
    return values[:, :61]


def _shape_splits(num_shapes: int, rng: np.random.Generator) -> list[str]:
    if num_shapes < 3:
        return ["train"] * num_shapes
    order = rng.permutation(num_shapes)
    n_validation = max(1, int(round(0.1 * num_shapes)))
    n_test = max(1, int(round(0.1 * num_shapes)))
    result = ["train"] * num_shapes
    for index in order[:n_validation]:
        result[int(index)] = "validation"
    for index in order[n_validation:n_validation + n_test]:
        result[int(index)] = "test_id"
    return result


def _manifest(args: argparse.Namespace, values: np.ndarray, output_dir: Path) -> dict:
    path = output_dir / "dataset.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        expected = {
            "schema_version": SCHEMA_VERSION,
            "seed": args.seed,
            "targets_per_geometry": args.targets_per_geometry,
            "articulations": args.articulations,
            "rigid_variants_per_articulation": args.rigid_variants_per_articulation,
            "targets_per_variant": args.targets_per_variant,
            "num_shapes": args.num_shapes,
            "teacher_backend": args.teacher_backend,
            "teacher_profile": args.teacher_profile,
            "obstacle_remesh": args.obstacle_remesh,
            "bem_elements_per_wavelength": args.bem_elements_per_wavelength,
            "target_mode": args.target_mode,
            "target_clearance_m": args.target_clearance_m,
        }
        legacy_defaults = {
            "obstacle_remesh": False,
            "bem_elements_per_wavelength": 2.0,
            "target_mode": "mixed",
            "teacher_backend": "scene",
            "articulations": data.get("num_geometries"),
            "rigid_variants_per_articulation": 1,
            "targets_per_variant": data.get("targets_per_geometry"),
        }
        mismatches = {}
        for key, value in expected.items():
            actual = data.get(key, legacy_defaults.get(key))
            if actual != value:
                mismatches[key] = (actual, value)
        if mismatches:
            raise ValueError(f"Existing dataset configuration differs: {mismatches}")
        if args.num_geometries > int(data.get("num_geometries", 0)):
            data["num_geometries"] = args.num_geometries
            _atomic_json(path, data)
        return data

    eligible = np.flatnonzero(np.max(np.abs(values[:, 48:58]), axis=1) <= 3.0)
    if len(eligible) < args.num_shapes:
        raise ValueError(f"Only {len(eligible)} bounded shapes are available")
    rng = np.random.default_rng(args.seed)
    shape_indices = rng.choice(eligible, size=args.num_shapes, replace=False).astype(int)
    data = {
        "schema_version": SCHEMA_VERSION,
        "created_unix_s": time.time(),
        "seed": args.seed,
        "num_geometries": args.num_geometries,
        "targets_per_geometry": args.targets_per_geometry,
        "articulations": args.articulations,
        "rigid_variants_per_articulation": args.rigid_variants_per_articulation,
        "targets_per_variant": args.targets_per_variant,
        "num_shapes": args.num_shapes,
        "shape_source_indices": shape_indices.tolist(),
        "shape_splits": _shape_splits(args.num_shapes, rng),
        "teacher_backend": args.teacher_backend,
        "teacher_profile": args.teacher_profile,
        "obstacle_remesh": args.obstacle_remesh,
        "bem_elements_per_wavelength": args.bem_elements_per_wavelength,
        "target_mode": args.target_mode,
        "target_clearance_m": args.target_clearance_m,
        "target_categories": TARGET_CATEGORIES,
        "input_schema": {
            "shape_beta": [10],
            "hand_pose": [45],
            "root_rotation": [3],
            "root_translation_m": [3],
            "target_world_m": ["N", 3],
            "articulation_index": [],
            "rigid_variant_index": [],
        },
        "label_schema": {
            "response_real": ["N", 256],
            "response_imag": ["N", 256],
        },
    }
    _atomic_json(path, data)
    return data


def _matrix_to_axis_angle(matrix: np.ndarray) -> np.ndarray:
    cosine = np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(cosine))
    if angle < 1.0e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ], dtype=np.float64)
    axis /= 2.0 * np.sin(angle)
    return axis * angle


def _make_geometry(
    model: MANOHandModel,
    values: np.ndarray,
    manifest: dict,
    geometry_index: int,
) -> dict:
    variants = int(manifest.get("rigid_variants_per_articulation", 1))
    articulation_index = geometry_index // variants
    rigid_variant_index = geometry_index % variants
    rng = np.random.default_rng(int(manifest["seed"]) + 104729 * articulation_index)
    variant_rng = np.random.default_rng(int(manifest["seed"]) + 104729 * articulation_index + 7919 * rigid_variant_index)
    shape_slot = articulation_index % int(manifest["num_shapes"])
    shape_source_index = int(manifest["shape_source_indices"][shape_slot])
    pose_source_index = int(rng.integers(0, len(values)))
    shape = values[shape_source_index, 48:58].astype(np.float64)
    hand_pose = values[pose_source_index, 3:48].astype(np.float64)
    pose = np.concatenate([np.zeros(3, dtype=np.float64), hand_pose])

    vertices, faces, joints = model.mesh_from_arrays(pose, shape)
    base_center_m = rng.uniform([0.085, 0.075, 0.065], [0.115, 0.125, 0.095])
    base_rotation_deg = rng.uniform([-12.0, -18.0, -12.0], [12.0, 18.0, 12.0])
    if rigid_variant_index == 0:
        center_m = base_center_m
        rotation_deg = base_rotation_deg
    else:
        center_m = base_center_m + variant_rng.uniform([-0.010, -0.010, -0.006], [0.010, 0.010, 0.006])
        rotation_deg = base_rotation_deg + variant_rng.uniform([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0])
    scene_vertices, scene_joints = place_mano_mesh(
        vertices,
        joints,
        center_m=center_m,
        rotation_deg=rotation_deg,
        scale=1.0,
        min_z=0.024,
    )
    scene_vertices, scene_faces = cap_open_boundaries(scene_vertices, faces)
    mesh = polydata_from_arrays(scene_vertices, scene_faces).triangulate().clean()
    mesh = mesh.compute_normals(
        cell_normals=True,
        point_normals=True,
        consistent_normals=True,
        auto_orient_normals=True,
        inplace=False,
    )
    if mesh.n_open_edges:
        raise ValueError(f"Generated MANO mesh has {mesh.n_open_edges} open edges")
    if not np.isfinite(mesh.points).all() or mesh.n_cells < 1500:
        raise ValueError("Generated MANO mesh is invalid")

    rotation = rotation_matrix_xyz(rotation_deg)
    return {
        "mesh": mesh,
        "shape_beta": shape,
        "hand_pose": hand_pose,
        "root_rotation": _matrix_to_axis_angle(rotation),
        "root_translation_m": np.asarray(scene_joints[0], dtype=np.float64),
        "scene_center_m": center_m,
        "scene_rotation_deg": rotation_deg,
        "articulation_index": articulation_index,
        "rigid_variant_index": rigid_variant_index,
        "shape_slot": shape_slot,
        "shape_source_index": shape_source_index,
        "pose_source_index": pose_source_index,
        "split": manifest["shape_splits"][shape_slot],
        "rng": rng,
    }


def _outside_with_clearance(
    mesh: pv.PolyData,
    candidates: np.ndarray,
    clearance_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = np.asarray(candidates, dtype=np.float64).reshape(-1, 3)
    cloud = pv.PolyData(candidates)
    selected = cloud.select_interior_points(
        mesh,
        method="signed_distance",
        check_surface=True,
    )
    inside = np.asarray(selected["selected_points"], dtype=bool)
    distance_data = cloud.compute_implicit_distance(mesh)
    distance = np.abs(np.asarray(distance_data["implicit_distance"], dtype=np.float64))
    valid = (~inside) & (distance >= clearance_m)
    return candidates[valid], distance[valid]


def _collect_targets(
    mesh: pv.PolyData,
    rng: np.random.Generator,
    count: int,
    clearance_m: float,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    if mode == "uniform":
        category_counts = {"uniform": count}
    elif mode == "trajectory":
        category_counts = {"trajectory": count}
    elif mode == "mixed":
        category_counts = {
            "uniform": int(round(0.50 * count)),
            "near_hand": int(round(0.30 * count)),
        }
        category_counts["trajectory"] = count - sum(category_counts.values())
    else:
        raise ValueError(f"Unknown target sampling mode: {mode!r}")
    accepted_points: list[np.ndarray] = []
    accepted_categories: list[np.ndarray] = []

    for category, needed in category_counts.items():
        points: list[np.ndarray] = []
        for _ in range(100):
            remaining = needed - sum(len(batch) for batch in points)
            if remaining <= 0:
                break
            batch_size = max(64, 8 * remaining)
            if category == "uniform":
                candidates = rng.uniform(WORKSPACE_LO, WORKSPACE_HI, size=(batch_size, 3))
            elif category == "near_hand":
                bounds = np.asarray(mesh.bounds, dtype=np.float64).reshape(3, 2)
                lo = np.maximum(WORKSPACE_LO, bounds[:, 0] - 0.040)
                hi = np.minimum(WORKSPACE_HI, bounds[:, 1] + 0.040)
                candidates = rng.uniform(lo, hi, size=(batch_size, 3))
            elif mode == "trajectory":
                path_count = max(batch_size, needed * 4)
                t = np.linspace(0.0, 1.0, path_count, endpoint=False)
                phase = float(rng.uniform(0.0, 2.0 * np.pi))
                radius = float(rng.uniform(0.020, 0.050))
                center_xy = rng.uniform([0.060, 0.060], [0.100, 0.100])
                z0 = float(rng.uniform(0.050, 0.120))
                drift = rng.uniform([-0.020, -0.020, -0.012], [0.020, 0.020, 0.012])
                theta = phase + 2.0 * np.pi * t
                candidates = np.column_stack([
                    center_xy[0] + drift[0] * (t - 0.5) + radius * np.cos(theta),
                    center_xy[1] + drift[1] * (t - 0.5) + radius * np.sin(theta),
                    z0 + drift[2] * (t - 0.5) + 0.006 * np.sin(2.0 * theta),
                ])
                candidates = np.clip(candidates, WORKSPACE_LO, WORKSPACE_HI)
            else:
                angles = rng.uniform(0.0, 2.0 * np.pi, size=batch_size)
                radii = rng.uniform(0.015, 0.060, size=batch_size)
                center_xy = rng.uniform([0.065, 0.065], [0.095, 0.095])
                z0 = float(rng.uniform(0.045, 0.115))
                candidates = np.column_stack([
                    center_xy[0] + radii * np.cos(angles),
                    center_xy[1] + radii * np.sin(angles),
                    z0 + 0.006 * np.sin(2.0 * angles),
                ])
                candidates = np.clip(candidates, WORKSPACE_LO, WORKSPACE_HI)

            valid, distance = _outside_with_clearance(mesh, candidates, clearance_m)
            if category == "near_hand":
                valid = valid[distance <= 0.040]
            if len(valid):
                points.append(valid[:remaining])
        if sum(len(batch) for batch in points) < needed:
            raise RuntimeError(f"Could not sample {needed} valid {category} targets")
        category_points = np.concatenate(points, axis=0)[:needed]
        accepted_points.append(category_points)
        accepted_categories.append(np.full(needed, TARGET_CATEGORIES[category], dtype=np.uint8))

    targets = np.concatenate(accepted_points, axis=0)
    categories = np.concatenate(accepted_categories, axis=0)
    if mode == "trajectory":
        return targets, categories
    order = rng.permutation(len(targets))
    return targets[order], categories[order]


def _teacher_config(
    mesh_file: Path,
    mesh: pv.PolyData,
    first_target: np.ndarray,
    geometry_dir: Path,
    profile: str,
    *,
    obstacle_remesh: bool,
    bem_elements_per_wavelength: float,
) -> Path:
    points = np.asarray(mesh.points, dtype=np.float64)
    mesh_center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    raw = _build_config(mesh_file.resolve(), mesh_center, first_target, geometry_dir)
    raw["obstacles"][0]["remesh"] = bool(obstacle_remesh)
    raw["solver"]["bem_elements_per_wavelength"] = float(bem_elements_per_wavelength)
    if profile == "high":
        raw["solver"].update({
            "bem_rtol": 1.0e-4,
            "bem_source_orders": [8, 32],
            "bem_near_source_orders": [16, 64],
        })
    return _write_yaml(raw, geometry_dir / "scene.yaml")


def _release_solver(solver: BemSceneSolver | None) -> None:
    if solver is not None:
        solver.close()
    gc.collect()
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def _release_cuda_memory() -> None:
    gc.collect()
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def _surface_from_config(cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    vertices, faces, offset = [], [], 0
    element_size = cfg.wavelength / float(cfg.solver.get("bem_elements_per_wavelength", 5.0))
    for obstacle in cfg.obstacles:
        v, f = obstacle_surface(obstacle, element_size)
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    if not vertices:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(vertices), np.concatenate(faces)


def _focus_session_target_response(
    cfg: SimulationConfig,
    targets: np.ndarray,
) -> tuple[np.ndarray, int, TransducerArray]:
    transducers = TransducerArray(cfg)
    vertices, faces = _surface_from_config(cfg)
    session = FocusSession(
        transducers.centers,
        cfg.specs.diameter,
        k=cfg.k0,
        planes=planes_from_config(cfg),
        rtol=float(cfg.solver.get("bem_rtol", 1e-2)),
    )
    session.set_surface(vertices, faces, rigid_motion=False)

    rows = []
    for slot, target in enumerate(np.atleast_2d(np.asarray(targets, dtype=np.float64))):
        row = session.response_row(target, slot=slot)
        rows.append(row.get() if hasattr(row, "get") else np.asarray(row))
    response = np.asarray(rows) * transducers.amplitudes[None, :]
    bem_elements = int(session.bem.n if session.bem is not None else 0)
    session.bem = None
    _release_cuda_memory()
    return response, bem_elements, transducers


def _response_rows_from_focus_session(
    session: FocusSession,
    targets: np.ndarray,
    amplitudes: np.ndarray,
    sequential_slot: int | None = None,
) -> np.ndarray:
    rows = []
    for slot, target in enumerate(np.atleast_2d(np.asarray(targets, dtype=np.float64))):
        row = session.response_row(target, slot=slot if sequential_slot is None else sequential_slot)
        rows.append(row.get() if hasattr(row, "get") else np.asarray(row))
    return np.asarray(rows) * amplitudes[None, :]


def _safe_focus_session_response(
    transducers: TransducerArray,
    cfg: SimulationConfig,
    vertices: np.ndarray,
    faces: np.ndarray,
    targets: np.ndarray,
    sequential_slot: int | None = None,
) -> np.ndarray:
    session = FocusSession(
        transducers.centers,
        cfg.specs.diameter,
        k=cfg.k0,
        planes=planes_from_config(cfg),
        rtol=float(cfg.solver.get("bem_rtol", 1e-2)),
        block_size=None,
    )
    session.set_surface(vertices, faces, rigid_motion=False)
    try:
        return _response_rows_from_focus_session(session, targets, transducers.amplitudes, sequential_slot)
    finally:
        session.bem = None
        _release_cuda_memory()


def _rigid_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"Rigid transform needs matching Nx3 arrays, got {source.shape} and {target.shape}")
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    x = source - source_center
    y = target - target_center
    u, _, vt = np.linalg.svd(x.T @ y)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1.0
        rotation = vt.T @ u.T
    translation = target_center - source_center @ rotation
    return rotation, translation


def _sample_path(output_dir: Path, split: str, geometry_index: int) -> Path:
    return output_dir / "samples" / split / f"geometry_{geometry_index:06d}.npz"


def _geometry_input_path(output_dir: Path, geometry_index: int) -> Path:
    return output_dir / "geometry" / f"{geometry_index:06d}" / "inputs.npz"


def _prepare_geometry_stage(
    args: argparse.Namespace,
    values: np.ndarray,
    manifest: dict,
    output_dir: Path,
) -> int:
    pending = []
    for geometry_index in range(args.num_geometries):
        shape_slot = (geometry_index // int(manifest.get("rigid_variants_per_articulation", 1))) % int(manifest["num_shapes"])
        split = manifest["shape_splits"][shape_slot]
        if _sample_path(output_dir, split, geometry_index).is_file():
            continue
        if _geometry_input_path(output_dir, geometry_index).is_file():
            continue
        pending.append(geometry_index)
        if args.max_new and len(pending) >= args.max_new:
            break
    if not pending:
        return 0

    model = MANOHandModel(args.mano_model_dir, hand="right", device="cpu")
    prepared = 0
    for geometry_index in pending:
        shape_slot = (geometry_index // int(manifest.get("rigid_variants_per_articulation", 1))) % int(manifest["num_shapes"])
        split = manifest["shape_splits"][shape_slot]
        input_path = _geometry_input_path(output_dir, geometry_index)

        geometry_started = time.perf_counter()
        try:
            geometry = _make_geometry(model, values, manifest, geometry_index)
            targets, target_category = _collect_targets(
                geometry["mesh"],
                geometry["rng"],
                args.targets_per_geometry,
                args.target_clearance_m,
                args.target_mode,
            )
            geometry_dir = input_path.parent
            write_vtk(
                geometry_dir / "hand.vtk",
                np.asarray(geometry["mesh"].points),
                np.asarray(geometry["mesh"].faces).reshape(-1, 4)[:, 1:],
            )
            _atomic_npz(
                input_path,
                geometry_id=np.int64(geometry_index),
                split=np.asarray(geometry["split"]),
                shape_slot=np.int32(geometry["shape_slot"]),
                shape_source_index=np.int64(geometry["shape_source_index"]),
                pose_source_index=np.int64(geometry["pose_source_index"]),
                shape_beta=np.asarray(geometry["shape_beta"], dtype=np.float32),
                hand_pose=np.asarray(geometry["hand_pose"], dtype=np.float32),
                root_rotation=np.asarray(geometry["root_rotation"], dtype=np.float32),
                root_translation_m=np.asarray(geometry["root_translation_m"], dtype=np.float32),
                scene_center_m=np.asarray(geometry["scene_center_m"], dtype=np.float32),
                scene_rotation_deg=np.asarray(geometry["scene_rotation_deg"], dtype=np.float32),
                articulation_index=np.int64(geometry["articulation_index"]),
                rigid_variant_index=np.int32(geometry["rigid_variant_index"]),
                target_world_m=np.asarray(targets, dtype=np.float32),
                target_category=np.asarray(target_category, dtype=np.uint8),
                preparation_seconds=np.float32(time.perf_counter() - geometry_started),
            )
            prepared += 1
            print(json.dumps({
                "stage": "geometry",
                "geometry": geometry_index,
                "split": split,
                "targets": len(targets),
                "seconds": round(time.perf_counter() - geometry_started, 2),
            }))
        except Exception as exc:
            failure = {
                "stage": "geometry",
                "geometry": geometry_index,
                "error": f"{type(exc).__name__}: {exc}",
                "time_unix_s": time.time(),
            }
            with (output_dir / "failures.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(failure) + "\n")
            print(json.dumps(failure), file=sys.stderr)
            if args.stop_on_error:
                raise
    return prepared


def _run_geometry_subprocess() -> None:
    forwarded: list[str] = []
    skip_next = False
    for argument in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if argument == "--stage":
            skip_next = True
            continue
        forwarded.append(argument)
    command = [sys.executable, str(Path(__file__).resolve()), *forwarded, "--stage", "geometry"]
    completed = subprocess.run(command, cwd=str(ROOT), check=False)
    if completed.returncode:
        raise RuntimeError(f"MANO geometry subprocess failed with exit code {completed.returncode}")


def _write_progress(output_dir: Path, manifest: dict, started: float, failures: int) -> dict:
    completed = sum(1 for _ in (output_dir / "samples").glob("**/geometry_*.npz"))
    skipped = len(_load_skipped_articulations(output_dir))
    progress = {
        "completed_geometries": completed,
        "requested_geometries": int(manifest["num_geometries"]),
        "completed_labels": completed * int(manifest["targets_per_geometry"]),
        "skipped_articulations": skipped,
        "failures": failures,
        "elapsed_s": time.perf_counter() - started,
        "updated_unix_s": time.time(),
    }
    _atomic_json(output_dir / "progress.json", progress)
    return progress


def _load_skipped_articulations(output_dir: Path) -> set[int]:
    path = output_dir / "skipped_articulations.jsonl"
    skipped: set[int] = set()
    if not path.is_file():
        return skipped
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "articulation" in item:
                skipped.add(int(item["articulation"]))
    return skipped


def _record_skipped_articulation(
    output_dir: Path,
    skipped_articulations: set[int],
    articulation_index: int,
    reason: str,
    **details,
) -> bool:
    articulation_index = int(articulation_index)
    if articulation_index in skipped_articulations:
        return False
    skipped_articulations.add(articulation_index)
    record = {
        "articulation": articulation_index,
        "reason": reason,
        "time_unix_s": time.time(),
        **details,
    }
    with (output_dir / "skipped_articulations.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps({"warning": "skip_articulation", **record}), file=sys.stderr)
    return True


def _scan_existing_slow_articulations(
    output_dir: Path,
    skipped_articulations: set[int],
    *,
    max_bem_elements: int,
    slow_articulation_seconds: float,
) -> None:
    if max_bem_elements <= 0 and slow_articulation_seconds <= 0:
        return
    for sample_path in (output_dir / "samples").glob("**/geometry_*.npz"):
        try:
            with np.load(sample_path, allow_pickle=False) as sample:
                articulation_index = int(sample["articulation_index"])
                geometry_id = int(sample["geometry_id"])
                bem_elements = int(sample["bem_elements"])
                seconds = float(sample["geometry_seconds"] if "geometry_seconds" in sample else sample["label_seconds"])
        except Exception:
            continue
        if max_bem_elements > 0 and bem_elements > max_bem_elements:
            _record_skipped_articulation(
                output_dir,
                skipped_articulations,
                articulation_index,
                "max_bem_elements_existing_sample",
                geometry=geometry_id,
                bem_elements=bem_elements,
                max_bem_elements=int(max_bem_elements),
                sample=str(sample_path.relative_to(output_dir)),
            )
        elif slow_articulation_seconds > 0 and seconds > slow_articulation_seconds:
            _record_skipped_articulation(
                output_dir,
                skipped_articulations,
                articulation_index,
                "slow_existing_sample",
                geometry=geometry_id,
                seconds=round(seconds, 3),
                slow_articulation_seconds=float(slow_articulation_seconds),
                sample=str(sample_path.relative_to(output_dir)),
            )


def main() -> None:
    args = parse_args()
    _normalize_dataset_args(args)
    if args.num_geometries <= 0 or args.targets_per_geometry <= 0 or args.num_shapes <= 0:
        raise SystemExit("Geometry, target and shape counts must be positive")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage != "geometry":
        _acquire_dataset_lock(output_dir)
    values = _load_freihand(Path(args.annotations))
    manifest = _manifest(args, values, output_dir)
    if args.stage == "geometry":
        prepared = _prepare_geometry_stage(args, values, manifest, output_dir)
        print(json.dumps({"prepared_geometries": prepared}, indent=2))
        return
    if args.stage == "all":
        _run_geometry_subprocess()

    started = time.perf_counter()
    generated = 0
    failures = 0
    skipped_articulations = _load_skipped_articulations(output_dir)
    _scan_existing_slow_articulations(
        output_dir,
        skipped_articulations,
        max_bem_elements=int(args.max_bem_elements),
        slow_articulation_seconds=float(args.slow_articulation_seconds),
    )
    focus_session: FocusSession | None = None
    focus_articulation: int | None = None
    focus_base_vertices: np.ndarray | None = None
    focus_base_faces: np.ndarray | None = None
    focus_base_native_points: np.ndarray | None = None
    focus_transducers: TransducerArray | None = None

    try:
      for geometry_index in range(args.num_geometries):
        input_path = _geometry_input_path(output_dir, geometry_index)
        if not input_path.is_file():
            continue
        with np.load(input_path, allow_pickle=False) as cached:
            split = str(cached["split"].item())
            articulation_index_for_skip = int(
                cached["articulation_index"] if "articulation_index" in cached.files else geometry_index
            )
        if articulation_index_for_skip in skipped_articulations:
            continue
        sample_path = _sample_path(output_dir, split, geometry_index)
        if sample_path.is_file():
            continue
        if args.max_new and generated >= args.max_new:
            break

        geometry_dir = output_dir / "geometry" / f"{geometry_index:06d}"
        solver = None
        geometry_started = time.perf_counter()
        try:
            with np.load(input_path, allow_pickle=False) as cached:
                inputs = {name: cached[name] for name in cached.files}
            targets = np.asarray(inputs["target_world_m"], dtype=np.float64)
            target_category = np.asarray(inputs["target_category"], dtype=np.uint8)
            articulation_index = int(inputs.get("articulation_index", geometry_index))
            rigid_variant_index = int(inputs.get("rigid_variant_index", 0))
            mesh_file = geometry_dir / "hand.vtk"
            mesh = pv.read(mesh_file).extract_surface(
                algorithm="dataset_surface"
            ).triangulate().clean()
            cfg_path = _teacher_config(
                mesh_file,
                mesh,
                targets[0],
                geometry_dir,
                args.teacher_profile,
                obstacle_remesh=args.obstacle_remesh,
                bem_elements_per_wavelength=args.bem_elements_per_wavelength,
            )
            cfg = SimulationConfig.from_yaml(str(cfg_path))
            label_started = time.perf_counter()
            if args.teacher_backend == "focus_session":
                current_surface_vertices = None
                current_surface_faces = None
                if focus_session is None or focus_articulation != articulation_index:
                    if focus_session is not None:
                        focus_session.bem = None
                        _release_cuda_memory()
                    base_geometry_index = articulation_index * int(manifest.get("rigid_variants_per_articulation", 1))
                    base_geometry_dir = output_dir / "geometry" / f"{base_geometry_index:06d}"
                    base_mesh_file = base_geometry_dir / "hand.vtk"
                    if not base_mesh_file.is_file():
                        raise FileNotFoundError(f"Base articulation mesh not found: {base_mesh_file}")
                    base_mesh = pv.read(base_mesh_file).extract_surface(
                        algorithm="dataset_surface"
                    ).triangulate().clean()
                    base_cfg_path = _teacher_config(
                        base_mesh_file,
                        base_mesh,
                        targets[0],
                        base_geometry_dir,
                        args.teacher_profile,
                        obstacle_remesh=args.obstacle_remesh,
                        bem_elements_per_wavelength=args.bem_elements_per_wavelength,
                    )
                    base_cfg = SimulationConfig.from_yaml(str(base_cfg_path))
                    focus_transducers = TransducerArray(base_cfg)
                    focus_base_vertices, focus_base_faces = _surface_from_config(base_cfg)
                    if args.max_bem_elements > 0 and len(focus_base_faces) > int(args.max_bem_elements):
                        _record_skipped_articulation(
                            output_dir,
                            skipped_articulations,
                            articulation_index,
                            "max_bem_elements",
                            geometry=geometry_index,
                            rigid_variant=rigid_variant_index,
                            bem_elements=int(len(focus_base_faces)),
                            max_bem_elements=int(args.max_bem_elements),
                        )
                        focus_session = None
                        focus_articulation = None
                        focus_base_vertices = None
                        focus_base_faces = None
                        focus_base_native_points = None
                        focus_transducers = None
                        _release_cuda_memory()
                        continue
                    focus_base_native_points = np.asarray(base_mesh.points, dtype=np.float64)
                    focus_session = FocusSession(
                        focus_transducers.centers,
                        base_cfg.specs.diameter,
                        k=base_cfg.k0,
                        planes=planes_from_config(base_cfg),
                        rtol=float(base_cfg.solver.get("bem_rtol", 1e-2)),
                    )
                    try:
                        focus_session.set_surface(focus_base_vertices, focus_base_faces, rigid_motion=False)
                    except RECOVERABLE_BEM_ERRORS as exc:
                        _record_skipped_articulation(
                            output_dir,
                            skipped_articulations,
                            articulation_index,
                            "gpu_out_of_memory" if isinstance(exc, MemoryError) else "focus_session_assemble_failed",
                            geometry=geometry_index,
                            rigid_variant=rigid_variant_index,
                            bem_elements=int(len(focus_base_faces)),
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        if focus_session is not None:
                            focus_session.bem = None
                        focus_session = None
                        focus_articulation = None
                        focus_base_vertices = None
                        focus_base_faces = None
                        focus_base_native_points = None
                        focus_transducers = None
                        _release_cuda_memory()
                        continue
                    focus_articulation = articulation_index

                if focus_session is None or focus_transducers is None:
                    raise RuntimeError("FocusSession was not initialized")
                sequential_slot = 0 if args.target_mode == "trajectory" else None
                current_surface_vertices = focus_base_vertices
                current_surface_faces = focus_base_faces
                if rigid_variant_index != 0:
                    if focus_base_vertices is None or focus_base_faces is None or focus_base_native_points is None:
                        raise RuntimeError("FocusSession base surface was not initialized")
                    rotation, translation = _rigid_transform(
                        focus_base_native_points,
                        np.asarray(mesh.points, dtype=np.float64),
                    )
                    moved_vertices = focus_base_vertices @ rotation + translation
                    try:
                        focus_session.set_surface(moved_vertices, focus_base_faces, rigid_motion=True)
                    except RECOVERABLE_BEM_ERRORS as exc:
                        _record_skipped_articulation(
                            output_dir,
                            skipped_articulations,
                            articulation_index,
                            "gpu_out_of_memory" if isinstance(exc, MemoryError) else "focus_session_rigid_motion_failed",
                            geometry=geometry_index,
                            rigid_variant=rigid_variant_index,
                            bem_elements=int(len(focus_base_faces)),
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        if focus_session is not None:
                            focus_session.bem = None
                        focus_session = None
                        focus_articulation = None
                        _release_cuda_memory()
                        continue
                    current_surface_vertices = moved_vertices
                    current_surface_faces = focus_base_faces

                try:
                    response = _response_rows_from_focus_session(
                        focus_session,
                        targets,
                        focus_transducers.amplitudes,
                        sequential_slot,
                    )
                except RECOVERABLE_BEM_ERRORS as exc:
                    if current_surface_vertices is None or current_surface_faces is None:
                        raise
                    if isinstance(exc, MemoryError):
                        _record_skipped_articulation(
                            output_dir,
                            skipped_articulations,
                            articulation_index,
                            "gpu_out_of_memory",
                            geometry=geometry_index,
                            rigid_variant=rigid_variant_index,
                            bem_elements=int(len(current_surface_faces)),
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        if focus_session is not None:
                            focus_session.bem = None
                        focus_session = None
                        focus_articulation = None
                        _release_cuda_memory()
                        continue
                    print(json.dumps({
                        "geometry": geometry_index,
                        "warning": "focus_session_fast_path_failed",
                        "fallback": "focus_session_no_block_jacobi",
                        "error": f"{type(exc).__name__}: {exc}",
                    }), file=sys.stderr)
                    if focus_session is not None:
                        focus_session.bem = None
                    focus_session = None
                    focus_articulation = None
                    _release_cuda_memory()
                    try:
                        response = _safe_focus_session_response(
                            focus_transducers,
                            cfg,
                            current_surface_vertices,
                            current_surface_faces,
                            targets,
                            sequential_slot,
                        )
                    except RECOVERABLE_BEM_ERRORS as fallback_exc:
                        _record_skipped_articulation(
                            output_dir,
                            skipped_articulations,
                            articulation_index,
                            "focus_session_response_failed",
                            geometry=geometry_index,
                            rigid_variant=rigid_variant_index,
                            bem_elements=int(len(current_surface_faces)),
                            fast_path_error=f"{type(exc).__name__}: {exc}",
                            fallback_error=f"{type(fallback_exc).__name__}: {fallback_exc}",
                        )
                        focus_session = None
                        focus_articulation = None
                        _release_cuda_memory()
                        continue
                bem_elements = int(
                    len(current_surface_faces) if current_surface_faces is not None
                    else (focus_session.bem.n if focus_session is not None and focus_session.bem is not None else 0)
                )
                transducers = focus_transducers
            else:
                solver = BemSceneSolver(cfg)
                response = solver.target_response(targets)
                bem_elements = int(solver.bem.n)
                transducers = solver.transducers
                if args.max_bem_elements > 0 and bem_elements > int(args.max_bem_elements):
                    _record_skipped_articulation(
                        output_dir,
                        skipped_articulations,
                        articulation_index,
                        "max_bem_elements",
                        geometry=geometry_index,
                        rigid_variant=rigid_variant_index,
                        bem_elements=int(bem_elements),
                        max_bem_elements=int(args.max_bem_elements),
                    )
                    continue
            label_s = time.perf_counter() - label_started
            if response.shape != (args.targets_per_geometry, 256):
                raise ValueError(f"Unexpected response shape {response.shape}")
            if not np.isfinite(response.real).all() or not np.isfinite(response.imag).all():
                raise ValueError("BEM response contains NaN or Inf")

            if not (output_dir / "array_metadata.npz").is_file():
                _atomic_npz(
                    output_dir / "array_metadata.npz",
                    centers_m=np.asarray(transducers.centers, dtype=np.float32),
                    amplitudes=np.asarray(transducers.amplitudes, dtype=np.float32),
                )
            _atomic_npz(
                sample_path,
                geometry_id=np.int64(geometry_index),
                split=np.asarray(split),
                shape_slot=np.int32(inputs["shape_slot"]),
                shape_source_index=np.int64(inputs["shape_source_index"]),
                pose_source_index=np.int64(inputs["pose_source_index"]),
                shape_beta=np.asarray(inputs["shape_beta"], dtype=np.float32),
                hand_pose=np.asarray(inputs["hand_pose"], dtype=np.float32),
                root_rotation=np.asarray(inputs["root_rotation"], dtype=np.float32),
                root_translation_m=np.asarray(inputs["root_translation_m"], dtype=np.float32),
                scene_center_m=np.asarray(inputs["scene_center_m"], dtype=np.float32),
                scene_rotation_deg=np.asarray(inputs["scene_rotation_deg"], dtype=np.float32),
                articulation_index=np.int64(articulation_index),
                rigid_variant_index=np.int32(rigid_variant_index),
                target_world_m=np.asarray(targets, dtype=np.float32),
                target_category=np.asarray(target_category, dtype=np.uint8),
                response_real=np.asarray(response.real, dtype=np.float32),
                response_imag=np.asarray(response.imag, dtype=np.float32),
                bem_elements=np.int32(bem_elements),
                teacher_backend=np.asarray(args.teacher_backend),
                obstacle_remesh=np.asarray(args.obstacle_remesh),
                bem_elements_per_wavelength=np.float32(args.bem_elements_per_wavelength),
                preparation_seconds=np.float32(inputs["preparation_seconds"]),
                label_seconds=np.float32(label_s),
                geometry_seconds=np.float32(time.perf_counter() - geometry_started),
            )
            generated += 1
            progress = _write_progress(output_dir, manifest, started, failures)
            print(json.dumps({
                "geometry": geometry_index,
                "split": split,
                "targets": len(targets),
                "teacher_backend": args.teacher_backend,
                "articulation": articulation_index,
                "rigid_variant": rigid_variant_index,
                "bem_elements": int(bem_elements),
                "seconds": round(time.perf_counter() - geometry_started, 2),
                "completed": progress["completed_geometries"],
            }))
            geometry_s = time.perf_counter() - geometry_started
            if args.slow_articulation_seconds > 0 and geometry_s > float(args.slow_articulation_seconds):
                _record_skipped_articulation(
                    output_dir,
                    skipped_articulations,
                    articulation_index,
                    "slow_geometry",
                    geometry=geometry_index,
                    rigid_variant=rigid_variant_index,
                    seconds=round(geometry_s, 3),
                    slow_articulation_seconds=float(args.slow_articulation_seconds),
                    bem_elements=int(bem_elements),
                )
        except Exception as exc:
            failures += 1
            failure = {
                "geometry": geometry_index,
                "error": f"{type(exc).__name__}: {exc}",
                "time_unix_s": time.time(),
            }
            with (output_dir / "failures.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(failure) + "\n")
            print(json.dumps(failure), file=sys.stderr)
            if args.stop_on_error:
                raise
        finally:
            _release_solver(solver)
    finally:
        if focus_session is not None:
            focus_session.bem = None
            _release_cuda_memory()

    progress = _write_progress(output_dir, manifest, started, failures)
    print(json.dumps(progress, indent=2))


if __name__ == "__main__":
    main()
