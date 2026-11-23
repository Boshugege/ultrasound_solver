"""Geometry-only features: area quadrature, signed distance and ray sampling."""
import numpy as np
import torch
import torch.nn.functional as F


def sample_surface(vertices, faces, count=512, seed=0):
    """Stratified area samples with outward normals inherited from oriented faces.

    Returns world-space points, unit normals, and Monte Carlo area weights.
    These samples are not a converged BEM discretization.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if count < 1 or vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Expected vertices (V,3), triangles (F,3), positive count")
    if len(faces) == 0 or not np.isfinite(vertices).all():
        raise ValueError("Surface is empty or nonfinite")
    tri = vertices[faces]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    norm = np.linalg.norm(cross, axis=-1)
    valid = norm > 1e-14
    tri, cross, norm = tri[valid], cross[valid], norm[valid]
    if not len(norm):
        raise ValueError("Surface has zero area")
    area = norm / 2
    rng = np.random.default_rng(seed)
    fraction = (np.arange(count) + rng.random(count))/count
    choice = np.searchsorted(np.cumsum(area)/area.sum(), fraction)
    uv = rng.random((count, 2))
    root = np.sqrt(uv[:, :1])
    bary = np.concatenate([1-root, root*(1-uv[:, 1:]), root*uv[:, 1:]], axis=1)
    points = (tri[choice]*bary[:, :, None]).sum(axis=1)
    normals = cross[choice]/norm[choice, None]
    weights = np.full(count, area.sum()/count)
    return points.astype(np.float32), normals.astype(np.float32), weights.astype(np.float32)


def load_closed_surface(path):
    """Read a closed mesh and consistently orient normals into the exterior."""
    import pyvista as pv
    mesh = pv.read(path).extract_surface(algorithm="dataset_surface").triangulate().clean()
    if not mesh.is_manifold or mesh.n_open_edges:
        raise ValueError("Signed distance requires a closed manifold surface")
    mesh = mesh.compute_normals(cell_normals=True, point_normals=False,
                                consistent_normals=True, auto_orient_normals=True,
                                split_vertices=False, inplace=False)
    return mesh


def mesh_signed_distance(mesh, points):
    """Exact mesh-distance preprocessing (VTK); positive outside, negative inside.

    CPU preprocessing is not differentiable. Training on a fixed geometry can use
    these cached features; target/pose optimization should use an SDF sampler.
    """
    import pyvista as pv
    points = np.asarray(points)
    values = pv.PolyData(points.reshape(-1, 3).astype(np.float64)).compute_implicit_distance(mesh)
    return np.asarray(values["implicit_distance"], dtype=np.float32).reshape(points.shape[:-1])


def ray_sample_points(targets, centers, samples=48):
    """Midpoints of equal path intervals, (...,T,E,S,3), differentiable."""
    if samples < 2:
        raise ValueError("At least two ray samples required")
    t = (torch.arange(samples, device=targets.device, dtype=targets.dtype)+.5)/samples
    ray = targets[..., :, None, :] - centers
    return centers[:, None, :] + ray[..., None, :] * t[:, None]


def sample_sdf_volume(points, values_zyx, lo_xyz, hi_xyz):
    """Differentiable trilinear world SDF lookup; reject outside-grid queries.

    points: (B,...,3); values: (B,1,Z,Y,X), meters.
    lo/hi: (B,3); grid values lie at endpoints (align_corners=True).
    """
    b = points.shape[0]
    if values_zyx.ndim != 5 or values_zyx.shape[:2] != (b, 1):
        raise ValueError("SDF must have shape (B,1,Z,Y,X)")
    if lo_xyz.shape != (b, 3) or hi_xyz.shape != (b, 3) or (hi_xyz <= lo_xyz).any():
        raise ValueError("Invalid world-space SDF bounds")
    flat = points.reshape(b, -1, 3)
    grid = 2*(flat-lo_xyz[:, None])/(hi_xyz-lo_xyz)[:, None]-1
    if not torch.isfinite(grid).all() or (grid.abs() > 1+1e-5).any():
        raise ValueError("Ray leaves SDF volume: enlarge the volume instead of clamping")
    sampled = F.grid_sample(values_zyx, grid.reshape(b, 1, 1, -1, 3),
                            mode="bilinear", align_corners=True)
    return sampled.reshape(points.shape[:-1])
