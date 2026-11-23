"""Remesh closed surfaces for the BEM (placement uses physics.mesh_to_sdf._place_mesh)."""

import numpy as np
import warnings


def _max_edge_length(surface):
    vertices = np.asarray(surface.points, float)
    faces = np.asarray(surface.faces).reshape(-1, 4)[:, 1:].astype(np.int64)
    triangles = vertices[faces]
    edge01 = np.linalg.norm(triangles[:, 0] - triangles[:, 1], axis=1)
    edge12 = np.linalg.norm(triangles[:, 1] - triangles[:, 2], axis=1)
    edge20 = np.linalg.norm(triangles[:, 2] - triangles[:, 0], axis=1)
    return float(max(edge01.max(), edge12.max(), edge20.max()))


def _subdivide_closed(surface, element_size, max_subdivisions=4):
    """Topology-preserving fallback when pyacvd cannot produce a closed mesh."""
    result = surface.triangulate().clean()
    if result.n_open_edges:
        result = result.fill_holes(1.0).triangulate().clean()
    for _ in range(max_subdivisions):
        if not result.n_open_edges and _max_edge_length(result) <= element_size:
            return result
        result = result.subdivide(1, subfilter="linear").triangulate().clean()
    if result.n_open_edges:
        result = result.fill_holes(1.0).triangulate().clean()
    if result.n_open_edges:
        raise ValueError("subdivided fallback surface is not closed")
    return result


def remesh(surface, element_size):
    """Near-uniform triangulation with edge length ~ ``element_size`` (pyacvd clustering)."""
    import pyacvd

    surface = surface.triangulate().clean()
    if surface.n_open_edges:
        surface = surface.fill_holes(1.0).triangulate().clean()
    target_points = int(surface.area / (0.866 * element_size**2))
    clustering = pyacvd.Clustering(surface)
    while clustering.mesh.n_points < 3 * target_points:
        clustering.subdivide(2)
    # Clustering occasionally leaves a non-manifold spot; a slightly different
    # cluster count usually avoids it.
    best = None
    best_open_edges = None
    for factor in (1.0, 0.99, 1.01, 0.97, 1.03, 0.95, 1.05, 0.90, 1.10):
        clustering.cluster(int(target_points * factor))
        result = clustering.create_mesh().triangulate().clean()
        if result.n_open_edges:
            result = result.fill_holes(1.0).triangulate().clean()
        if not result.n_open_edges:
            return result
        if best is None or result.n_open_edges < best_open_edges:
            best = result
            best_open_edges = int(result.n_open_edges)
    if best is not None and best_open_edges <= max(32, int(0.002 * best.n_cells)):
        warnings.warn(
            f"pyacvd remesh left {best_open_edges} open edges across {best.n_cells} cells; "
            "using this near-closed surface to avoid excessive subdivision",
            RuntimeWarning,
        )
        return best
    return _subdivide_closed(surface, element_size)


def oriented_arrays(surface):
    """Vertices and faces with every face normal pointing out of the closed body."""
    oriented = surface.compute_normals(cell_normals=True, point_normals=False,
                                       auto_orient_normals=True, consistent_normals=True)
    vertices = np.asarray(oriented.points, float)
    faces = np.asarray(oriented.faces).reshape(-1, 4)[:, 1:].astype(np.int64)
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (cross * np.asarray(oriented.cell_data["Normals"])).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    return vertices, faces
