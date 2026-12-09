from importlib import util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

GPU = util.find_spec("cupy") is not None
K = 2 * np.pi * 40000.0 / 346.0


def small_config(obstacles=(), boundary=None, grid=26):
    """2 x 2 array in a 5 cm cube; the grid only samples the BEM field."""
    from algorithm.config import SimulationConfig
    import yaml

    directory = Path(tempfile.mkdtemp())
    raw = {
        "mode": "phase_optimization", "algorithm": "adjoint",
        "physics": {"sound_speed": 346.0, "medium_density": 1.21},
        "transducer_specs": {"frequency": 40000.0, "array_n": 2, "diameter": 0.009, "pitch": 0.0105,
                             "geometry": "ideal_grid"},
        "domain": {"box_size": [0.05] * 3, "grid_size": [grid] * 3},
        "boundary_conditions": boundary or {"-x": "open", "+x": "open", "-y": "open", "+y": "open",
                                            "-z": "reflecting", "+z": "open"},
        "targets": [{"point": [0.025, 0.025, 0.044]}],
        "obstacles": list(obstacles),
        "solver": {"backend": "bem", "bem_rtol": 1e-6},
        "training": {"phase_basis_file": str(directory / "basis.npy")},
        "io": {"output_file": str(directory / "result.npz"), "auto_visualize": False},
    }
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return SimulationConfig.from_yaml(path)


SPHERE = {"type": "sphere", "center": [0.025, 0.025, 0.022], "radius": 0.008}


class ImageGroupTests(unittest.TestCase):
    def test_perpendicular_planes_give_four_images(self):
        if not GPU:
            self.skipTest("cupy not installed")
        from algorithm.bem.solver import image_group

        signs, offsets = image_group([(2, 0.0), (0, 0.16)])
        point = np.array([0.1, 0.05, 0.02])
        images = {tuple(np.round(point * s + o, 6)) for s, o in zip(signs, offsets)}
        self.assertEqual(images, {(0.1, 0.05, 0.02), (0.1, 0.05, -0.02),
                                  (0.22, 0.05, 0.02), (0.22, 0.05, -0.02)})
        with self.assertRaises(ValueError):
            image_group([(0, 0.0), (0, 0.16)])


class ReflectorMeshTests(unittest.TestCase):
    def test_thin_box_reflector_is_closed_and_outward(self):
        from algorithm.bem.reflectors import thin_box_reflector

        center = np.array([0.03, 0.02, 0.04])
        vertices, faces = thin_box_reflector(
            center=center,
            normal=[1.0, 1.0, 0.5],
            tangent=[1.0, -1.0, 0.0],
            size=[0.04, 0.02],
            thickness=0.003,
            max_edge=0.01,
        )
        self.assertEqual(vertices.shape[1], 3)
        self.assertEqual(faces.shape[1], 3)
        self.assertGreater(len(faces), 12)

        edges = {}
        for face in faces:
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                key = tuple(sorted((int(a), int(b))))
                edges[key] = edges.get(key, 0) + 1
        self.assertTrue(edges)
        self.assertTrue(all(count == 2 for count in edges.values()))

        tri = vertices[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        outward = ((tri.mean(axis=1) - center) * normals).sum(axis=1)
        self.assertGreater(outward.min(), 0.0)

    def test_reflector_obstacle_surface_config(self):
        from algorithm.bem.scene_solver import obstacle_surface

        vertices, faces = obstacle_surface(
            {
                "type": "reflector",
                "center_m": [0.025, 0.025, 0.04],
                "normal": [0.0, 1.0, 1.0],
                "size_m": [0.03, 0.02],
                "thickness_m": 0.002,
            },
            element_size=0.01,
        )
        self.assertEqual(vertices.shape[1], 3)
        self.assertEqual(faces.shape[1], 3)
        self.assertGreater(len(faces), 0)


@unittest.skipUnless(GPU, "cupy not installed")
class AccuracyTests(unittest.TestCase):
    def test_rigid_sphere_matches_series(self):
        import cupy as cp
        from algorithm.bem.solver import RigidBEM, icosphere, rigid_sphere_point_source

        source = np.array([0.0, 0.0, 0.06])
        bem = RigidBEM(*icosphere(0.02, 4), k=K, planes=())
        u, info = bem.solve(bem.incident_on_surface(lambda x: bem.point_source(x, source)), rtol=1e-6)
        self.assertTrue(info.converged)
        probe = np.array([[0.03, 0.0, 0.0], [0.0, -0.025, 0.01], [0.0, 0.0, -0.03]])
        incident, _ = bem.point_source(cp.asarray(probe), source)
        total = cp.asnumpy(incident + bem.scattered(cp.asarray(probe), u))
        exact = rigid_sphere_point_source(probe, source, (0, 0, 0), 0.02, K)
        self.assertLess(np.linalg.norm(total - exact) / np.linalg.norm(exact), 0.02)

    def test_source_is_upstream_sinc_aperture(self):
        import cupy as cp
        from algorithm.bem.solver import RigidBEM, aperture_sources
        from algorithm.physics.sinc_aperture import aperture_field

        center = np.array([[0.02, 0.03, 0.0]])
        points = np.array([[0.02, 0.03, 0.01], [0.05, 0.01, 0.004], [0.0, 0.0, 0.09]])
        bem = RigidBEM(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), k=K)
        quad, weights, _ = aperture_sources(center, 0.009, 32, 128)
        value, _ = bem.sources(cp.asarray(points), quad, weights)
        reference = aperture_field(points, center, np.zeros(1), K, 0.009, 32, 128)
        self.assertLess(np.abs(cp.asnumpy(value) - reference).max() / np.abs(reference).max(), 1e-10)


@unittest.skipUnless(GPU, "cupy not installed")
class SceneSolverTests(unittest.TestCase):
    def test_finite_reflector_changes_target_response(self):
        from algorithm.bem.scene_solver import BemSceneSolver

        target = np.array([[0.025, 0.025, 0.035]])
        empty = BemSceneSolver(small_config(grid=12))
        reflector = BemSceneSolver(small_config(
            [
                {
                    "type": "reflector",
                    "center_m": [0.025, 0.037, 0.026],
                    "normal": [0.0, -1.0, 0.2],
                    "size_m": [0.032, 0.026],
                    "thickness_m": 0.003,
                    "element_size_m": 0.012,
                }
            ],
            grid=12,
        ))
        try:
            self.assertEqual(empty.bem.n, 0)
            self.assertGreater(reflector.bem.n, 0)
            direct = empty.target_response(target)[0]
            reflected = reflector.target_response(target)[0]
            change = np.linalg.norm(reflected - direct) / np.linalg.norm(direct)
            self.assertGreater(change, 1e-3)
            self.assertTrue(np.isfinite(reflected).all())
        finally:
            empty.close()
            reflector.close()

    def test_basis_direct_target_response_and_realtime_agree(self):
        from algorithm.bem.realtime import FocusSession
        from algorithm.bem.scene_solver import BemSceneSolver

        cfg = small_config([SPHERE])
        solver = BemSceneSolver(cfg)
        basis = solver.build_phase_response_basis()
        self.assertEqual(basis.basis.shape, (26**3, 4))
        phases = np.array([0.3, 1.2, -0.7, 2.0])
        solver.set_phases(phases)
        direct = solver.solve()
        combined = basis.field(phases, return_numpy=True)
        self.assertLess(np.linalg.norm(combined - direct) / np.linalg.norm(direct), 1e-6)
        inside = solver.obstacle_sdf < 0
        self.assertTrue(inside.any() and np.all(direct[inside] == 0))

        # Exact target response (reciprocity) agrees with the forward field at a node up
        # to the BEM discretisation error (the collocation operator is not symmetric).
        index = (13, 13, 20)
        point = np.array(index) * cfg.domain.dx
        row = basis.target_response(point[None])[0]
        reference = basis.basis[np.ravel_multi_index(index, (26, 26, 26), order="F")]
        self.assertLess(np.abs(row - reference).max() / np.abs(reference).max(), 5e-3)

        surface = (solver.bem.geo["triangles"].get().reshape(-1, 3), np.arange(3 * solver.bem.n).reshape(-1, 3))
        exact = FocusSession(solver.transducers.centers, cfg.specs.diameter, k=cfg.k0, planes=solver.planes,
                             rtol=1e-6, scattered_orders=(8, 32), block_size=None, half_precision=False)
        exact.set_surface(*surface)
        np.testing.assert_allclose(exact.response_row(point), row, rtol=0, atol=1e-5 * np.abs(row).max())

        # Real-time defaults (rtol 1e-2, coarse quadrature, block-Jacobi, float16 matrix).
        fast = FocusSession(solver.transducers.centers, cfg.specs.diameter, k=cfg.k0, planes=solver.planes)
        fast.set_surface(*surface)
        quick = fast.response_row(point)
        self.assertGreater(abs(np.sum(row * np.exp(-1j * np.angle(quick)))) / np.abs(row).sum(), 0.9999)
        basis.close()

    def test_unsupported_scenes_raise(self):
        from algorithm.bem.scene_solver import BemSceneSolver

        soft = {"-x": "soft", "+x": "open", "-y": "open", "+y": "open", "-z": "reflecting", "+z": "open"}
        with self.assertRaises(NotImplementedError):
            BemSceneSolver(small_config(boundary=soft))
        walls = {"-x": "reflecting", "+x": "reflecting", "-y": "open", "+y": "open",
                 "-z": "reflecting", "+z": "open"}
        with self.assertRaises(NotImplementedError):
            BemSceneSolver(small_config(boundary=walls))


@unittest.skipUnless(GPU, "cupy not installed")
class DeformingFrameTests(unittest.TestCase):
    """FocusSession with deformed=True: warm starts and a stale (still exact) preconditioner."""

    CENTERS = np.array([[x, y, 0.0] for x in (-0.00525, 0.00525) for y in (-0.00525, 0.00525)])
    TARGET = np.array([0.0, 0.001, 0.014])

    def counting(self):
        """Count block-Jacobi builds (patched where RigidBEM.assemble looks the class up)."""
        from algorithm.bem import solver as module

        builds = {"n": 0}
        original = module.BlockJacobi

        class Counted(original):
            def __init__(self, *args, **kwargs):
                builds["n"] += 1
                super().__init__(*args, **kwargs)

        module.BlockJacobi = Counted
        self.addCleanup(setattr, module, "BlockJacobi", original)
        return builds

    def sphere(self):
        from algorithm.bem.solver import icosphere

        return icosphere(0.008, 3, center=(0.0, 0.0, 0.03))

    @staticmethod
    def bent(vertices, frame):
        out = vertices.copy()
        out[:, 2] += 2e-4 * frame * np.sin(vertices[:, 0] / 0.004)
        return out

    def test_deformed_frames_reuse_the_preconditioner_and_stay_accurate(self):
        from algorithm.bem.realtime import FocusSession

        vertices, faces = self.sphere()
        cold = FocusSession(self.CENTERS, 0.009, K, block_size=128)  # frame 1 solved from zero
        cold.set_surface(self.bent(vertices, 1), faces)
        cold.response_row(self.TARGET)
        builds = self.counting()
        session = FocusSession(self.CENTERS, 0.009, K, block_size=128, preconditioner_refresh=3)
        exact = FocusSession(self.CENTERS, 0.009, K, rtol=1e-6, scattered_orders=(8, 32),
                             block_size=None, half_precision=False)
        counts = []
        for frame in range(6):
            surface = self.bent(vertices, frame)
            session.set_surface(surface, faces, deformed=frame > 0)
            counts.append(builds["n"])
            phases = session.phases(self.TARGET[None])
            self.assertEqual(session.timings["warm"], frame > 0)  # the warm start reached GMRES
            if frame == 1:  # and saved iterations against a cold solve of the same surface
                self.assertLess(session.timings["iterations"], cold.timings["iterations"])
            exact.set_surface(surface, faces)
            h = exact.response_row(self.TARGET)
            eta = abs(np.sum(h * np.exp(1j * phases))) ** 2 / np.abs(h).sum() ** 2
            self.assertGreater(eta, 0.9999)
        # frames 1-3 reuse frame 0's preconditioner, frame 4 rebuilds (refresh = 3), frame 5 reuses
        self.assertEqual(counts, [1, 1, 1, 1, 2, 2])
        session.set_surface(vertices, faces)  # not declared as a deformation: start afresh
        self.assertEqual(builds["n"], 3)
        self.assertEqual(session._previous, {})

    def test_a_stale_preconditioner_is_refreshed_in_rigid_frames(self):
        from algorithm.bem.realtime import FocusSession

        builds = self.counting()
        vertices, faces = self.sphere()
        session = FocusSession(self.CENTERS, 0.009, K, block_size=128, preconditioner_refresh=3)
        counts = []
        for frame in range(7):  # two deformations, then rigid motion of the last shape
            surface = self.bent(vertices, min(frame, 2)) + [0.0, 0.0, 0.0003 * max(frame - 2, 0)]
            session.set_surface(surface, faces, rigid_motion=frame > 2, deformed=0 < frame <= 2)
            counts.append(builds["n"])
            session.phases(self.TARGET[None])
        # stale after frames 1-2 and still counted in rigid frame 3; rebuilt in frame 4 for the
        # current shape, which later rigid frames keep
        self.assertEqual(counts, [1, 1, 1, 1, 2, 2, 2])

    def test_clearly_more_warm_iterations_trigger_a_rebuild(self):
        from algorithm.bem.realtime import FocusSession

        builds = self.counting()
        vertices, faces = self.sphere()
        session = FocusSession(self.CENTERS, 0.009, K, block_size=128)
        session.set_surface(vertices, faces)
        session.phases(self.TARGET[None])  # cold: not a reference
        session.set_surface(self.bent(vertices, 1), faces, deformed=True)
        self.assertIsNone(session._fresh_iterations)
        session.phases(self.TARGET[None])  # first warm frame: the reference
        reference = session.timings["iterations"]
        session.set_surface(self.bent(vertices, 2), faces, deformed=True)
        self.assertEqual(session._fresh_iterations, reference)
        self.assertEqual(builds["n"], 1)
        # a cold frame (e.g. a new focus) with many iterations does not count ...
        session.timings.update(iterations=10 * reference + 10, warm=False)
        session.set_surface(self.bent(vertices, 3), faces, deformed=True)
        self.assertEqual(builds["n"], 1)
        # ... a warm one does
        session.timings.update(iterations=int(1.5 * reference) + 2, warm=True)
        session.set_surface(self.bent(vertices, 4), faces, deformed=True)
        self.assertEqual(builds["n"], 2)
        self.assertIsNone(session._fresh_iterations)


if __name__ == "__main__":
    unittest.main()
