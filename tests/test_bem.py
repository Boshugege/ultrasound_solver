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


class GmresTests(unittest.TestCase):
    """The NumPy path of the same GMRES the GPU uses."""

    @staticmethod
    def system(n=40, seed=3):
        rng = np.random.default_rng(seed)
        A = np.eye(n) * 4 + rng.standard_normal((n, n)) / np.sqrt(n) \
            + 1j * rng.standard_normal((n, n)) / np.sqrt(n)
        b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        return A, b

    def test_nan_from_the_operator_is_detected_on_the_host(self):
        from algorithm.bem.krylov import gmres

        A, b = self.system()
        calls = {"n": 0}

        def broken(v):
            calls["n"] += 1
            out = A @ v
            if calls["n"] == 3:
                out[5] = np.nan
            return out

        with self.assertRaises(FloatingPointError):
            gmres(broken, b, rtol=1e-12)
        with self.assertRaises(FloatingPointError):  # NaN in the warm start
            gmres(lambda v: A @ v, b, x0=np.full_like(b, np.nan))

    def test_zero_start_needs_no_product_for_the_first_residual(self):
        from algorithm.bem.krylov import gmres

        A, b = self.system()
        calls = {"n": 0}

        def counted(v):
            calls["n"] += 1
            return A @ v

        result = gmres(counted, b, rtol=1e-8)
        self.assertTrue(result.converged)
        self.assertLess(np.linalg.norm(A @ result.solution - b) / np.linalg.norm(b), 1e-8)
        # Arnoldi products plus the one true-residual check after convergence
        self.assertEqual(calls["n"], result.iterations + 1)

    def test_no_finite_checks_on_the_device_arrays(self):
        """Each isfinite on a device array is a synchronisation; GMRES must not make any
        (NaN/Inf reach the host copies of the residual norm and H instead)."""
        from algorithm.bem.krylov import gmres

        class CountingXp:
            def __init__(self):
                self.isfinite_calls = 0

            def isfinite(self, value):
                self.isfinite_calls += 1
                return np.isfinite(value)

            def __getattr__(self, name):
                return getattr(np, name)

        A, b = self.system()
        xp = CountingXp()
        for x0 in (None, np.zeros_like(b)):
            result = gmres(lambda v: A @ v, b, x0=x0, rtol=1e-8, restart=7, xp=xp)
            self.assertTrue(result.converged)
        self.assertEqual(xp.isfinite_calls, 0)


@unittest.skipUnless(GPU, "cupy not installed")
class HalfPrecisionTests(unittest.TestCase):
    """float16 storage: scale chosen once per shape, overflow handled on the error path."""

    def bem(self):
        from algorithm.bem.solver import RigidBEM, icosphere

        vertices, faces = icosphere(0.008, 3, center=(0.0, 0.0, 0.03))
        return RigidBEM(vertices, faces, k=K, block_size=128, half_precision=True), vertices, faces

    def rhs(self, bem):
        return bem.incident_on_surface(lambda x: bem.point_source(x, np.array([0.004, -0.003, 0.012])))

    def reference(self, vertices, faces):
        from algorithm.bem.solver import RigidBEM

        bem = RigidBEM(vertices, faces, k=K, half_precision=False)
        u, info = bem.solve(self.rhs(bem), rtol=1e-6)
        self.assertTrue(info.converged)
        return u

    def test_scale_is_chosen_once_under_rigid_motion(self):
        import cupy as cp
        from algorithm.bem import solver as module

        calls = {"scale": 0, "isfinite": 0}
        original, isfinite = module.half_scale_for, cp.isfinite

        def counted(block):
            calls["scale"] += 1
            return original(block)

        def counted_isfinite(*args, **kwargs):
            calls["isfinite"] += 1
            return isfinite(*args, **kwargs)

        module.half_scale_for = counted
        try:
            bem, vertices, faces = self.bem()
            bem.assemble()
            peak = float(cp.abs(bem.A_obstacle).max())
            scale = module.HALF_SCALE
            while scale > 1 and peak * scale > module.HALF_MAX_ABS:
                scale /= 4
            self.assertEqual(bem._half_scale, scale)
            cp.isfinite = counted_isfinite
            # rigid motion with a z component, so the image block changes: no scan of the matrix
            # (no half_scale_for, no isfinite) in the frames or the solve
            shift = np.array([0.001, 0.0, 0.0015])
            for step in range(1, 4):
                bem.update_geometry(vertices + step * shift, faces, reuse_shape=True)
                bem.assemble()
            u, info = bem.solve(self.rhs(bem), rtol=1e-3)
            cp.isfinite = isfinite
            self.assertEqual(calls, {"scale": 1, "isfinite": 0})
            self.assertTrue(info.converged)
            exact = self.reference(vertices + 3 * shift, faces)
            self.assertLess(float(cp.linalg.norm(u - exact) / cp.linalg.norm(exact)), 1e-2)
            self.assertEqual(bem.half_rescales, 0)
        finally:
            module.half_scale_for, cp.isfinite = original, isfinite

    def test_overflowing_product_is_rescaled_and_solved_again(self):
        import cupy as cp

        bem, vertices, faces = self.bem()
        bem.assemble()
        scale = bem._half_scale
        product, calls = bem.apply, {"n": 0}

        def overflow_once(v):
            calls["n"] += 1
            out = product(v)
            return out * cp.inf if calls["n"] == 1 else out

        bem.apply = overflow_once
        u, info = bem.solve(self.rhs(bem), rtol=1e-3)
        self.assertTrue(info.converged)
        self.assertEqual(bem.half_rescales, 1)
        self.assertEqual(bem._half_scale, scale / 16)
        exact = self.reference(vertices, faces)
        self.assertLess(float(cp.linalg.norm(u - exact) / cp.linalg.norm(exact)), 1e-2)

    def test_large_right_hand_side_does_not_overflow(self):
        """A right-hand side far beyond float16 range: the products are normalised, so the
        solve needs no rescale and matches the reference."""
        import cupy as cp

        bem, vertices, faces = self.bem()
        u, info = bem.solve(1e6 * self.rhs(bem), rtol=1e-3)
        self.assertTrue(info.converged)
        self.assertEqual(bem.half_rescales, 0)
        exact = 1e6 * self.reference(vertices, faces)
        self.assertLess(float(cp.linalg.norm(u - exact) / cp.linalg.norm(exact)), 1e-2)
        x0 = 1.01 * exact.astype(cp.complex64)  # a warm start of the same size
        u, info = bem.solve(1e6 * self.rhs(bem), x0=x0, rtol=1e-3)
        self.assertTrue(info.converged)
        self.assertEqual(bem.half_rescales, 0)

    def test_non_finite_inputs_never_rescale_the_matrix(self):
        import cupy as cp

        bem, _, _ = self.bem()
        bem.assemble()
        scale, b = bem._half_scale, self.rhs(bem)
        bad = b.copy()
        bad[3] = cp.nan
        for args in ((bad, None), (b, cp.full_like(b, cp.nan))):
            with self.assertRaises(FloatingPointError):
                bem.solve(*args, rtol=1e-3)
            self.assertEqual((bem.half_rescales, bem._half_scale), (0, scale))

    def test_failed_retries_restore_the_original_scale(self):
        import cupy as cp

        bem, vertices, faces = self.bem()
        bem.assemble()
        scale, product = bem._half_scale, bem.apply
        bem.apply = lambda v: product(v) * cp.inf  # every product overflows
        with self.assertRaises(FloatingPointError):
            bem.solve(self.rhs(bem), rtol=1e-3)
        self.assertEqual(bem.half_rescales, 2)
        self.assertEqual(bem._half_scale, scale)  # restored; the matrix is re-assembled at it
        del bem.apply
        u, info = bem.solve(self.rhs(bem), rtol=1e-3)
        self.assertTrue(info.converged)
        exact = self.reference(vertices, faces)
        self.assertLess(float(cp.linalg.norm(u - exact) / cp.linalg.norm(exact)), 1e-2)

    def test_non_finite_matrix_raises_a_clear_error(self):
        bem, _, _ = self.bem()
        bem.assemble()
        bem._half[0][0, 0] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "float16 matrix"):
            bem.solve(self.rhs(bem), rtol=1e-3)
        self.assertEqual(bem.half_rescales, 0)


class BatchedGmresTests(unittest.TestCase):
    """Lockstep GMRES over the columns of B matches column-by-column GMRES."""

    def test_columns_match_single_runs(self):
        from algorithm.bem.krylov import gmres, gmres_batched

        A, _ = GmresTests.system(n=60)
        rng = np.random.default_rng(5)
        B = rng.standard_normal((60, 4)) + 1j * rng.standard_normal((60, 4))
        B[:, 2] = 0  # a zero column converges at once with x = 0
        B[:, 3] = np.linalg.eig(A)[1][:, 0]  # an eigenvector: done after one step
        for X0 in (None, 0.1 * (rng.standard_normal((60, 4)) + 1j * rng.standard_normal((60, 4)))):
            batched = gmres_batched(lambda V: A @ V, B, X0, rtol=1e-9, restart=15)
            self.assertTrue(batched.converged.all())
            for c in range(4):
                single = gmres(lambda v: A @ v, B[:, c], None if X0 is None else X0[:, c], rtol=1e-9,
                               restart=15)
                np.testing.assert_allclose(batched.solution[:, c], single.solution, rtol=0,
                                           atol=1e-10 * max(np.linalg.norm(B[:, c]), 1))
                self.assertEqual(batched.iterations[c], single.iterations)
            self.assertEqual(batched.iterations[2], 0)
            np.testing.assert_array_equal(batched.solution[:, 2], 0)
        # the columns stopped at different steps (the per-column bookkeeping was exercised)
        self.assertGreater(len(set(batched.iterations[[0, 1, 3]].tolist())), 1)

    def test_check_every_breakdown_and_maxiter(self):
        """check_every > 1 with exact breakdowns (singular R: the per-matrix fallback) and a
        maxiter budget that stops the columns unconverged: still identical to gmres."""
        from algorithm.bem.krylov import gmres, gmres_batched

        A = np.diag(np.arange(1, 13)).astype(complex)
        rng = np.random.default_rng(2)
        B = np.zeros((12, 3), dtype=complex)
        B[2, 0] = 1  # invariant line: breakdown after one step
        B[[1, 5], 1] = 1  # invariant plane: breakdown after two steps
        B[:, 2] = rng.standard_normal(12) + 1j * rng.standard_normal(12)
        for rtol, maxiter, restart in ((1e-10, 500, 100), (1e-14, 8, 5)):
            batched = gmres_batched(lambda V: A @ V, B, rtol=rtol, restart=restart, maxiter=maxiter,
                                    check_every=4)
            for c in range(3):
                single = gmres(lambda v: A @ v, B[:, c], rtol=rtol, restart=restart, maxiter=maxiter,
                               check_every=4)
                np.testing.assert_allclose(batched.solution[:, c], single.solution, rtol=0, atol=1e-9)
                self.assertEqual(batched.iterations[c], single.iterations)
                self.assertEqual(batched.converged[c], single.converged)
        self.assertEqual(batched.iterations[2], 8)  # the budget, not convergence, stopped it
        self.assertFalse(batched.converged[2])

    def test_nan_only_matters_in_running_columns(self):
        from algorithm.bem.krylov import gmres, gmres_batched

        A, _ = GmresTests.system(n=40)
        rng = np.random.default_rng(9)
        B = rng.standard_normal((40, 3)) + 1j * rng.standard_normal((40, 3))
        B[:, 2] = np.linalg.eig(A)[1][:, 0]  # stops after the first step

        def poisoned(column, after):
            calls = {"n": 0}

            def apply(V):
                calls["n"] += 1
                out = A @ V
                if V.shape[1] == 3 and after < calls["n"] <= after + 4:  # inside the first cycle
                    out[0, column] = np.nan
                return out
            return apply

        with self.assertRaises(FloatingPointError):  # a running column
            gmres_batched(poisoned(0, 2), B, rtol=1e-9)
        result = gmres_batched(poisoned(2, 2), B, rtol=1e-9)  # a column that has already stopped
        self.assertTrue(result.converged.all())
        single = gmres(lambda v: A @ v, B[:, 2], rtol=1e-9)
        np.testing.assert_allclose(result.solution[:, 2], single.solution, rtol=0, atol=1e-10)


@unittest.skipUnless(GPU, "cupy not installed")
class BatchedSolveTests(unittest.TestCase):
    def test_solve_many_matches_solve(self):
        import cupy as cp
        from algorithm.bem.solver import RigidBEM, icosphere

        vertices, faces = icosphere(0.008, 3, center=(0.0, 0.0, 0.03))
        sources = np.array([[0.004, -0.003, 0.012], [-0.002, 0.001, 0.008], [0.0, 0.006, 0.05]])
        for kwargs, rtol in (({"block_size": 128, "half_precision": True}, 1e-3), ({}, 1e-6)):
            bem = RigidBEM(vertices, faces, k=K, **kwargs)
            B = cp.stack([bem.incident_on_surface(lambda x, s=s: bem.point_source(x, s)) for s in sources], axis=1)
            U, info = bem.solve_many(B, rtol=rtol)
            self.assertTrue(info.converged.all())
            for c in range(len(sources)):
                u, single = bem.solve(B[:, c], rtol=rtol)
                self.assertTrue(single.converged)
                self.assertLess(float(cp.linalg.norm(U[:, c] - u) / cp.linalg.norm(u)), 10 * rtol)
                self.assertLessEqual(abs(int(info.iterations[c]) - single.iterations), 1)

    def test_solve_many_shares_the_float16_fallback(self):
        import cupy as cp
        from algorithm.bem.solver import RigidBEM, icosphere

        bem = RigidBEM(*icosphere(0.008, 3, center=(0.0, 0.0, 0.03)), k=K, block_size=128, half_precision=True)
        sources = np.array([[0.004, -0.003, 0.012], [-0.002, 0.001, 0.008]])
        B = cp.stack([bem.incident_on_surface(lambda x, s=s: bem.point_source(x, s)) for s in sources], axis=1)
        reference, _ = bem.solve_many(B, rtol=1e-3)
        product, calls = bem.apply, {"n": 0}

        def overflow_once(V):
            calls["n"] += 1
            return product(V) * cp.inf if calls["n"] == 1 else product(V)

        bem.apply = overflow_once
        U, info = bem.solve_many(B, rtol=1e-3)
        self.assertTrue(info.converged.all())
        self.assertEqual(bem.half_rescales, 1)
        self.assertLess(float(cp.linalg.norm(U - reference) / cp.linalg.norm(reference)), 1e-2)

    def test_several_foci_in_one_batched_solve(self):
        from algorithm.bem.realtime import FocusSession
        from algorithm.bem.solver import icosphere

        centers = np.array([[x, y, 0.0] for x in (-0.00525, 0.00525) for y in (-0.00525, 0.00525)])
        targets = np.array([[0.0, 0.001, 0.014], [0.003, -0.002, 0.011]])
        surface = icosphere(0.008, 3, center=(0.0, 0.0, 0.03))
        batched = FocusSession(centers, 0.009, K, block_size=128)
        batched.set_surface(*surface)
        rows = batched.response_rows(targets)
        self.assertEqual(sorted(batched._previous), [0, 1])  # one warm start per slot
        for slot, target in enumerate(targets):
            single = FocusSession(centers, 0.009, K, block_size=128)
            single.set_surface(*surface)
            row = single.response_row(target)
            self.assertLess(np.abs(rows[slot] - row).max() / np.abs(row).max(), 1e-3)
        self.assertFalse(batched.timings["warm"])
        # next frame (moved with a z component, so the matrix changes) starts from the warm starts
        moved = (surface[0] + [0.0003, 0.0, 0.0004], surface[1])
        batched.set_surface(*moved, rigid_motion=True)
        warm = batched.response_rows(targets)
        self.assertTrue(batched.timings["warm"])
        cold = FocusSession(centers, 0.009, K, block_size=128)
        cold.set_surface(*moved)
        reference = cold.response_rows(targets)
        self.assertLess(batched.timings["iterations"], cold.timings["iterations"])
        self.assertLess(np.abs(warm - reference).max() / np.abs(reference).max(), 2e-2)
        self.assertEqual(batched.phases(targets).shape, (4,))

    def test_scene_solver_batches(self):
        """Several SOLVE_BATCH chunks (target responses and full fields) and a zero weight
        column agree with one-at-a-time results."""
        from algorithm.bem import scene_solver
        from algorithm.bem.realtime import aperture_response

        solver = scene_solver.BemSceneSolver(small_config([SPHERE], grid=10))
        batch = scene_solver.SOLVE_BATCH
        scene_solver.SOLVE_BATCH = 3
        try:
            rng = np.random.default_rng(4)
            points = np.c_[rng.uniform(0.015, 0.035, 7), rng.uniform(0.015, 0.035, 7), rng.uniform(0.04, 0.047, 7)]
            rows = solver.target_response(points)
            single = np.array([aperture_response(solver.bem, p, solver._direct, solver._scattered, solver.rtol)[0].get()
                               for p in points]) * solver.transducers.amplitudes[None, :]
            np.testing.assert_allclose(rows, single, rtol=0, atol=1e-5 * np.abs(single).max())
            weights = np.zeros((4, 5), dtype=complex)
            weights[:, [0, 2, 3, 4]] = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
            fields = solver._fields(weights, np.arange(4))
            self.assertTrue(np.isfinite(fields).all())
            np.testing.assert_array_equal(fields[:, 1], 0)
            alone = solver._fields(weights[:, [3]], np.arange(4))[:, 0]
            np.testing.assert_allclose(fields[:, 3], alone, rtol=0, atol=1e-5 * np.abs(alone).max())
        finally:
            scene_solver.SOLVE_BATCH = batch
            solver.close()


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


if __name__ == "__main__":
    unittest.main()
