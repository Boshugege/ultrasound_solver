"""Restarted GMRES for dense GPU (CuPy) or NumPy operators.

The Arnoldi process stays on the device: the Hessenberg matrix is copied to the
host (one synchronisation) only every ``check_every`` steps to estimate the
residual. Launch and synchronisation latency, not the matrix-vector product,
otherwise dominates an iteration for matrices of ~10^4 unknowns.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class KrylovResult:
    solution: object
    converged: bool
    iterations: int


def _least_squares(H, beta):
    """min ||beta e1 - H y|| for a small (k + 1) x k Hessenberg matrix; returns y, residual."""
    if not np.isfinite(H).all() or not np.isfinite(beta):
        raise FloatingPointError("GMRES least-squares system contains NaN or Inf")
    rhs = np.zeros(H.shape[0], dtype=complex)
    rhs[0] = beta
    try:
        y = np.linalg.lstsq(H, rhs, rcond=None)[0]
    except np.linalg.LinAlgError:
        gram = H.conj().T @ H
        scale = float(np.linalg.norm(gram, ord=np.inf))
        regularization = max(scale, 1.0) * 1.0e-12
        y = np.linalg.solve(gram + regularization * np.eye(gram.shape[0], dtype=gram.dtype), H.conj().T @ rhs)
    return y, float(np.linalg.norm(rhs - H @ y))


def gmres(apply_a, b, x0=None, rtol=1e-5, restart=100, maxiter=500, xp=np, check_every=1):
    """Solve ``A x = b`` to ``||b - A x|| <= rtol ||b||`` (true residual checked at
    every restart); ``iterations`` counts matrix-vector products in the Arnoldi loop.

    NaN or Inf anywhere in a product raises ``FloatingPointError`` without extra
    device synchronisations: such a value reaches the residual norm (read on the host
    at every restart) or the Hessenberg matrix (read on the host every
    ``check_every`` steps), whichever comes first."""
    b_norm = float(xp.linalg.norm(b))
    if not np.isfinite(b_norm):
        raise FloatingPointError("GMRES right-hand side contains NaN or Inf")
    if b_norm == 0.0:
        return KrylovResult(xp.zeros_like(b), True, 0)
    x = xp.zeros_like(b) if x0 is None else x0.copy()
    total = 0
    zero_start = x0 is None  # the first residual is b itself: no product with x = 0
    while True:
        r = b if zero_start else b - apply_a(x)
        zero_start = False
        beta = float(xp.linalg.norm(r))
        if not np.isfinite(beta):
            raise FloatingPointError("GMRES residual contains NaN or Inf "
                                     "(initial guess or operator product)")
        if beta <= rtol * b_norm or total >= maxiter:
            return KrylovResult(x, beta <= rtol * b_norm, total)
        m = min(restart, maxiter - total)
        V = xp.zeros((m + 1, b.size), dtype=b.dtype)
        H = xp.zeros((m + 1, m), dtype=complex)
        V[0] = r / beta
        steps, y = 0, None
        for j in range(m):
            w = apply_a(V[j])
            # Classical Gram-Schmidt applied twice: stable and GPU friendly.
            basis = V[: j + 1]
            h = (w.conj() @ basis.T).conj()  # V^H w without materialising conj(V)
            w = w - basis.T @ h
            correction = (w.conj() @ basis.T).conj()
            w = w - basis.T @ correction
            norm = xp.linalg.norm(w)  # NaN here is caught in the host copy of H
            H[: j + 1, j] = h + correction
            H[j + 1, j] = norm
            V[j + 1] = w / xp.where(norm > 0, norm, 1)
            steps, total = j + 1, total + 1
            if steps % check_every == 0 or steps == m or total >= maxiter:
                Hk = H[: steps + 1, :steps]
                Hk = Hk.get() if hasattr(Hk, "get") else np.asarray(Hk)
                y, estimate = _least_squares(Hk, beta)
                if estimate <= rtol * b_norm or total >= maxiter or Hk[steps, steps - 1] == 0:
                    break
        x = x + V[:steps].T @ xp.asarray(y, dtype=b.dtype)


@dataclass
class BatchResult:
    solution: object  # (n, K)
    converged: np.ndarray  # (K,) bool
    iterations: np.ndarray  # (K,) Arnoldi products of each column


def _host(value):
    return value.get() if hasattr(value, "get") else np.asarray(value)


def _least_squares_batched(H, beta):
    """``_least_squares`` for a stack of Hessenberg matrices H (K, k + 1, k) at once
    (QR of the stack); falls back to the per-matrix version if any is singular."""
    if not np.isfinite(H).all() or not np.isfinite(beta).all():
        raise FloatingPointError("GMRES least-squares system contains NaN or Inf")
    rhs = np.zeros(H.shape[:2], dtype=complex)
    rhs[:, 0] = beta
    try:
        Q, R = np.linalg.qr(H)
        Y = np.linalg.solve(R, np.einsum("kij,ki->kj", Q.conj(), rhs)[..., None])[..., 0]
    except np.linalg.LinAlgError:
        pairs = [_least_squares(h, b) for h, b in zip(H, beta)]
        return np.array([y for y, _ in pairs]), np.array([e for _, e in pairs])
    return Y, np.linalg.norm(rhs - np.einsum("kij,kj->ki", H, Y), axis=1)


def gmres_batched(apply_a, B, X0=None, rtol=1e-5, restart=100, maxiter=500, xp=np, check_every=1):
    """``gmres`` for every column of ``B`` (n, K) at once.

    The columns are independent GMRES runs with the same stopping rule, advanced in
    lockstep: each Arnoldi step is one product ``apply_a`` with the (n, K') block of
    the columns still running, so a memory-bound operator is read once per step for
    all of them, and one host copy of the K' Hessenberg matrices serves every column.
    A column that converges inside a restart cycle keeps its own step count and
    coefficients (its later steps are computed but not used); converged columns drop
    out at the next restart. ``iterations`` counts each column's own Arnoldi steps.
    NaN or Inf in a running column raises ``FloatingPointError`` as in ``gmres``."""
    n, K = B.shape
    b_norm = _host(xp.linalg.norm(B, axis=0)).astype(float)
    if not np.isfinite(b_norm).all():
        raise FloatingPointError("GMRES right-hand side contains NaN or Inf")
    X = xp.zeros_like(B) if X0 is None else X0.copy()
    iterations = np.zeros(K, dtype=np.int64)
    converged = b_norm == 0.0
    if converged.any():
        X[:, xp.asarray(np.flatnonzero(converged))] = 0
    active = np.flatnonzero(~converged)
    zero_start = X0 is None  # the first residuals are the columns of B
    while active.size:
        index = xp.asarray(active)
        R = B[:, index] if zero_start else B[:, index] - apply_a(X[:, index])
        zero_start = False
        beta = _host(xp.linalg.norm(R, axis=0)).astype(float)
        if not np.isfinite(beta).all():
            raise FloatingPointError("GMRES residual contains NaN or Inf "
                                     "(initial guess or operator product)")
        tol = rtol * b_norm[active]
        done = (beta <= tol) | (iterations[active] >= maxiter)
        converged[active[done]] = beta[done] <= tol[done]
        if done.all():
            break
        active, R, beta, tol = active[~done], R[:, xp.asarray(np.flatnonzero(~done))], beta[~done], tol[~done]
        count = active.size
        m = int(min(restart, maxiter - iterations[active].max()))
        V = xp.zeros((count, m + 1, n), dtype=B.dtype)
        # Batched matmul needs each operand contiguous, and the prefix V[:, :j + 1] is not
        # (batch stride (m + 1) n): copy it once per step into this workspace and use the
        # copy for all four Gram-Schmidt products (a single column needs no copy).
        work = xp.empty(count * (m + 1) * n, dtype=B.dtype) if count > 1 else None
        H = xp.zeros((count, m + 1, m), dtype=complex)
        V[:, 0] = (R / xp.asarray(beta, dtype=R.real.dtype)).T
        steps = np.zeros(count, dtype=np.int64)  # 0 = still running in this cycle
        Y = [None] * count
        for j in range(m):
            W = apply_a(V[:, j].T).T  # (count, n)
            # Classical Gram-Schmidt twice per column, as batched (1 x n) products;
            # V^H w = conj(V conj(w)) needs no transposed or conjugated copy of V.
            if work is None:
                basis = V[:, : j + 1]
            else:
                basis = work[: count * (j + 1) * n].reshape(count, j + 1, n)
                basis[...] = V[:, : j + 1]
            h = xp.matmul(basis, W.conj()[:, :, None])[:, :, 0].conj()
            W = W - xp.matmul(h[:, None, :], basis)[:, 0, :]
            correction = xp.matmul(basis, W.conj()[:, :, None])[:, :, 0].conj()
            W = W - xp.matmul(correction[:, None, :], basis)[:, 0, :]
            norm = xp.linalg.norm(W, axis=1)  # NaN here is caught in the host copy of H
            H[:, : j + 1, j] = h + correction
            H[:, j + 1, j] = norm
            V[:, j + 1] = W / xp.where(norm > 0, norm, 1)[:, None]
            last = j + 1 == m
            if (j + 1) % check_every == 0 or last or (iterations[active] + j + 1 >= maxiter).any():
                running = np.flatnonzero(steps == 0)
                Hk = _host(H[xp.asarray(running), : j + 2, : j + 1])
                Yk, estimate = _least_squares_batched(Hk, beta[running])
                stop = (estimate <= tol[running]) | (iterations[active[running]] + j + 1 >= maxiter) \
                    | (Hk[:, j + 1, j] == 0) | last
                for c, y in zip(running[stop], Yk[stop]):
                    steps[c], Y[c] = j + 1, y
                if (steps > 0).all():
                    break
        for c in range(count):
            X[:, int(active[c])] += V[c, : steps[c]].T @ xp.asarray(Y[c], dtype=B.dtype)
        iterations[active] += steps
    return BatchResult(X, converged, iterations)
