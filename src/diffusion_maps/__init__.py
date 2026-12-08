"""Diffusion maps (Coifman & Lafon, 2006)."""

import logging

import numpy as np
from numpy.typing import ArrayLike, NDArray

type Array = NDArray[np.float64]

__all__ = ["diffusion_map"]

logger = logging.getLogger(__name__)

# Time [s] of each kernel matrix (Apple M4 Pro, NumPy 2.5.5 + Accelerate)
EXPLICIT_KERNEL_MATRIX_TIME = 5e-9  # * n^2
FACTORED_KERNEL_MATRIX_TIME = 25e-12  # * n r^2


def diffusion_map(X: ArrayLike, n_components: int, *, epsilon: float, alpha: float = 0.5) -> tuple[Array, Array]:
    """Leading eigenpairs of the diffusion operator P = D^{-1} K^(alpha).

    K_ij = exp(-||x_i - x_j||^2 / eps), K^(alpha)_ij = K_ij / (q_i^alpha q_j^alpha) with q = K 1,
    and d = K^(alpha) 1. The embedding at diffusion time t is ``psi * lam**t``.

    K is held either explicitly (n x n) or factored as K ~= F^T F (F: r x n, error < 1e-10), whichever is faster.
    The factored K has rank r, so if r <= k the trailing components are filled with lam = 0 and psi = NaN.

    Args:
        X: Points, shape (n, dim).
        n_components: Embedding dimension k, 1 <= k <= n - 1.
        epsilon: Kernel width eps > 0.
        alpha: 0 gives the graph Laplacian, 1/2 Fokker-Planck, 1 Laplace-Beltrami (density-independent).

    Returns:
        lam: Eigenvalues lambda_1 >= ... >= lambda_k, excluding the trivial lambda_0 = 1. Shape (k,).
        psi: Right eigenvectors, orthonormal w.r.t. pi = d / sum(d). Shape (n, k).

    Raises:
        ValueError: If eps is too small for the eigenvectors to be determined.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    n = len(X)
    if not 1 <= n_components <= n - 1:
        raise ValueError(f"n_components must be in [1, {n - 1}], got {n_components}")
    if not epsilon > 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")

    # K_ij = exp(-||z_i - z_j||^2)
    Z = X / np.sqrt(epsilon)

    # Try the factored K up to the rank where it costs as much as the explicit K.
    # Either way, eigendecompose the symmetric S = D^{-1/2} K^(alpha) D^{-1/2} = diag(w) K diag(w), similar to P.
    max_rank = min(n, int(np.sqrt(EXPLICIT_KERNEL_MATRIX_TIME / FACTORED_KERNEL_MATRIX_TIME * n)))
    if (F := factored_kernel_matrix(Z, max_rank=max_rank)) is not None:
        # S ~= G^T G with G = F diag(w); eigenpairs of G^T G come from the r x r G G^T
        q_pow = (F.T @ F.sum(axis=1)) ** -alpha
        d = q_pow * (F.T @ (F @ q_pow))
        w = q_pow / np.sqrt(d)
        G = F
        G *= w
        vals, U = top_k_eigenpairs(G @ G.T, min(n_components + 1, len(G)))
        vecs = (G.T @ U) / np.sqrt(vals)
    else:
        K = explicit_kernel_matrix(Z)
        q_pow = K.sum(axis=1) ** -alpha
        d = q_pow * (K @ q_pow)
        w = q_pow / np.sqrt(d)
        S = K
        S *= w[:, None]
        S *= w[None, :]
        vals, vecs = top_k_eigenpairs(S, n_components + 1)

    lam, vecs = vals[1:], vecs[:, 1:]  # drop the trivial (1, sqrt(pi))
    pi = d / d.sum()
    psi = vecs / np.sqrt(pi)[:, None]
    # fix sign: the largest-magnitude entry is positive
    psi *= np.sign(psi[np.argmax(np.abs(psi), axis=0), np.arange(len(lam))])

    if n_missing := n_components - len(lam):
        logger.warning(
            "Factored kernel matrix has rank %d at epsilon=%g. Filled the last %d of %d components with lam = 0 and psi = NaN",
            len(vals),
            epsilon,
            n_missing,
            n_components,
        )
        lam = np.pad(lam, (0, n_missing), constant_values=0.0)
        psi = np.pad(psi, ((0, 0), (0, n_missing)), constant_values=np.nan)

    return lam, psi


def explicit_kernel_matrix(Z: Array) -> Array:
    """K_ij = exp(-||z_i - z_j||^2), shape (n, n)."""
    sq = np.vecdot(Z, Z)
    K = (2.0 * Z) @ Z.T  # faster than Z @ Z.T, which takes NumPy's slow symmetric path
    K -= sq[:, None]
    K -= sq[None, :]
    np.exp(K, out=K)
    return K


def factored_kernel_matrix(Z: Array, *, max_rank: int, tol: float = 1e-10) -> Array | None:
    """F of shape (r, n) with K ~= F^T F up to ``tol``, or None if r would exceed ``max_rank``."""
    n = len(Z)
    sq = np.vecdot(Z, Z)
    F = np.empty((max_rank, n))
    residual_diag = np.ones(n)  # K_ii = 1
    residual_diag_max = np.empty(max_rank + 1)
    # pivoted Cholesky
    for r in range(max_rank + 1):
        p = int(np.argmax(residual_diag))
        residual_diag_max[r] = residual_diag[p]
        if residual_diag_max[r] < tol:
            return F[:r]
        if r == max_rank:
            return None
        if 0 < r == max_rank // 4:
            # give up early if the extrapolated rank exceeds max_rank
            slope = np.log(residual_diag_max[r // 2] / residual_diag_max[r]) / (r - r // 2)
            if slope <= 0 or r + np.log(residual_diag_max[r] / tol) / slope > max_rank:
                return None
        column = np.exp(2.0 * (Z @ Z[p]) - sq - sq[p])  # p-th column of K
        column -= F[:r, p] @ F[:r]
        F[r] = column / np.sqrt(residual_diag[p])
        residual_diag -= F[r] ** 2


def top_k_eigenpairs(S: Array, k: int, *, tol: float = 1e-10, maxiter: int = 300) -> tuple[Array, Array]:
    """Top-k eigenpairs of the symmetric S."""
    n = len(S)
    block_size = min(max(k, 16), n)
    max_basis_size = 6 * block_size
    restart_size = 4 * block_size

    V = np.linalg.qr(np.random.default_rng(0).standard_normal((n, block_size))).Q
    SV = S @ V
    # block Krylov with Rayleigh-Ritz and thick restart
    for _ in range(maxiter):
        theta, Y = np.linalg.eigh(V.T @ SV)
        theta, Y = theta[::-1], Y[:, ::-1]
        Y_top = Y[:, :block_size]
        U = V @ Y_top
        residuals = SV @ Y_top - U * theta[:block_size]
        residual_norms = np.linalg.norm(residuals, axis=0)
        if residual_norms[:k].max() < tol:
            return theta[:k], U[:, :k]

        if V.shape[1] + block_size > max_basis_size:
            V, SV = V @ Y[:, :restart_size], SV @ Y[:, :restart_size]

        # extend V with unconverged residuals; orthogonalize twice for numerical stability
        unconverged = residual_norms >= tol
        directions = residuals[:, unconverged] / residual_norms[unconverged]
        for _ in range(2):
            directions -= V @ (V.T @ directions)
            directions, triangular = np.linalg.qr(directions)
            directions = directions[:, np.abs(np.diag(triangular)) > 1e-8]
        V, SV = np.hstack([V, directions]), np.hstack([SV, S @ directions])

    raise ValueError("epsilon is too small: the points are nearly disconnected, so the leading eigenvalues cluster at 1 and the eigenvectors are undetermined")
