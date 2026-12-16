"""
Multi-granular visual descriptors for PilotBind CDMA channels:
  - Channel 0: SSCD (512-d instance copy-detection fingerprint)
  - Channel 1: DINOv2 global CLS (zero-mean, orthogonal-reduced 256-d)
  - Channel 2: 4x4 Local Spatial Patch Grid (16 cells x 128-d DINOv2 patch tokens -> blind tamper heatmap)
  - Channel 3: Lipschitz-Certified 16x16 Physical Low-Frequency Luminance Layout (256-d)

Includes exact closed-form geometric sphere-projection certificate theorem for Channel 3
under arbitrary l_infinity-bounded white-box adaptive attacks.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, Tuple

import numpy as np


def unit_normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        out = np.zeros_like(arr)
        out[0] = 1.0
        return out
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n <= eps:
        out = np.zeros_like(arr)
        out[0] = 1.0
        return out
    return arr / n


def unit_center_normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Zero-mean along feature dimension then L2-normalize to unit sphere (image-local, zero dataset stats)."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        out = np.zeros_like(arr)
        out[0] = 1.0
        return out
    centered = arr - float(np.mean(arr))
    return unit_normalize(centered, eps=eps)


def make_ortho_reducer(dim_in: int, dim_out: int, tag: str) -> np.ndarray:
    """Deterministic reduced-QR orthonormal matrix Q in R^{dim_in x dim_out} with Q^T Q = I."""
    seed = int.from_bytes(hashlib.sha256(f"pilotbind|ortho_reducer|v1|{tag}|{dim_in}|{dim_out}".encode()).digest()[:16], "big")
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim_in, dim_out)), mode="reduced")
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return np.ascontiguousarray(q * signs, dtype=np.float64)


# ---------------------------------------------------------------------------
# Channel 3: Lipschitz-Certified 16x16 Physical Low-Frequency Luminance
# ---------------------------------------------------------------------------
def physical_lf_raw_and_descriptor(rgb_uint8_or_float: np.ndarray, grid: int = 16) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute exact 16x16 box-averaged grayscale luminance descriptor:
      Y = 0.299 R + 0.587 G + 0.114 B  in [0, 1]
      L = grid x grid block average of Y  in R^{grid^2}
      L_tilde = L - mean(L)
      v_phys = L_tilde / ||L_tilde||_2  in S^{grid^2 - 1}

    Returns:
      v_phys : unit vector in R^{grid^2}
      L_tilde: centered raw luminance vector in R^{grid^2}
      radius : ||L_tilde||_2 (used in exact Lipschitz certified bound)
    """
    arr = np.asarray(rgb_uint8_or_float, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if arr.max() > 1.5:
            arr = arr / 255.0
        y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    elif arr.ndim == 3 and arr.shape[0] == 3:
        if arr.max() > 1.5:
            arr = arr / 255.0
        y = 0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2]
    else:
        raise ValueError(f"Expected HxWx3 or 3xHxW RGB image, got {arr.shape}")

    H, W = y.shape
    if H % grid == 0 and W % grid == 0:
        bh, bw = H // grid, W // grid
        pooled = y.reshape(grid, bh, grid, bw).mean(axis=(1, 3)).reshape(-1)
    else:
        # Exact area-equivalent bin averaging if H or W is not divisible by grid
        rows = np.array_split(y, grid, axis=0)
        pooled = np.array([c.mean() for r in rows for c in np.array_split(r, grid, axis=1)], dtype=np.float64)

    centered = pooled - float(np.mean(pooled))
    radius = float(np.linalg.norm(centered))
    if not math.isfinite(radius) or radius <= 1e-12:
        v = np.zeros(grid * grid, dtype=np.float64)
        v[0] = 1.0
        return v, centered, 0.0
    return centered / radius, centered, radius


def physical_lf_descriptor(rgb_uint8_or_float: np.ndarray, grid: int = 16) -> np.ndarray:
    v, _, _ = physical_lf_raw_and_descriptor(rgb_uint8_or_float, grid=grid)
    return v


def physical_lf_descriptor_torch(x_bchw, grid: int = 16):
    """Differentiable PyTorch version for white-box adaptive PGD evaluation. Expects x in [0, 1], shape (B, 3, H, W)."""
    import torch
    import torch.nn.functional as F

    y = 0.299 * x_bchw[:, 0:1] + 0.587 * x_bchw[:, 1:2] + 0.114 * x_bchw[:, 2:3]
    pooled = F.adaptive_avg_pool2d(y, (grid, grid)).flatten(1)
    centered = pooled - pooled.mean(dim=1, keepdim=True)
    return F.normalize(centered, dim=1, eps=1e-12)


def lipschitz_certified_upper_bound(
    rho_initial: float,
    centered_radius: float,
    eps_linf: float,
    grid: int = 16,
) -> float:
    """
    Exact closed-form geometric upper bound on <v_phys(x + delta), v_target> over ALL ||delta||_inf <= eps_linf:
      Since Y(x + delta) - Y(x) in [-eps, eps] and box-averaging is non-expansive,
      ||L(x + delta) - L(x)||_inf <= eps, and centering is an orthogonal projection (non-expansive in l2):
        ||L_tilde(x + delta) - L_tilde(x)||_2 <= grid * eps.
      Therefore, if R = ||L_tilde(x)||_2 > grid * eps, the maximum angular rotation on S^{grid^2 - 1}
      is strictly arcsin(grid * eps / R), yielding:
        sup_{||delta||_inf <= eps} <v_phys(x + delta), v_target> <= cos(max(0, arccos(rho_0) - arcsin(grid * eps / R))).
    """
    rho0 = float(np.clip(rho_initial, -1.0, 1.0))
    if eps_linf <= 0.0:
        return rho0
    delta_l2 = float(grid) * float(eps_linf)
    if centered_radius <= delta_l2:
        return 1.0
    theta0 = math.acos(rho0)
    dtheta = math.asin(min(1.0, delta_l2 / float(centered_radius)))
    return float(math.cos(max(0.0, theta0 - dtheta)))


# ---------------------------------------------------------------------------
# Channel 2: 4x4 Local Spatial Grid Reducer (from DINOv2 patch tokens)
# ---------------------------------------------------------------------------
def pool_dinov2_patches_to_grid(
    patch_tokens_np: np.ndarray,
    grid: int = 4,
    reducer: np.ndarray | None = None,
) -> np.ndarray:
    """
    Convert DINOv2 patch tokens of shape (N_patches, D) (e.g. 256 x 1536 -> 16x16 grid)
    into a (grid * grid, D_out) array of zero-mean L2-normalized cell vectors.
    """
    toks = np.asarray(patch_tokens_np, dtype=np.float64)
    n_tok, dim = toks.shape
    side = int(round(math.sqrt(n_tok)))
    assert side * side == n_tok and side % grid == 0, f"Expected square patch grid divisible by {grid}, got {n_tok}"
    step = side // grid
    pooled = toks.reshape(side, side, dim).reshape(grid, step, grid, step, dim).mean(axis=(1, 3))
    cells = pooled.reshape(grid * grid, dim)
    if reducer is not None:
        cells = cells @ reducer
    out = np.empty_like(cells, dtype=np.float64)
    for idx in range(cells.shape[0]):
        out[idx] = unit_center_normalize(cells[idx])
    return out


def build_descriptor_bundle(
    sscd_512: np.ndarray,
    dino_cls: np.ndarray | None = None,
    dino_grid_cells: np.ndarray | None = None,
    phys_rgb: np.ndarray | None = None,
    dino_reducer: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Assemble standardized unit-norm channel descriptors for PilotBindChannel."""
    bundle: Dict[str, np.ndarray] = {"sscd": unit_normalize(sscd_512)}
    if dino_cls is not None:
        v_dino = dino_cls @ dino_reducer if dino_reducer is not None else dino_cls
        bundle["dinov2"] = unit_center_normalize(v_dino)
    if dino_grid_cells is not None:
        # Shape (16, D_cell), each row unit-normalized
        bundle["local_grid"] = np.asarray(dino_grid_cells, dtype=np.float64)
    if phys_rgb is not None:
        bundle["phys_lf"] = physical_lf_descriptor(phys_rgb, grid=16)
    return bundle
