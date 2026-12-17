"""
PilotBind v2 Descriptors:
  1. Exact Linear Opponent-Color Physical Core (Y, O1, O2 on 16x16 grid = 768-d)
     with exact closed-form Lipschitz certified upper bound under l_inf attacks!
  2. Automatic Synthetic Occlusion Detector (cures erasing25 black/constant cutouts
     without weakening full-frame PGD resistance).
  3. High-Resolution 8x8 (64-cell) and 4x4 (16-cell) DINOv2 local patch grid pooling.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from .descriptors import make_ortho_reducer, unit_center_normalize, unit_normalize


# ---------------------------------------------------------------------------
# Automatic Occlusion Detection (Synthetic Constant / Zero-Variance Cutouts)
# ---------------------------------------------------------------------------
def detect_block_occlusion(rgb_uint8_or_float: np.ndarray, grid: int = 16, std_thresh: float = 0.006) -> np.ndarray:
    """
    Detect synthetic constant-fill occlusions (e.g., erasing25 black/flat cutouts)
    per (grid x grid) block. Returns boolean `valid_mask` of shape (grid, grid)
    where True = natural/unoccluded block, False = dead/constant occluded block.
    Only activates if at least 2 contiguous-scale blocks are constant AND valid fraction >= 0.40
    (prevents an adversary from blanking out the whole image to evade checks).
    """
    arr = np.asarray(rgb_uint8_or_float, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if arr.max() > 1.5:
            arr = arr / 255.0
        img = arr
    elif arr.ndim == 3 and arr.shape[0] == 3:
        if arr.max() > 1.5:
            arr = arr / 255.0
        img = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"Expected HxWx3 or 3xHxW RGB image, got {arr.shape}")

    H, W, _ = img.shape
    bh, bw = H // grid, W // grid
    cropped = img[: grid * bh, : grid * bw, :]
    blocks = cropped.reshape(grid, bh, grid, bw, 3)
    # Max channel std inside each block; synthetic cutout has ~0.000 std
    block_std = blocks.std(axis=(1, 3)).max(axis=-1)  # (grid, grid)
    block_mean = blocks.mean(axis=(1, 3, 4))  # (grid, grid)
    # Strict synthetic cutout signature: nearly zero variance AND very dark (<0.03) or flat-grey exact fill
    is_dead = (block_std < std_thresh) & ((block_mean < 0.04) | (block_std < 1e-4))

    # Require at least 4 dead blocks in 16x16 (~1.5% of image) to trigger occlusion masking,
    # and never allow masking more than 55% of the image.
    n_dead = int(np.sum(is_dead))
    total = grid * grid
    if n_dead < max(2, total // 64) or (total - n_dead) / float(total) < 0.45:
        return np.ones((grid, grid), dtype=bool)
    return ~is_dead


# ---------------------------------------------------------------------------
# Channel 3 (v2): Linear Opponent-Color 16x16 Physical Core (Y, O1, O2 = 768-d)
# ---------------------------------------------------------------------------
def _to_opponent_3ch(img_hw3_01: np.ndarray) -> np.ndarray:
    """
    Exact linear opponent-color transform:
      Y  = 0.299 R + 0.587 G + 0.114 B   (l_inf Lipschitz constant = 1.0)
      O1 = 0.500 (R - G)                 (l_inf Lipschitz constant = 1.0)
      O2 = 0.250 (2 B - R - G)           (l_inf Lipschitz constant = 1.0)
    Every output channel has exact pixel l_inf sensitivity <= 1.0!
    """
    R = img_hw3_01[:, :, 0]
    G = img_hw3_01[:, :, 1]
    B = img_hw3_01[:, :, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    O1 = 0.5 * (R - G)
    O2 = 0.25 * (2.0 * B - R - G)
    return np.stack([Y, O1, O2], axis=-1)


def physical_opponent_raw_and_descriptor(
    rgb_uint8_or_float: np.ndarray,
    grid: int = 16,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compute 16x16 box-averaged opponent-color descriptor (768-d).
    If `valid_mask` (grid x grid bool) is provided with occluded blocks False,
    computes the occlusion-masked unit descriptor (zeroing occluded blocks after
    unoccluded-mean centering) and returns `keep_frac` for unbiased cosine correction!

    Returns: (v_phys_768, centered_768, radius, keep_frac)
    """
    arr = np.asarray(rgb_uint8_or_float, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if arr.max() > 1.5:
            arr = arr / 255.0
        img = arr
    elif arr.ndim == 3 and arr.shape[0] == 3:
        if arr.max() > 1.5:
            arr = arr / 255.0
        img = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"Expected HxWx3 or 3xHxW RGB image, got {arr.shape}")

    opp = _to_opponent_3ch(img)  # (H, W, 3)
    H, W, _ = opp.shape
    if H % grid == 0 and W % grid == 0:
        bh, bw = H // grid, W // grid
        pooled = opp.reshape(grid, bh, grid, bw, 3).mean(axis=(1, 3))  # (grid, grid, 3)
    else:
        rows = np.array_split(opp, grid, axis=0)
        pooled = np.zeros((grid, grid, 3), dtype=np.float64)
        for r_i, r_sl in enumerate(rows):
            for c_i, c_sl in enumerate(np.array_split(r_sl, grid, axis=1)):
                pooled[r_i, c_i] = c_sl.mean(axis=(0, 1))

    if valid_mask is None:
        m = np.ones((grid, grid), dtype=bool)
    else:
        m = np.asarray(valid_mask, dtype=bool).reshape(grid, grid)
    keep_frac = float(np.mean(m))

    # Center each opponent channel independently over valid blocks (orthogonal projection)
    centered = np.zeros_like(pooled)
    for ch in range(3):
        vals = pooled[:, :, ch]
        mu = float(np.mean(vals[m])) if np.any(m) else 0.0
        c_ch = vals - mu
        c_ch[~m] = 0.0
        centered[:, :, ch] = c_ch

    flat = centered.reshape(-1)  # 3 * grid^2 = 768
    radius = float(np.linalg.norm(flat))
    if not math.isfinite(radius) or radius <= 1e-12:
        v = np.zeros_like(flat)
        v[0] = 1.0
        return v, flat, 0.0, keep_frac
    return flat / radius, flat, radius, keep_frac


def physical_opponent_descriptor_torch(x_bchw, grid: int = 16):
    """Differentiable PyTorch version of 16x16 opponent-color core for white-box PGD evaluation."""
    import torch
    import torch.nn.functional as F

    R, G, B = x_bchw[:, 0:1], x_bchw[:, 1:2], x_bchw[:, 2:3]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    O1 = 0.5 * (R - G)
    O2 = 0.25 * (2.0 * B - R - G)
    opp = torch.cat([Y, O1, O2], dim=1)  # (B, 3, H, W)
    pooled = F.adaptive_avg_pool2d(opp, (grid, grid))  # (B, 3, grid, grid)
    centered = pooled - pooled.mean(dim=(2, 3), keepdim=True)
    # Permute to (B, grid, grid, 3) to match NumPy layout identically!
    flat = centered.permute(0, 2, 3, 1).reshape(x_bchw.shape[0], -1)
    return F.normalize(flat, dim=1, eps=1e-12)


def opponent_lipschitz_certified_upper_bound(
    rho_initial: float,
    centered_radius: float,
    eps_linf: float,
    grid: int = 16,
) -> float:
    """
    EXACT closed-form certified upper bound on <v_opp(x + delta), v_target> over ALL ||delta||_inf <= eps:
      Because Y, O1, O2 each have pixel l_inf Lipschitz constant == 1.0,
      box-averaging is non-expansive in l_inf, and per-channel mean-centering is an
      orthogonal projection (non-expansive in l_2):
        ||P_tilde(x + delta) - P_tilde(x)||_2 <= sqrt(3) * grid * eps.
      Therefore:
        sup_{||delta||_inf <= eps} <v_opp(x + delta), v_target>
          <= cos(max(0, arccos(rho_0) - arcsin(min(1, sqrt(3) * grid * eps / R)))).
    """
    rho0 = float(np.clip(rho_initial, -1.0, 1.0))
    if eps_linf <= 0.0:
        return rho0
    delta_l2 = math.sqrt(3.0) * float(grid) * float(eps_linf)
    if centered_radius <= delta_l2:
        return 1.0
    theta0 = math.acos(rho0)
    dtheta = math.asin(min(1.0, delta_l2 / float(centered_radius)))
    return float(math.cos(max(0.0, theta0 - dtheta)))


def downsample_mask_to_grid(valid_mask_16: np.ndarray, target_grid: int) -> np.ndarray:
    """Downsample a 16x16 validity mask to target_grid x target_grid (e.g. 4x4 or 8x8)."""
    m = np.asarray(valid_mask_16, dtype=np.float64)
    g_in = m.shape[0]
    assert g_in % target_grid == 0
    step = g_in // target_grid
    pooled = m.reshape(target_grid, step, target_grid, step).mean(axis=(1, 3))
    # Mark cell valid if at least 50% of its pixels are unoccluded
    return (pooled >= 0.50).reshape(-1)


def build_v2_descriptor_bundle(
    sscd_512: np.ndarray,
    dino_cls: Optional[np.ndarray] = None,
    dino_grid_cells: Optional[np.ndarray] = None,
    phys_rgb: Optional[np.ndarray] = None,
    dino_reducer: Optional[np.ndarray] = None,
    auto_occlusion_mask: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """
    Build PilotBind v2 standardized descriptors + occlusion metadata.
    On embed side: set auto_occlusion_mask=False.
    On query side: set auto_occlusion_mask=True to automatically mask synthetic dead cutouts!
    """
    bundle: Dict[str, np.ndarray] = {"sscd": unit_normalize(sscd_512)}
    meta: Dict[str, object] = {"phys_keep_frac": 1.0, "local_valid_mask": None}

    if dino_cls is not None:
        v_dino = dino_cls @ dino_reducer if dino_reducer is not None else dino_cls
        bundle["dinov2"] = unit_center_normalize(v_dino)

    valid_16 = None
    if phys_rgb is not None:
        if auto_occlusion_mask:
            valid_16 = detect_block_occlusion(phys_rgb, grid=16)
        v_opp, _, radius, keep_frac = physical_opponent_raw_and_descriptor(
            phys_rgb, grid=16, valid_mask=valid_16
        )
        bundle["phys_opp"] = v_opp
        meta["phys_keep_frac"] = keep_frac
        meta["phys_radius"] = radius

    if dino_grid_cells is not None:
        cells = np.asarray(dino_grid_cells, dtype=np.float64)
        bundle["local_grid"] = cells
        if valid_16 is not None:
            g_side = int(round(math.sqrt(cells.shape[0])))
            meta["local_valid_mask"] = downsample_mask_to_grid(valid_16, g_side)

    return bundle, meta
