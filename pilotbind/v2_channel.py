"""
PilotBind v2 Channel:
  1. Anisotropic Channel-Spectral Orthogonal Basis (supports SD 2.1 4x64x64 AND SDXL 4x128x128!)
     with optional per-ring 4x4 orthogonal cross-channel rotation Q_b in O(4) -> EXACT N(0, I_d)!
  2. Closed-Form Convex Lagrangian Waterfilling Solver for optimal per-mode coupling gamma*(m).
  3. 5G MIMO Joint Whitened Interference-Cancelled Bussgang Estimator (eliminates inter-channel
     AND inter-cell CDMA crosstalk, plus automatic occlusion-masked cell/physical compensation!).
  4. Fast Proximal FISTA + Chambolle 2D Total-Variation LASSO for sharp sparse blind tamper
     localization (supports both 4x4 and 8x8 grids!).
"""
from __future__ import annotations

import hmac
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import dctn, idctn
from scipy.stats import norm

from .channel import (
    gauss_to_halfnorm,
    keyed_gauss_project,
    keyed_local_grid_project,
    keyed_pilot_gaussian,
    rank_gaussianize,
)


DEFAULT_V2_WEIGHTS: Dict[str, float] = {
    "sscd": 0.35,
    "dinov2": 0.25,
    "local_grid": 0.20,
    "phys_opp": 0.20,
}


# ---------------------------------------------------------------------------
# Generic Shape-Agnostic Orthonormal 2D-DCT + Per-Ring O(4) Orthogonal Basis
# ---------------------------------------------------------------------------
def dct2d_generic(z_chw: np.ndarray) -> np.ndarray:
    arr = np.asarray(z_chw, dtype=np.float64)
    assert arr.ndim == 3
    return dctn(arr, axes=(1, 2), norm="ortho")


def idct2d_generic(w_chw: np.ndarray) -> np.ndarray:
    arr = np.asarray(w_chw, dtype=np.float64)
    assert arr.ndim == 3
    return idctn(arr, axes=(1, 2), norm="ortho")


def normalized_radial_grid(h: int, w: int) -> np.ndarray:
    """Normalized radial frequency r_norm in [0, sqrt(2)] so SD2.1 (64x64) and SDXL (128x128) share one scale."""
    u = np.arange(h, dtype=np.float64)[:, None] / float(h)
    v = np.arange(w, dtype=np.float64)[None, :] / float(w)
    return np.sqrt(u * u + v * v)


# ---------------------------------------------------------------------------
# Closed-Form Convex Lagrangian Waterfilling Optimizer
# ---------------------------------------------------------------------------
def solve_convex_waterfilling(
    n_modes: np.ndarray,
    c2_modes: np.ndarray,
    s_modes: np.ndarray,
    energy_budget: float,
    gamma_max: float = 0.68,
    min_core_zero_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Solve the exact concave-objective convex-budget waterfilling problem:
      max_{gamma in [0, gamma_max]^M}  sum_m n_m * (c_m^2 * gamma_m^2) / (1 - c_m^2 * (1 - gamma_m^2))
      s.t.  sum_m n_m * s_m * (1 - sqrt(1 - gamma_m^2)) <= energy_budget
    Note: Letting t_m = gamma_m^2 in [0, gamma_max^2]:
      f_m(t) = c_m^2 * t / (1 - c_m^2 + c_m^2 * t)  is strictly increasing & strictly concave in t!
      g_m(t) = s_m * (1 - sqrt(1 - t))              is strictly increasing & strictly convex in t!
    Therefore for any Lagrange multiplier mu > 0, the per-mode optimality condition
      f'_m(t) / g'_m(t) = mu
    has a UNIQUE monotone root t_m*(mu) in [0, gamma_max^2], found cleanly via nested bisection!
    """
    n = np.asarray(n_modes, dtype=np.float64)
    c2 = np.clip(np.asarray(c2_modes, dtype=np.float64), 1e-6, 0.995)
    s = np.maximum(np.asarray(s_modes, dtype=np.float64), 1e-6)
    M = len(n)
    t_max = float(gamma_max) ** 2
    locked_zero = np.zeros(M, dtype=bool) if min_core_zero_mask is None else np.asarray(min_core_zero_mask, dtype=bool)

    def marginal_ratio(m_idx: int, t: float) -> float:
        # f'_m(t) = c2*(1-c2) / (1 - c2 + c2*t)^2
        # g'_m(t) = s / (2 * sqrt(1 - t))
        c2m = c2[m_idx]
        sm = s[m_idx]
        denom = (1.0 - c2m + c2m * t) ** 2
        fp = c2m * (1.0 - c2m) / max(denom, 1e-12)
        gp = sm / (2.0 * math.sqrt(max(1.0 - t, 1e-12)))
        return fp / max(gp, 1e-12)

    def solve_for_mu(mu: float) -> np.ndarray:
        t_out = np.zeros(M, dtype=np.float64)
        for i in range(M):
            if locked_zero[i]:
                continue
            r0 = marginal_ratio(i, 0.0)
            if r0 <= mu:
                t_out[i] = 0.0
                continue
            rmax = marginal_ratio(i, t_max)
            if rmax >= mu:
                t_out[i] = t_max
                continue
            lo, hi = 0.0, t_max
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if marginal_ratio(i, mid) > mu:
                    lo = mid
                else:
                    hi = mid
            t_out[i] = 0.5 * (lo + hi)
        return t_out

    def budget_used(t_vec: np.ndarray) -> float:
        return float(np.sum(n * s * (1.0 - np.sqrt(np.maximum(1.0 - t_vec, 1e-12)))))

    # Check if budget allows max everywhere
    t_full = np.where(locked_zero, 0.0, t_max)
    if budget_used(t_full) <= energy_budget:
        return np.sqrt(t_full)

    mu_lo, mu_hi = 0.0, float(max(marginal_ratio(i, 0.0) for i in range(M))) * 1.1 + 1e-3
    for _ in range(55):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        if budget_used(solve_for_mu(mu_mid)) > energy_budget:
            mu_lo = mu_mid
        else:
            mu_hi = mu_mid
    t_opt = solve_for_mu(0.5 * (mu_lo + mu_hi))
    return np.sqrt(np.clip(t_opt, 0.0, t_max))


# ---------------------------------------------------------------------------
# Fast Chambolle 2D Total-Variation Proximal Operator + Projected FISTA TV-LASSO
# ---------------------------------------------------------------------------
def _prox_tv2d_chambolle(y_2d: np.ndarray, lam_tv: float, n_iter: int = 30) -> np.ndarray:
    """Solve argmin_x 0.5 * ||x - y||_2^2 + lam_tv * TV_iso(x) via Chambolle dual projection."""
    if lam_tv <= 0.0:
        return y_2d.copy()
    H, W = y_2d.shape
    px = np.zeros((H, W), dtype=np.float64)
    py = np.zeros((H, W), dtype=np.float64)
    tau = 0.249
    for _ in range(n_iter):
        # Divergence of p
        div = np.zeros((H, W), dtype=np.float64)
        div[:, 0] += px[:, 0]
        div[:, 1:-1] += px[:, 1:-1] - px[:, :-2]
        div[:, -1] -= px[:, -2]
        div[0, :] += py[0, :]
        div[1:-1, :] += py[1:-1, :] - py[:-2, :]
        div[-1, :] -= py[-2, :]

        u = div - y_2d / lam_tv
        # Forward gradient of u
        gx = np.zeros((H, W), dtype=np.float64)
        gy = np.zeros((H, W), dtype=np.float64)
        gx[:, :-1] = u[:, 1:] - u[:, :-1]
        gy[:-1, :] = u[1:, :] - u[:-1, :]

        norm_g = np.sqrt(gx * gx + gy * gy)
        px = (px + tau * gx) / (1.0 + tau * norm_g)
        py = (py + tau * gy) / (1.0 + tau * norm_g)

    div = np.zeros((H, W), dtype=np.float64)
    div[:, 0] += px[:, 0]
    div[:, 1:-1] += px[:, 1:-1] - px[:, :-2]
    div[:, -1] -= px[:, -2]
    div[0, :] += py[0, :]
    div[1:-1, :] += py[1:-1, :] - py[:-2, :]
    div[-1, :] -= py[-2, :]
    return y_2d - lam_tv * div


def solve_tv_lasso_2d(
    A_mimo: np.ndarray,
    b_mimo: np.ndarray,
    rho_bg: float,
    grid_side: int,
    lam_l1: float = 0.08,
    lam_tv: float = 0.06,
    n_iter: int = 80,
) -> np.ndarray:
    """
    Solve the exact 2D Total-Variation LASSO tamper-mask inverse problem directly on
    the whitened MIMO normal equations:
      Let x = rho_bg * (1 - delta) be the true cell cosines, where delta in [0, 1]^M is
      the sparse, spatially contiguous tamper mask (0 = intact, 1 = tampered).
      min_{delta in [0, 1]^M}  0.5 * (rho_bg*(1-delta))^T A (rho_bg*(1-delta))
                               - b^T (rho_bg*(1-delta))
                               + lam_l1 * ||delta||_1 + lam_tv * TV_2D(delta)
    where A and b are normalized by the median diagonal of A so (lam_l1, lam_tv) are scale-invariant!
    """
    M = grid_side * grid_side
    scale = float(np.median(np.diag(A_mimo)))
    if scale <= 1e-12 or rho_bg <= 0.05:
        return np.zeros(M, dtype=np.float64)
    An = A_mimo / scale
    bn = b_mimo / scale

    # Smooth quadratic in delta: Q(delta) = 0.5 * delta^T H_d delta - g_d^T delta + const
    # Since x = rho_bg * (1 - delta), dx = -rho_bg * d(delta):
    #   grad_delta = rho_bg^2 * An @ delta - rho_bg * (rho_bg * An @ 1 - bn)
    ones = np.ones(M, dtype=np.float64)
    H_d = (rho_bg * rho_bg) * An
    g_d = rho_bg * (rho_bg * (An @ ones) - bn)

    # Lipschitz constant of grad_delta
    L = float(np.linalg.eigvalsh(H_d)[-1]) + 1e-6
    step = 1.0 / L

    delta = np.zeros(M, dtype=np.float64)
    y = delta.copy()
    t = 1.0

    for _ in range(n_iter):
        grad = H_d @ y - g_d
        z = y - step * grad
        # Prox of lam_l1 * ||delta||_1 + indicator_{[0, 1]} + lam_tv * TV_2D(delta)
        # Apply soft-thresholding (non-negative) then 2D TV prox then clip to [0, 1]
        z_shrunk = np.maximum(z - step * lam_l1, 0.0)
        z_tv = _prox_tv2d_chambolle(z_shrunk.reshape(grid_side, grid_side), step * lam_tv, n_iter=20).reshape(-1)
        delta_next = np.clip(z_tv, 0.0, 1.0)

        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = delta_next + ((t - 1.0) / t_next) * (delta_next - delta)
        delta = delta_next
        t = t_next

    return delta


# ---------------------------------------------------------------------------
# PilotBind v2 Channel: Eigen-Waterfilling + 5G MIMO + 2D TV-LASSO
# ---------------------------------------------------------------------------
@dataclass
class EigenWaterfillingConfig:
    latent_shape: Tuple[int, int, int] = (4, 64, 64)
    ring_edges_norm: Tuple[float, ...] = (0.0, 0.12, 0.20, 0.28, 0.36, 0.44, 0.54, 0.66, 0.80, 1.50)
    channel_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_V2_WEIGHTS))
    # Per-(ring, channel) gamma matrix of shape (n_rings, C); if None, uses smooth default waterfilling
    gamma_matrix: Optional[np.ndarray] = None
    # Per-ring 4x4 orthogonal cross-channel rotation matrices Q_rings of shape (n_rings, C, C); None -> Identity
    q_rings: Optional[np.ndarray] = None
    min_mode_pilot_z_sgn: float = 2.0
    mimo_ridge: float = 1e-2
    tv_lam_l1: float = 0.12
    tv_lam_tv: float = 0.08

    def normalized_weights(self) -> Dict[str, float]:
        tot = sum(float(v) for v in self.channel_weights.values())
        return {k: float(v) / tot for k, v in self.channel_weights.items()}


def default_waterfilling_gamma(n_rings: int, n_ch: int) -> np.ndarray:
    """Smooth frequency-progressive baseline before calibration-fitted Eigen-Waterfilling."""
    # 9 rings matching edges (0.0, 0.12, 0.20, 0.28, 0.36, 0.44, 0.54, 0.66, 0.80, 1.50)
    base = np.array([0.00, 0.12, 0.28, 0.38, 0.46, 0.50, 0.54, 0.56, 0.52], dtype=np.float64)
    if len(base) != n_rings:
        base = np.linspace(0.0, 0.56, n_rings)
        base[0] = 0.0
    return np.tile(base[:, None], (1, n_ch))


class EigenWaterfillingChannel:
    """
    PilotBind v2 Generalized Orthogonal Spectral Channel:
      - Works on ANY (C, H, W) diffusion latent (SD 2.1 4x64x64, SDXL 4x128x128, FLUX, etc.)
      - Exact N(0, I_d) preservation via orthonormal 2D-DCT + per-ring O(C) orthogonal rotation
      - Data-driven per-(ring, channel) convex waterfilling coupling gamma*(r, c)
      - Joint 5G MIMO MMSE decorrelation (zero inter-channel & inter-cell crosstalk)
      - 2D Total-Variation LASSO sparse tamper mask recovery (4x4 and 8x8)
    """

    def __init__(self, config: Optional[EigenWaterfillingConfig] = None):
        self.cfg = config or EigenWaterfillingConfig()
        self.C, self.H, self.W = self.cfg.latent_shape
        self.d = self.C * self.H * self.W
        self.weights = self.cfg.normalized_weights()

        self.r_norm_2d = normalized_radial_grid(self.H, self.W)  # (H, W)
        edges = self.cfg.ring_edges_norm
        self.n_rings = len(edges) - 1
        self.ring_masks_2d: List[np.ndarray] = []
        covered = np.zeros((self.H, self.W), dtype=bool)
        for b in range(self.n_rings):
            m = (self.r_norm_2d >= edges[b]) & (self.r_norm_2d < edges[b + 1])
            covered |= m
            self.ring_masks_2d.append(m)
        assert np.all(covered), "ring_edges_norm must cover [0, sqrt(2)]"

        # Per-ring orthogonal cross-channel matrices Q_b in O(C)
        if self.cfg.q_rings is not None:
            self.q_rings = np.asarray(self.cfg.q_rings, dtype=np.float64)
            assert self.q_rings.shape == (self.n_rings, self.C, self.C)
        else:
            self.q_rings = np.tile(np.eye(self.C, dtype=np.float64)[None, :, :], (self.n_rings, 1, 1))

        # Per-(ring, channel) coupling gamma matrix
        if self.cfg.gamma_matrix is not None:
            self.gamma_mat = np.asarray(self.cfg.gamma_matrix, dtype=np.float64)
            assert self.gamma_mat.shape == (self.n_rings, self.C)
        else:
            self.gamma_mat = default_waterfilling_gamma(self.n_rings, self.C)

        # Build flat gamma vector and mode masks in transformed eigen-DCT coordinates (C, H, W) -> flat
        gamma_3d = np.zeros((self.C, self.H, self.W), dtype=np.float64)
        self.mode_list: List[Tuple[int, int, float, np.ndarray]] = []  # (ring_b, ch_c, gamma, flat_mask)
        for b in range(self.n_rings):
            m2d = self.ring_masks_2d[b]
            for c in range(self.C):
                g_val = float(self.gamma_mat[b, c])
                assert 0.0 <= g_val < 1.0
                gamma_3d[c, m2d] = g_val
                mask3d = np.zeros((self.C, self.H, self.W), dtype=bool)
                mask3d[c, m2d] = True
                self.mode_list.append((b, c, g_val, mask3d.reshape(-1)))

        self.gamma_vec = gamma_3d.reshape(-1)
        self.pilot_scale_vec = np.sqrt(1.0 - self.gamma_vec * self.gamma_vec)
        self.r_norm_flat = np.broadcast_to(self.r_norm_2d[None, :, :], (self.C, self.H, self.W)).reshape(-1).copy()

    def forward_transform(self, z_chw: np.ndarray) -> np.ndarray:
        """Exact orthogonal transform T(z) = (oplus_b Q_b^T) o DCT2D(z) -> flat (d,)."""
        w = dct2d_generic(z_chw)  # (C, H, W)
        out = np.empty_like(w)
        for b in range(self.n_rings):
            m2d = self.ring_masks_2d[b]
            # w[:, m2d] has shape (C, n_b)
            out[:, m2d] = self.q_rings[b].T @ w[:, m2d]
        return out.reshape(-1)

    def inverse_transform(self, u_flat: np.ndarray) -> np.ndarray:
        """Exact inverse orthogonal transform T^{-1}(u) = IDCT2D((oplus_b Q_b) u) -> (C, H, W)."""
        u = np.asarray(u_flat, dtype=np.float64).reshape(self.C, self.H, self.W)
        w = np.empty_like(u)
        for b in range(self.n_rings):
            m2d = self.ring_masks_2d[b]
            w[:, m2d] = self.q_rings[b] @ u[:, m2d]
        return idct2d_generic(w)

    def make_draft_latent(self, index_i: int, k_prng: bytes, sigma_written: np.ndarray) -> np.ndarray:
        g0 = keyed_pilot_gaussian(index_i, k_prng, d=self.d)
        a0 = gauss_to_halfnorm(g0)
        u_ref = np.asarray(sigma_written, dtype=np.float64).reshape(-1) * a0
        return self.inverse_transform(u_ref).astype(np.float32)

    def _superpose_descriptors(
        self,
        index_i: int,
        k_prng: bytes,
        descriptors: Dict[str, np.ndarray],
        need_cell_projs: bool = False,
        local_valid_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Optional[List[np.ndarray]]]:
        h_by_ch: Dict[str, np.ndarray] = {}
        cell_projs: Optional[List[np.ndarray]] = None
        h_sum = np.zeros(self.d, dtype=np.float64)
        for name, alpha_k in self.weights.items():
            assert name in descriptors, f"Missing descriptor channel {name!r}"
            val = descriptors[name]
            if val.ndim == 2:
                _, cells = keyed_local_grid_project(index_i, k_prng, name, val, d=self.d)
                if local_valid_mask is not None:
                    vm = np.asarray(local_valid_mask, dtype=bool).reshape(-1)
                    if np.any(vm):
                        h_tot = np.sum([cells[c] for c in range(len(cells)) if vm[c]], axis=0) / math.sqrt(float(np.sum(vm)))
                    else:
                        h_tot = np.sum(cells, axis=0) / math.sqrt(float(len(cells)))
                else:
                    h_tot = np.sum(cells, axis=0) / math.sqrt(float(len(cells)))
                h_by_ch[name] = h_tot
                if need_cell_projs:
                    cell_projs = cells
            else:
                h_by_ch[name] = keyed_gauss_project(index_i, k_prng, name, val, d=self.d)
            h_sum += math.sqrt(alpha_k) * h_by_ch[name]
        return h_sum, h_by_ch, cell_projs

    def embed(
        self,
        index_i: int,
        k_prng: bytes,
        sigma_written: np.ndarray,
        descriptors: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        sig = np.asarray(sigma_written, dtype=np.float64).reshape(-1)
        g0 = keyed_pilot_gaussian(index_i, k_prng, d=self.d)
        h_sum, _, _ = self._superpose_descriptors(index_i, k_prng, descriptors, need_cell_projs=False)

        g_wm = self.pilot_scale_vec * g0 + self.gamma_vec * h_sum
        a0 = gauss_to_halfnorm(g0)
        a_wm = gauss_to_halfnorm(g_wm)

        u_ref = sig * a0
        u_wm = sig * a_wm
        diff = u_wm - u_ref
        energy_l2_sq = float(np.sum(diff * diff))
        cos_z = float(np.dot(u_ref, u_wm) / (math.sqrt(float(np.sum(u_ref ** 2) * np.sum(u_wm ** 2))) + 1e-12))

        low_mask = self.r_norm_flat < 0.375  # equivalent to r < 24 on 64x64
        cos_low = float(
            np.dot(u_ref[low_mask], u_wm[low_mask])
            / (math.sqrt(float(np.sum(u_ref[low_mask] ** 2) * np.sum(u_wm[low_mask] ** 2))) + 1e-12)
        )

        return {
            "z_ref": self.inverse_transform(u_ref).astype(np.float32),
            "z_wm": self.inverse_transform(u_wm).astype(np.float32),
            "g_wm": g_wm,
            "cos_z": cos_z,
            "cos_low_r24": cos_low,
            "energy_l2_sq": energy_l2_sq,
            "fallback": False,
        }

    def observe(
        self,
        z_hat_chw: np.ndarray,
        index_hat: int,
        sigma_hat: np.ndarray,
        k_prng: bytes,
        query_descriptors: Dict[str, np.ndarray],
        occlusion_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        PilotBind v2 Joint MIMO MMSE + 2D TV-LASSO Blind Readout:
          1. Unsigned rank-Gaussian pilot diagnostics across full spectrum, core (r<0.18),
             and shell (r>=0.375) + spectral-drop ratio for ScrubMag/ScrubShell/Reflect05 veto.
          2. Per-(ring, channel) pilot SNR estimation & interference cancellation.
          3. Joint 5G MIMO Normal-Equation MMSE across all K global/local channels (zero crosstalk!).
          4. Automatic occlusion-aware unbiased compensation for phys_opp and local_grid.
          5. Global-cancelled Joint MIMO + 2D TV-LASSO sparse blind tamper map (4x4 or 8x8!).
        """
        u_hat = self.forward_transform(z_hat_chw)  # (d,)
        sig = np.asarray(sigma_hat, dtype=np.float64).reshape(-1)
        g0 = keyed_pilot_gaussian(index_hat, k_prng, d=self.d)

        # 1. Unsigned rank-Gaussian pilot forensics (core, shell, all, Z2)
        g_abs_all = rank_gaussianize(np.abs(u_hat))
        z_abs_all = float(np.dot(g_abs_all, g0) / (float(np.linalg.norm(g0)) + 1e-12))

        g_abs_sq = g_abs_all * g_abs_all - 1.0
        g0_sq = g0 * g0 - 1.0
        z2_abs_all = float(
            math.sqrt(self.d)
            * np.dot(g_abs_sq, g0_sq)
            / (math.sqrt(float(np.sum(g_abs_sq ** 2) * np.sum(g0_sq ** 2))) + 1e-12)
        )

        core_mask = self.r_norm_flat < 0.20
        shell_mask = self.r_norm_flat >= 0.375
        g_abs_core = rank_gaussianize(np.abs(u_hat[core_mask]))
        z_abs_core = float(np.dot(g_abs_core, g0[core_mask]) / (float(np.linalg.norm(g0[core_mask])) + 1e-12))
        g_abs_shell = rank_gaussianize(np.abs(u_hat[shell_mask]))
        z_abs_shell = float(np.dot(g_abs_shell, g0[shell_mask]) / (float(np.linalg.norm(g0[shell_mask])) + 1e-12))
        # Mid-high vs core unsigned pilot ratio distinguishes Blur3 (smooth decay) from ScrubShell (cliff to ~0)
        mh_mask = (self.r_norm_flat >= 0.375) & (self.r_norm_flat < 0.625)
        hi_mask = self.r_norm_flat >= 0.625
        z_abs_mh = float(np.dot(rank_gaussianize(np.abs(u_hat[mh_mask])), g0[mh_mask]) / (float(np.linalg.norm(g0[mh_mask])) + 1e-12))
        z_abs_hi = float(np.dot(rank_gaussianize(np.abs(u_hat[hi_mask])), g0[hi_mask]) / (float(np.linalg.norm(g0[hi_mask])) + 1e-12))

        # 2. Signed per-(ring, channel) pilot estimation & interference cancellation
        u_signed = sig * u_hat
        active_modes: List[Tuple[np.ndarray, np.ndarray, float, float, float, int]] = []
        mode_c_ests: List[float] = []

        for b_idx, c_idx, g_m, mask in self.mode_list:
            nm = int(np.sum(mask))
            if nm < 8:
                continue
            g0_m = g0[mask]
            g0_sq_m = float(np.dot(g0_m, g0_m))
            um = u_signed[mask]
            um_norm = (um - float(np.mean(um))) / (float(np.std(um)) + 1e-12)
            z_sgn_m = float(np.dot(um_norm, g0_m) / (math.sqrt(g0_sq_m) + 1e-12))
            beta_m = float(np.dot(um_norm, g0_m) / (g0_sq_m + 1e-12))
            p_scale = math.sqrt(max(1.0 - g_m * g_m, 1e-12))
            c_est = max(beta_m / p_scale, 0.0)
            resid_m = um_norm - beta_m * g0_m
            v_m = max(float(np.mean(resid_m * resid_m)), 1e-4)
            mode_c_ests.append(c_est)

            if g_m > 0.0 and z_sgn_m >= self.cfg.min_mode_pilot_z_sgn and c_est > 1e-4:
                active_modes.append((mask, resid_m, g_m, c_est, v_m, nm))

        # 3. Project query descriptors (with optional occlusion mask for local_grid)
        local_valid = None
        phys_keep_frac = 1.0
        if occlusion_meta is not None:
            local_valid = occlusion_meta.get("local_valid_mask")
            phys_keep_frac = float(occlusion_meta.get("phys_keep_frac", 1.0))

        h_sum, h_by_ch, cell_projs = self._superpose_descriptors(
            index_hat,
            k_prng,
            query_descriptors,
            need_cell_projs=("local_grid" in self.weights),
            local_valid_mask=local_valid,
        )

        info_total = sum(nm * (c_m * g_m) ** 2 / v_m for _, _, g_m, c_m, v_m, nm in active_modes)
        ch_names = list(self.weights.keys())
        K = len(ch_names)

        if info_total <= 1e-6:
            return {
                "Z_abs_all": z_abs_all,
                "Z2_abs_all": z2_abs_all,
                "Z_abs_core": z_abs_core,
                "Z_abs_shell": z_abs_shell,
                "Z_abs_mh": z_abs_mh,
                "Z_abs_hi": z_abs_hi,
                "info_total": 0.0,
                "rho_hat": {k: float("nan") for k in ch_names},
                "se_hat": {k: float("inf") for k in ch_names},
                "z_bind": {k: 0.0 for k in ch_names},
                "rho_pooled": float("nan"),
                "se_pooled": float("inf"),
                "z_pooled": 0.0,
                "local_heatmap_mimo": None,
                "local_tamper_tv": None,
                "local_cell_se": float("inf"),
                "phys_keep_frac": phys_keep_frac,
            }

        # 4. 5G MIMO Joint Whitened Normal Equations across all K channels!
        # Model in each active mode m:
        #   resid_m = (c_m * g_m) * sum_k (sqrt(alpha_k) * rho_k) * h_k[m] + eps_m, Var(eps_m) = v_m
        A_K = np.zeros((K, K), dtype=np.float64)
        b_K = np.zeros(K, dtype=np.float64)
        scales_K = np.array([math.sqrt(self.weights[k]) for k in ch_names], dtype=np.float64)

        for mask, resid_m, g_m, c_m, v_m, _ in active_modes:
            cg = c_m * g_m
            inv_v = 1.0 / v_m
            # Build H_m of shape (n_m, K) with columns scaled by sqrt(alpha_k)
            Hm = np.column_stack([scales_K[idx] * h_by_ch[ch_names[idx]][mask] for idx in range(K)])
            A_K += (cg * cg * inv_v) * (Hm.T @ Hm)
            b_K += (cg * inv_v) * (Hm.T @ resid_m)

        # Solve MIMO MMSE with tiny ridge for numerical conditioning
        A_reg = A_K + self.cfg.mimo_ridge * np.eye(K)
        A_inv = np.linalg.inv(A_reg)
        rho_mimo_vec = A_inv @ b_K
        se_mimo_vec = np.sqrt(np.maximum(np.diag(A_inv), 1e-12))

        rho_hat: Dict[str, float] = {}
        se_hat: Dict[str, float] = {}
        z_bind: Dict[str, float] = {}
        for idx, name in enumerate(ch_names):
            r_val = float(rho_mimo_vec[idx])
            s_val = float(se_mimo_vec[idx])
            # Unbiased occlusion compensation for masked phys_opp and masked local_grid
            if name == "phys_opp" and 0.45 <= phys_keep_frac < 0.999:
                corr = 1.0 / math.sqrt(phys_keep_frac)
                r_val *= corr
                s_val *= corr
            elif name == "local_grid" and local_valid is not None:
                kf = float(np.mean(local_valid))
                if 0.45 <= kf < 0.999:
                    # Drop-cell normalization scales signal by sqrt(kf) relative to full M-cell embedding!
                    corr = 1.0 / math.sqrt(kf)
                    r_val *= corr
                    s_val *= corr
            rho_hat[name] = r_val
            se_hat[name] = s_val
            z_bind[name] = float(r_val / (s_val + 1e-12))

        # Pooled MIMO optimal weighted combination across all K channels
        w_vec = np.array([self.weights[k] for k in ch_names], dtype=np.float64)
        rho_pooled = float(np.dot(w_vec, np.array([rho_hat[k] for k in ch_names])))
        se_pooled = float(math.sqrt(float(w_vec @ A_inv @ w_vec)))
        z_pooled = float(rho_pooled / (se_pooled + 1e-12))

        # 5. Global-Cancelled Joint MIMO + 2D TV-LASSO Sparse Blind Localization!
        local_heatmap_mimo: Optional[List[float]] = None
        local_tamper_tv: Optional[List[float]] = None
        local_cell_se = float("inf")

        if cell_projs is not None and "local_grid" in self.weights:
            M_cells = len(cell_projs)
            grid_side = int(round(math.sqrt(M_cells)))
            scale_cell = math.sqrt(self.weights["local_grid"] / float(M_cells))

            # Subtract MIMO-estimated non-local global channels from each active mode's residual!
            A_loc = np.zeros((M_cells, M_cells), dtype=np.float64)
            b_loc = np.zeros(M_cells, dtype=np.float64)

            for mask, resid_m, g_m, c_m, v_m, _ in active_modes:
                cg = c_m * g_m
                inv_v = 1.0 / v_m
                r_clean = resid_m.copy()
                for idx, name in enumerate(ch_names):
                    if name == "local_grid":
                        continue
                    # Subtract raw (pre-occlusion-corrected) MIMO contribution of global channel
                    r_clean -= (cg * scales_K[idx] * float(rho_mimo_vec[idx])) * h_by_ch[name][mask]

                H_loc = scale_cell * np.column_stack([cell_projs[c][mask] for c in range(M_cells)])  # (nm, M)
                A_loc += (cg * cg * inv_v) * (H_loc.T @ H_loc)
                b_loc += (cg * inv_v) * (H_loc.T @ r_clean)

            # Joint MIMO per-cell cosines (crosstalk-free!)
            A_loc_reg = A_loc + 0.05 * np.eye(M_cells)
            A_loc_inv = np.linalg.inv(A_loc_reg)
            rho_cells = A_loc_inv @ b_loc
            local_cell_se = float(math.sqrt(float(np.median(np.diag(A_loc_inv)))))
            local_heatmap_mimo = [float(x) for x in rho_cells]

            # 2D Total-Variation LASSO sparse tamper probability delta in [0, 1]^M
            # Estimate intact background cell cosine rho_bg robustly via upper 75th percentile of cells
            rho_bg = float(np.clip(np.quantile(rho_cells, 0.75), 0.20, 1.0))
            delta_tv = solve_tv_lasso_2d(
                A_loc,
                b_loc,
                rho_bg=rho_bg,
                grid_side=grid_side,
                lam_l1=self.cfg.tv_lam_l1,
                lam_tv=self.cfg.tv_lam_tv,
            )
            local_tamper_tv = [float(x) for x in delta_tv]

        return {
            "Z_abs_all": z_abs_all,
            "Z2_abs_all": z2_abs_all,
            "Z_abs_core": z_abs_core,
            "Z_abs_shell": z_abs_shell,
            "Z_abs_mh": z_abs_mh,
            "Z_abs_hi": z_abs_hi,
            "info_total": float(info_total),
            "rho_hat": rho_hat,
            "se_hat": se_hat,
            "z_bind": z_bind,
            "rho_pooled": rho_pooled,
            "se_pooled": se_pooled,
            "z_pooled": z_pooled,
            "local_heatmap_mimo": local_heatmap_mimo,
            "local_tamper_tv": local_tamper_tv,
            "local_cell_se": local_cell_se,
            "phys_keep_frac": phys_keep_frac,
        }


# ---------------------------------------------------------------------------
# Calibration Helper: Fit Data-Driven Eigen-Waterfilling on Disjoint Cal Latents
# ---------------------------------------------------------------------------
def fit_eigen_waterfilling_from_pairs(
    z_clean_list: List[np.ndarray],
    z_inv_distorted_list: List[np.ndarray],
    latent_shape: Tuple[int, int, int] = (4, 64, 64),
    ring_edges_norm: Tuple[float, ...] = (0.0, 0.12, 0.20, 0.28, 0.36, 0.44, 0.54, 0.66, 0.80, 1.50),
    energy_budget_frac: float = 0.055,
    gamma_max: float = 0.68,
    fit_channel_rotations: bool = True,
) -> EigenWaterfillingConfig:
    """
    Strictly calibration-side (zero test leakage) Eigen-Waterfilling fitter:
      1. Transforms paired (z_true, z_inverted_under_distortions) into 2D-DCT.
      2. For each radial ring b, optionally computes the exact 4x4 orthogonal PCA rotation Q_b in O(4)
         of the inversion error covariance Sigma_inv^(b) (minimizing cross-channel noise correlation).
      3. Measures empirical per-(ring, eigen-channel) inversion correlation c_{b,c}^2.
      4. Assigns forward perceptual sensitivity s_{b,c} decaying smoothly with frequency
         (locking ring 0 strictly to gamma=0 for exact structural core fidelity!).
      5. Runs exact convex Lagrangian waterfilling `solve_convex_waterfilling` to match
         a strict forward-drift energy budget!
    """
    C, H, W = latent_shape
    n_rings = len(ring_edges_norm) - 1
    r2d = normalized_radial_grid(H, W)
    ring_masks = [(r2d >= ring_edges_norm[b]) & (r2d < ring_edges_norm[b + 1]) for b in range(n_rings)]

    # Step 1: Collect DCT diffs per ring for cross-channel PCA rotation Q_b in O(C)
    w_true_all = [dct2d_generic(z) for z in z_clean_list]
    w_inv_all = [dct2d_generic(z) for z in z_inv_distorted_list]

    q_rings = np.tile(np.eye(C, dtype=np.float64)[None, :, :], (n_rings, 1, 1))
    if fit_channel_rotations and len(w_true_all) >= 4:
        for b in range(n_rings):
            m2d = ring_masks[b]
            errs = []
            for wt, wi in zip(w_true_all, w_inv_all):
                # Normalize each sample to unit variance before error covariance
                e = wi[:, m2d] - wt[:, m2d]  # (C, n_b)
                errs.append(e)
            E = np.concatenate(errs, axis=1)  # (C, N)
            cov = (E @ E.T) / float(max(E.shape[1], 1))
            eigvals, eigvecs = np.linalg.eigh(cov)
            # Deterministic sign convention for canonical orthogonal basis
            for j in range(C):
                if eigvecs[np.argmax(np.abs(eigvecs[:, j])), j] < 0:
                    eigvecs[:, j] *= -1.0
            q_rings[b] = eigvecs  # columns are eigenvectors -> Q^T Q = I

    # Step 2: Estimate per-(ring, eigen-channel) empirical c^2
    n_modes = []
    c2_modes = []
    s_modes = []
    locked_zero = []

    for b in range(n_rings):
        m2d = ring_masks[b]
        n_b = int(np.sum(m2d))
        r_mid = 0.5 * (ring_edges_norm[b] + min(ring_edges_norm[b + 1], 1.1))
        # Balanced perceptual sensitivity s(r): protects low-frequency layout while allowing strong mid-band allocation
        s_ring = 1.0 / (0.40 + r_mid * r_mid)

        for c in range(C):
            corrs_sq = []
            for wt, wi in zip(w_true_all, w_inv_all):
                ut = (q_rings[b].T @ wt[:, m2d])[c]
                ui = (q_rings[b].T @ wi[:, m2d])[c]
                num = float(np.dot(ut, ui))
                den = math.sqrt(float(np.sum(ut * ut) * np.sum(ui * ui))) + 1e-12
                cm = max(num / den, 0.0)
                corrs_sq.append(cm * cm)
            # Emphasize robust survival under harsh low-pass distortions (median/mean of c^2)
            c2_eff = 0.5 * float(np.mean(corrs_sq)) + 0.5 * float(np.median(corrs_sq))
            n_modes.append(n_b)
            c2_modes.append(max(c2_eff, 1e-4))
            s_modes.append(s_ring)
            locked_zero.append(b == 0)  # lock DC / ultra-low core ring strictly to gamma=0!

    n_arr = np.array(n_modes, dtype=np.float64)
    c2_arr = np.array(c2_modes, dtype=np.float64)
    s_arr = np.array(s_modes, dtype=np.float64)
    # Budget scaled to total weighted capacity sum_m n_m * s_m
    total_weighted = float(np.sum(n_arr[~np.array(locked_zero)] * s_arr[~np.array(locked_zero)]))
    budget = float(energy_budget_frac) * total_weighted

    gamma_flat = solve_convex_waterfilling(
        n_arr,
        c2_arr,
        s_arr,
        energy_budget=budget,
        gamma_max=gamma_max,
        min_core_zero_mask=np.array(locked_zero, dtype=bool),
    )
    gamma_mat = gamma_flat.reshape(n_rings, C)
    return EigenWaterfillingConfig(
        latent_shape=latent_shape,
        ring_edges_norm=ring_edges_norm,
        gamma_matrix=gamma_mat,
        q_rings=q_rings,
    )
