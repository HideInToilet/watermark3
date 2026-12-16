"""
PilotBind Channel: Pilot-Coupled Spectral Gaussian CDMA Magnitude Channel
with exact N(0, I_d) distribution preservation, Bussgang-unbiased continuous cosine
recovery, band-wise Wiener combining, and per-image confidence intervals.
"""
from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

from .carrier import dct_radial_grid, dct_to_latent, haar_ll_2x2, latent_to_dct


# (name, r_min_inclusive, r_max_exclusive, gamma)
DEFAULT_SPECTRAL_BANDS: Tuple[Tuple[str, float, float, float], ...] = (
    ("core_r0_12", 0.0, 12.0, 0.00),
    ("midlow_r12_24", 12.0, 24.0, 0.30),
    ("midhigh_r24_40", 24.0, 40.0, 0.45),
    ("high_r40_inf", 40.0, 1e9, 0.55),
)

DEFAULT_CHANNEL_WEIGHTS: Dict[str, float] = {
    "sscd": 0.35,
    "dinov2": 0.25,
    "local_grid": 0.20,
    "phys_lf": 0.20,
}


def halfnorm_cdf(a: np.ndarray) -> np.ndarray:
    return np.clip(2.0 * norm.cdf(a) - 1.0, 1e-12, 1.0 - 1e-12)


def halfnorm_ppf(u: np.ndarray) -> np.ndarray:
    return norm.ppf(0.5 * (1.0 + np.clip(u, 1e-12, 1.0 - 1e-12)))


def gauss_to_halfnorm(g: np.ndarray) -> np.ndarray:
    """Strictly monotone probability-integral transport N(0, 1) -> |N(0, 1)|."""
    return halfnorm_ppf(norm.cdf(g))


def rank_gaussianize(x: np.ndarray) -> np.ndarray:
    """Exact distribution-free empirical normal scores, invariant to any monotone scaling."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    return norm.ppf(ranks)


def _derive_seed_u64(k_prng: bytes, index_i: int, domain: str) -> int:
    msg = b"pilotbind|v1|" + int(index_i).to_bytes(4, "big") + b"|" + domain.encode("utf-8")
    digest = hmac.digest(k_prng, msg, "sha256")
    return int.from_bytes(digest[:16], "big")


def keyed_pilot_gaussian(index_i: int, k_prng: bytes, d: int = 16384) -> np.ndarray:
    """Fresh domain-separated standard Gaussian pilot vector g^(0) ~ N(0, I_d)."""
    seed = _derive_seed_u64(k_prng, index_i, "pilot_g0")
    return np.random.default_rng(seed).standard_normal(d).astype(np.float64)


def keyed_gauss_project(index_i: int, k_prng: bytes, tag: str, unit_vec: np.ndarray, d: int = 16384) -> np.ndarray:
    """
    Exact keyed Gaussian projection h = G_i @ v where G_i ~ N(0, 1)^{d x m}.
    Because ||v||_2 == 1 and G_i is independent of v, h ~ N(0, I_d) EXACTLY.
    Uses float32 matmul for speed while promoting output to float64.
    """
    v = np.asarray(unit_vec, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n <= 1e-12:
        v = np.zeros_like(v)
        v[0] = 1.0
    else:
        v = v / n
    m = len(v)
    seed = _derive_seed_u64(k_prng, index_i, f"proj|{tag}")
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d, m), dtype=np.float32)
    h = (G @ v.astype(np.float32)).astype(np.float64)
    return h


def keyed_local_grid_project(
    index_i: int,
    k_prng: bytes,
    tag: str,
    cells_mxD: np.ndarray,
    d: int = 16384,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    CDMA superposition across M spatial cells (e.g., 4x4 = 16 cells):
      h_cell[c] = G_i^{(tag, c)} @ cell[c] ~ N(0, I_d) independently per cell c,
      h_total   = (1 / sqrt(M)) * sum_c h_cell[c] ~ N(0, I_d) EXACTLY.
    Returns (h_total, list_of_h_cells).
    """
    arr = np.asarray(cells_mxD, dtype=np.float64)
    assert arr.ndim == 2
    n_cells = arr.shape[0]
    cell_projs = [
        keyed_gauss_project(index_i, k_prng, f"{tag}|cell{c:02d}", arr[c], d=d)
        for c in range(n_cells)
    ]
    h_total = np.sum(cell_projs, axis=0) / math.sqrt(float(n_cells))
    return h_total, cell_projs


@dataclass(frozen=True)
class PilotBindConfig:
    bands: Tuple[Tuple[str, float, float, float], ...] = DEFAULT_SPECTRAL_BANDS
    channel_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CHANNEL_WEIGHTS))
    dim: int = 16384
    veto_z_abs_all: float = 5.0
    veto_z_abs_shell: float = 3.5
    min_band_pilot_z_sgn: float = 2.5
    ci_z_alpha: float = 1.96

    def normalized_weights(self) -> Dict[str, float]:
        tot = sum(float(v) for v in self.channel_weights.values())
        assert tot > 0.0
        return {k: float(v) / tot for k, v in self.channel_weights.items()}


class PilotBindChannel:
    """
    Zero-decode continuous spectral Gaussian CDMA channel in orthonormal 2D-DCT domain.
    """

    def __init__(self, config: Optional[PilotBindConfig] = None):
        self.config = config or PilotBindConfig()
        self.weights = self.config.normalized_weights()
        self.d = self.config.dim
        self.radii = dct_radial_grid()
        assert self.radii.size == self.d

        self.gamma_vec = np.zeros(self.d, dtype=np.float64)
        self.band_masks: List[Tuple[str, float, np.ndarray]] = []
        covered = np.zeros(self.d, dtype=bool)
        for name, r_lo, r_hi, gamma in self.config.bands:
            assert 0.0 <= gamma < 1.0, f"gamma must lie in [0, 1), got {gamma} for {name}"
            mask = (self.radii >= r_lo) & (self.radii < r_hi)
            assert not np.any(covered & mask), f"Overlapping spectral band: {name}"
            covered |= mask
            self.gamma_vec[mask] = gamma
            self.band_masks.append((name, float(gamma), mask))
        assert np.all(covered), "Spectral bands must partition all DCT coordinates"
        self.pilot_scale_vec = np.sqrt(1.0 - self.gamma_vec * self.gamma_vec)

    def make_draft_latent(self, index_i: int, k_prng: bytes, sigma_written: np.ndarray) -> np.ndarray:
        """Pass-1 draft initial latent z_ref = IDCT2(sigma_written * a^(0))."""
        g0 = keyed_pilot_gaussian(index_i, k_prng, d=self.d)
        a0 = gauss_to_halfnorm(g0)
        w_ref = np.asarray(sigma_written, dtype=np.float64) * a0
        return dct_to_latent(w_ref).astype(np.float32)

    def _superpose_descriptors(
        self,
        index_i: int,
        k_prng: bytes,
        descriptors: Dict[str, np.ndarray],
        need_cell_projs: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Optional[List[np.ndarray]]]:
        """Compute per-channel unit-variance Gaussian projections h^(k) and weighted CDMA sum."""
        h_by_ch: Dict[str, np.ndarray] = {}
        cell_projs: Optional[List[np.ndarray]] = None
        h_sum = np.zeros(self.d, dtype=np.float64)
        for name, alpha_k in self.weights.items():
            assert name in descriptors, f"Missing descriptor channel {name!r}"
            val = descriptors[name]
            if val.ndim == 2:
                h_tot, cells = keyed_local_grid_project(index_i, k_prng, name, val, d=self.d)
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
        """
        Embed continuous descriptors into DCT magnitudes with exact N(0, I_d) preservation:
          g_wm = sqrt(1 - gamma(r)^2) * g0 + gamma(r) * sum_k sqrt(alpha_k) * G_i^(k) v^(k).
        """
        sig = np.asarray(sigma_written, dtype=np.float64).reshape(-1)
        g0 = keyed_pilot_gaussian(index_i, k_prng, d=self.d)
        h_sum, _, _ = self._superpose_descriptors(index_i, k_prng, descriptors, need_cell_projs=False)

        g_wm = self.pilot_scale_vec * g0 + self.gamma_vec * h_sum
        a0 = gauss_to_halfnorm(g0)
        a_wm = gauss_to_halfnorm(g_wm)

        w_ref = sig * a0
        w_wm = sig * a_wm
        diff = w_wm - w_ref
        energy_l2_sq = float(np.sum(diff * diff))
        norm_ref_sq = float(np.sum(w_ref * w_ref))
        cos_z = float(np.dot(w_ref, w_wm) / (math.sqrt(norm_ref_sq * float(np.sum(w_wm * w_wm))) + 1e-12))

        low_mask = self.radii < 24.0
        cos_low = float(
            np.dot(w_ref[low_mask], w_wm[low_mask])
            / (math.sqrt(float(np.sum(w_ref[low_mask] ** 2) * np.sum(w_wm[low_mask] ** 2))) + 1e-12)
        )

        z_ref = dct_to_latent(w_ref)
        z_wm = dct_to_latent(w_wm)
        ll_diff = haar_ll_2x2(z_wm) - haar_ll_2x2(z_ref)
        ll_leak_l2_sq = float(np.sum(ll_diff * ll_diff))
        ll_leak_frac = ll_leak_l2_sq / (energy_l2_sq + 1e-12)

        return {
            "z_ref": z_ref.astype(np.float32),
            "z_wm": z_wm.astype(np.float32),
            "g_wm": g_wm,
            "cos_z": cos_z,
            "cos_low_r24": cos_low,
            "energy_l2_sq": energy_l2_sq,
            "norm_ref_sq": norm_ref_sq,
            "ll_leak_l2_sq": ll_leak_l2_sq,
            "ll_leak_frac": ll_leak_frac,
            "fallback": False,
        }

    def observe(
        self,
        z_hat_4x64x64: np.ndarray,
        index_hat: int,
        sigma_hat: np.ndarray,
        k_prng: bytes,
        query_descriptors: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Blind pilot-calibrated Bussgang readout:
          1. Computes unsigned magnitude rank-Gaussian pilot z-scores (all + per-band + Z2_abs)
             for ScrubMag / Shell-Scrub / Reflect05 forensic tamper detection.
          2. Computes signed band-wise interference-cancelled residuals r_hat_b and optimal
             inverse-variance Wiener weights across active frequency bands.
          3. Recovers unbiased continuous cosine estimates rho_hat_k, per-image analytical
             standard errors se_k, Z-statistics, and (when local_grid is present) a 4x4 tamper map.
        """
        w_hat = latent_to_dct(z_hat_4x64x64)
        sig = np.asarray(sigma_hat, dtype=np.float64).reshape(-1)
        g0 = keyed_pilot_gaussian(index_hat, k_prng, d=self.d)

        # 1. Unsigned rank-Gaussian pilot diagnostics (immune to sign-error ScrubMag side-channel)
        g_abs_all = rank_gaussianize(np.abs(w_hat))
        g0_norm_all = float(np.linalg.norm(g0))
        z_abs_all = float(np.dot(g_abs_all, g0) / (g0_norm_all + 1e-12))

        g_abs_sq = g_abs_all * g_abs_all - 1.0
        g0_sq = g0 * g0 - 1.0
        z2_abs_all = float(
            math.sqrt(self.d)
            * np.dot(g_abs_sq, g0_sq)
            / (math.sqrt(float(np.sum(g_abs_sq ** 2) * np.sum(g0_sq ** 2))) + 1e-12)
        )

        # Shell (r >= 24) unsigned pilot for Shell-Scrub detection
        shell_mask = self.radii >= 24.0
        g_abs_shell = rank_gaussianize(np.abs(w_hat[shell_mask]))
        g0_shell = g0[shell_mask]
        z_abs_shell = float(np.dot(g_abs_shell, g0_shell) / (float(np.linalg.norm(g0_shell)) + 1e-12))

        # 2. Signed band-wise pilot estimation & interference cancellation
        u_signed = sig * w_hat
        band_stats: Dict[str, Dict[str, float]] = {}
        active_band_records: List[Tuple[np.ndarray, float, float, float, float, int]] = []
        # Each record: (mask, gamma_b, c_est_b, resid_var_b, w_wiener_b, n_b) + resid vector stored separately
        band_resids: List[Tuple[np.ndarray, np.ndarray, float, float, float, int]] = []

        for bname, gamma_b, mask in self.band_masks:
            nb = int(np.sum(mask))
            g0_b = g0[mask]
            g0_b_sq = float(np.dot(g0_b, g0_b))
            g_abs_b = rank_gaussianize(np.abs(w_hat[mask]))
            z_abs_b = float(np.dot(g_abs_b, g0_b) / (math.sqrt(g0_b_sq) + 1e-12))

            u_b = u_signed[mask]
            u_b_std = float(np.std(u_b))
            u_b_norm = (u_b - float(np.mean(u_b))) / (u_b_std + 1e-12)
            z_sgn_b = float(np.dot(u_b_norm, g0_b) / (math.sqrt(g0_b_sq) + 1e-12))
            beta_b = float(np.dot(u_b_norm, g0_b) / (g0_b_sq + 1e-12))
            pilot_scale_b = math.sqrt(max(1.0 - gamma_b * gamma_b, 1e-12))
            c_est_b = max(beta_b / pilot_scale_b, 0.0)

            resid_b = u_b_norm - beta_b * g0_b
            v_b = max(float(np.mean(resid_b * resid_b)), 1e-4)

            band_stats[bname] = {
                "n": nb,
                "gamma": gamma_b,
                "z_abs": z_abs_b,
                "z_sgn": z_sgn_b,
                "c_est": c_est_b,
                "resid_var": v_b,
            }
            if gamma_b > 0.0 and z_sgn_b >= self.config.min_band_pilot_z_sgn and c_est_b > 1e-4:
                band_resids.append((mask, resid_b, gamma_b, c_est_b, v_b, nb))

        # 3. Project query descriptors and compute Wiener-optimal Bussgang cosine estimators
        h_sum, h_by_ch, cell_projs = self._superpose_descriptors(
            index_hat, k_prng, query_descriptors, need_cell_projs=("local_grid" in self.weights)
        )

        # Total Fisher information I_tot = sum_b n_b * (c_b * gamma_b)^2 / v_b
        info_total = sum(nb * (c_b * g_b) ** 2 / v_b for _, _, g_b, c_b, v_b, nb in band_resids)

        rho_hat: Dict[str, float] = {}
        se_hat: Dict[str, float] = {}
        z_bind: Dict[str, float] = {}

        if info_total <= 1e-6:
            for name in self.weights:
                rho_hat[name] = float("nan")
                se_hat[name] = float("inf")
                z_bind[name] = 0.0
            rho_pooled = float("nan")
            se_pooled = float("inf")
            z_pooled = 0.0
            local_heatmap: Optional[List[float]] = None
            local_se: float = float("inf")
        else:
            for name, alpha_k in self.weights.items():
                h_k = h_by_ch[name]
                num = 0.0
                for mask, resid_b, g_b, c_b, v_b, _ in band_resids:
                    num += (c_b * g_b / v_b) * float(np.dot(resid_b, h_k[mask]))
                rho_k = num / (math.sqrt(alpha_k) * info_total)
                se_k = 1.0 / math.sqrt(alpha_k * info_total)
                rho_hat[name] = float(rho_k)
                se_hat[name] = float(se_k)
                z_bind[name] = float(rho_k / se_k)

            # Pooled weighted cosine estimate across all K CDMA channels (using h_sum)
            num_pool = 0.0
            for mask, resid_b, g_b, c_b, v_b, _ in band_resids:
                num_pool += (c_b * g_b / v_b) * float(np.dot(resid_b, h_sum[mask]))
            rho_pooled = float(num_pool / info_total)
            se_pooled = float(1.0 / math.sqrt(info_total))
            z_pooled = float(rho_pooled / se_pooled)

            local_heatmap = None
            local_se = float("inf")
            if cell_projs is not None and "local_grid" in self.weights:
                n_cells = len(cell_projs)
                alpha_cell = self.weights["local_grid"] / float(n_cells)
                local_se = float(1.0 / math.sqrt(alpha_cell * info_total))
                local_heatmap = []
                for hc in cell_projs:
                    nc = 0.0
                    for mask, resid_b, g_b, c_b, v_b, _ in band_resids:
                        nc += (c_b * g_b / v_b) * float(np.dot(resid_b, hc[mask]))
                    local_heatmap.append(float(nc / (math.sqrt(alpha_cell) * info_total)))

        return {
            "Z_abs_all": z_abs_all,
            "Z2_abs_all": z2_abs_all,
            "Z_abs_shell": z_abs_shell,
            "info_total": float(info_total),
            "bands": band_stats,
            "rho_hat": rho_hat,
            "se_hat": se_hat,
            "z_bind": z_bind,
            "rho_pooled": rho_pooled,
            "se_pooled": se_pooled,
            "z_pooled": z_pooled,
            "local_heatmap": local_heatmap,
            "local_cell_se": local_se,
        }
