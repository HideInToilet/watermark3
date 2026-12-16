"""
Clean baseline implementations for exact head-to-head comparison inside watermark3:
  - Tripwire-WM Appendix D (full-coordinate quantile reflection + Polar CRC-24C + DINOv2/SemBind-128 weighted LLR)
  - DCT-128 from watermark2 (r >= 24 tail-sparse quantile reflection + Polar CRC-24C + SSCD S_asym + Z1 veto)
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .carrier import BlindGSPP, dct_radial_grid, dct_to_latent, haar_ll_2x2, latent_to_dct
from .channel import halfnorm_cdf, halfnorm_ppf

CRC24C_POLY = 0x1B2B117


def crc24c_bits(msg_bits: np.ndarray) -> np.ndarray:
    reg = 0xFFFFFF
    for b in msg_bits.astype(np.uint8):
        top = (reg >> 23) & 1
        reg = ((reg << 1) & 0xFFFFFF) | int(b)
        if top:
            reg ^= CRC24C_POLY & 0xFFFFFF
    for _ in range(24):
        top = (reg >> 23) & 1
        reg = (reg << 1) & 0xFFFFFF
        if top:
            reg ^= CRC24C_POLY & 0xFFFFFF
    return np.array([(reg >> (23 - i)) & 1 for i in range(24)], dtype=np.uint8)


def crc24c_check(bits_with_crc: np.ndarray) -> bool:
    h_len = len(bits_with_crc) - 24
    return bool(np.array_equal(crc24c_bits(bits_with_crc[:h_len]), bits_with_crc[h_len:]))


def _phi(x: float) -> float:
    if x < 10.0:
        return math.exp(-0.4527 * (x ** 0.86) + 0.0218)
    return math.sqrt(math.pi / x) * math.exp(-x / 4.0) * (1.0 - 10.0 / (7.0 * x))


def _phi_inv(y: float) -> float:
    if y >= 1.0 - 1e-15:
        return 0.0
    if y <= 1e-300:
        return 1000.0
    lo, hi = 0.0, 200.0
    while _phi(hi) > y and hi < 1e6:
        hi *= 2.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if _phi(mid) > y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def polar_info_set_ga(N: int, K: int, design_llr: float = 0.5) -> np.ndarray:
    n = int(round(math.log2(N)))
    means = [float(design_llr)]
    for _ in range(n):
        nxt = []
        for m in means:
            p = _phi(m)
            nxt.append(_phi_inv(1.0 - (1.0 - p) * (1.0 - p)))
            nxt.append(2.0 * m)
        means = nxt
    top_idx = np.argsort(np.array(means, dtype=np.float64), kind="mergesort")[-K:]
    is_info = np.zeros(N, dtype=bool)
    is_info[top_idx] = True
    return is_info


def polar_encode_recursive(u: np.ndarray) -> np.ndarray:
    N = len(u)
    x = u.astype(np.uint8).copy()
    step = 1
    while step < N:
        xv = x.reshape(-1, 2, step)
        xv[:, 0, :] ^= xv[:, 1, :]
        step *= 2
    return x


class FastSCLPolarCodec:
    def __init__(self, N: int, msg_bits: int, crc_bits: int = 24, design_llr: float = 0.5, list_size: int = 8):
        self.N = N
        self.msg_bits = msg_bits
        self.crc_bits = crc_bits
        self.K = msg_bits + crc_bits
        self.list_size = list_size
        self.is_info = polar_info_set_ga(N, self.K, design_llr=design_llr)
        self.info_idx = np.flatnonzero(self.is_info)
        self._node_info: Dict[Tuple[int, int], str] = {}
        self._precompute_tree(0, N)

    def _precompute_tree(self, lo: int, hi: int) -> None:
        sub = self.is_info[lo:hi]
        cnt = int(sub.sum())
        if cnt == 0:
            self._node_info[(lo, hi)] = "R0"
        elif hi - lo > 1 and cnt == 1 and bool(sub[-1]):
            self._node_info[(lo, hi)] = "REP"
        elif hi - lo == 1:
            self._node_info[(lo, hi)] = "LEAF_INFO"
        else:
            self._node_info[(lo, hi)] = "SPLIT"
            mid = (lo + hi) // 2
            self._precompute_tree(lo, mid)
            self._precompute_tree(mid, hi)

    def encode(self, h_bits: np.ndarray) -> np.ndarray:
        h = np.asarray(h_bits, dtype=np.uint8).ravel()
        payload = np.concatenate([h, crc24c_bits(h)]) if self.crc_bits == 24 else h
        u = np.zeros(self.N, dtype=np.uint8)
        u[self.info_idx] = payload
        return polar_encode_recursive(u)

    @staticmethod
    def _boxplus(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        min_ab = np.minimum(np.abs(a), np.abs(b))
        sgn = np.where((a >= 0) == (b >= 0), 1.0, -1.0)
        corr = np.log1p(np.exp(-np.minimum(np.abs(a + b), 30.0))) - np.log1p(np.exp(-np.minimum(np.abs(a - b), 30.0)))
        return sgn * min_ab + corr

    def decode(self, llr: np.ndarray, list_size: Optional[int] = None):
        L_max = self.list_size if list_size is None else list_size
        llr_in = np.asarray(llr, dtype=np.float64).reshape(1, self.N)
        pm = np.zeros(1, dtype=np.float64)
        info_hist = np.zeros((1, self.K), dtype=np.uint8)
        info_pos = [0]

        def rec(cur_llr, cur_pm, cur_hist, lo, hi):
            ntype = self._node_info[(lo, hi)]
            m = hi - lo
            cur_L = cur_llr.shape[0]
            if ntype == "R0":
                pen = np.sum(np.logaddexp(0.0, -cur_llr), axis=1)
                return np.zeros((cur_L, m), dtype=np.uint8), cur_pm + pen, cur_hist, np.arange(cur_L, dtype=np.int32)
            if ntype in ("REP", "LEAF_INFO"):
                pen0 = np.sum(np.logaddexp(0.0, -cur_llr), axis=1)
                pen1 = np.sum(np.logaddexp(0.0, cur_llr), axis=1)
                all_pm = np.concatenate([cur_pm + pen0, cur_pm + pen1])
                all_par = np.concatenate([np.arange(cur_L, dtype=np.int32), np.arange(cur_L, dtype=np.int32)])
                all_bit = np.concatenate([np.zeros(cur_L, dtype=np.uint8), np.ones(cur_L, dtype=np.uint8)])
                if len(all_pm) > L_max:
                    keep = np.argpartition(all_pm, L_max)[:L_max]
                    keep = keep[np.argsort(all_pm[keep])]
                else:
                    keep = np.argsort(all_pm)
                parents = all_par[keep]
                bits = all_bit[keep]
                nh = cur_hist[parents].copy()
                nh[:, info_pos[0]] = bits
                info_pos[0] += 1
                return np.broadcast_to(bits[:, None], (len(keep), m)).copy(), all_pm[keep], nh, parents
            mid = (lo + hi) // 2
            half = m // 2
            a, b = cur_llr[:, :half], cur_llr[:, half:]
            sl, pml, hl, al = rec(self._boxplus(a, b), cur_pm, cur_hist, lo, mid)
            a_l, b_l = a[al], b[al]
            sr, pmr, hr, ar = rec(b_l + np.where(sl == 0, a_l, -a_l), pml, hl, mid, hi)
            slr = sl[ar]
            return np.concatenate([slr ^ sr, sr], axis=1), pmr, hr, al[ar]

        _, final_pm, final_hist, _ = rec(llr_in, pm, info_hist, 0, self.N)
        for idx in np.argsort(final_pm):
            cand = final_hist[idx]
            if self.crc_bits == 24:
                if crc24c_check(cand):
                    return cand[: self.msg_bits].copy(), float(final_pm[idx])
            else:
                return cand[: self.msg_bits].copy(), float(final_pm[idx])
        return None, None


def quantile_flip(a: np.ndarray) -> np.ndarray:
    return halfnorm_ppf(1.0 - halfnorm_cdf(a))


def baseline_mag_streams(index_i: int, k_prng: bytes, d: int = 16384):
    seed_in = k_prng + b"|idx|" + int(index_i).to_bytes(4, "big")
    u_raw = hashlib.shake_256(seed_in + b"|mag").digest(d * 8)
    u = (np.frombuffer(u_raw, dtype=np.uint64).astype(np.float64) + 0.5) / (2.0 ** 64)
    mag_ref = halfnorm_ppf(u)
    pi = (np.frombuffer(hashlib.shake_256(seed_in + b"|otp").digest(d), dtype=np.uint8) & 1).astype(np.uint8)
    perm_seed = int.from_bytes(hashlib.shake_256(seed_in + b"|perm").digest(8), "big")
    perm = np.random.default_rng(perm_seed).permutation(d)
    return mag_ref, pi, perm


def tail_flip_threshold(frac: float) -> float:
    q = 0.5 * frac
    return float(halfnorm_ppf(np.array([1.0 - q]))[0] - halfnorm_ppf(np.array([q]))[0])


def score_sscd_asym(h_dec_u8: np.ndarray, query_emb: np.ndarray, Q: np.ndarray) -> float:
    e = np.asarray(query_emb, dtype=np.float64).reshape(-1)
    en = float(np.linalg.norm(e))
    if en <= 1e-12:
        return float("-inf")
    proj = (e / en) @ Q
    pn = float(np.linalg.norm(proj))
    if pn <= 1e-12:
        return float("-inf")
    h_pm = 2.0 * np.asarray(h_dec_u8, dtype=np.float64).reshape(-1) - 1.0
    return float(np.dot(h_pm, proj) / (math.sqrt(float(len(h_pm))) * pn))


def score_tripwire_llr(h_dec_u8: np.ndarray, h_query_u8: np.ndarray, p_j: np.ndarray) -> float:
    eq = np.asarray(h_dec_u8, dtype=np.uint8).ravel() == np.asarray(h_query_u8, dtype=np.uint8).ravel()
    pj = np.asarray(p_j, dtype=np.float64).ravel()
    return float(np.sum(np.where(eq, np.log(2.0 * (1.0 - pj)), np.log(2.0 * pj))))


class PolarMagnitudeBaseline:
    """Implements both Tripwire-WM Appendix D (full spatial) and DCT-128 (r >= 24 tail-sparse)."""

    def __init__(self, kind: str):
        assert kind in ("tripwire_appD", "dct_128")
        self.kind = kind
        self.is_dct = kind == "dct_128"
        self.M = 2048 if self.is_dct else 16384
        self.msg_bits = 128
        self.tail_tau = tail_flip_threshold(0.35) if self.is_dct else 0.0
        self.r_min = 24.0 if self.is_dct else 0.0
        self.codec = FastSCLPolarCodec(N=self.M, msg_bits=self.msg_bits, crc_bits=24, list_size=8)
        self.radii = dct_radial_grid() if self.is_dct else None

    def _select(self, mag_ref: np.ndarray, perm: np.ndarray) -> Tuple[np.ndarray, bool]:
        if not self.is_dct:
            return np.arange(len(mag_ref), dtype=np.int64), False
        shell_mask = self.radii >= self.r_min
        shell_perm = perm[shell_mask[perm]]
        gaps = np.abs(mag_ref - quantile_flip(mag_ref))
        elig = shell_perm[gaps[shell_perm] >= self.tail_tau]
        if len(elig) < self.M:
            return np.array([], dtype=np.int64), True
        return elig[: self.M], False

    def make_draft_latent(self, index_i: int, k_prng: bytes, sigma_written: np.ndarray) -> np.ndarray:
        mag_ref, _, _ = baseline_mag_streams(index_i, k_prng)
        w = np.asarray(sigma_written, dtype=np.float64) * mag_ref
        return (dct_to_latent(w) if self.is_dct else w.reshape(4, 64, 64)).astype(np.float32)

    def embed(self, index_i: int, k_prng: bytes, sigma_written: np.ndarray, h_bits: np.ndarray) -> Dict[str, Any]:
        mag_ref, pi, perm = baseline_mag_streams(index_i, k_prng)
        act, fallback = self._select(mag_ref, perm)
        mag_out = mag_ref.copy()
        if not fallback:
            cw = self.codec.encode(h_bits)
            bits = cw ^ pi[act]
            g = mag_ref[act]
            mag_out[act] = np.where(bits == 0, g, quantile_flip(g))
        sig = np.asarray(sigma_written, dtype=np.float64)
        w_ref = sig * mag_ref
        w_wm = sig * mag_out
        diff = w_wm - w_ref
        energy = float(np.sum(diff * diff))
        cos_z = float(np.dot(w_ref, w_wm) / (math.sqrt(float(np.sum(w_ref ** 2) * np.sum(w_wm ** 2))) + 1e-12))
        z_ref = dct_to_latent(w_ref) if self.is_dct else w_ref.reshape(4, 64, 64)
        z_wm = dct_to_latent(w_wm) if self.is_dct else w_wm.reshape(4, 64, 64)
        ll_diff = haar_ll_2x2(z_wm) - haar_ll_2x2(z_ref)
        return {
            "z_ref": z_ref.astype(np.float32),
            "z_wm": z_wm.astype(np.float32),
            "cos_z": cos_z,
            "energy_l2_sq": energy,
            "ll_leak_frac": float(np.sum(ll_diff * ll_diff)) / (energy + 1e-12),
            "fallback": fallback,
        }

    def verify_blind(
        self,
        z_hat_4x64x64: np.ndarray,
        gspp: BlindGSPP,
        *,
        query_emb: Optional[np.ndarray] = None,
        query_bits: Optional[np.ndarray] = None,
        Q128: Optional[np.ndarray] = None,
        p_j: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        z_arr = np.asarray(z_hat_4x64x64, dtype=np.float64)
        w_hat = latent_to_dct(z_arr) if self.is_dct else z_arr.reshape(-1)
        gdec = gspp.decode_blind(w_hat)
        if not gdec["detected"]:
            return {"sign_detected": False, "ecc_decoded": False, "score": float("-inf"), "verdict": "Unwatermarked"}

        ih, sig = int(gdec["index_hat"]), gdec["sigma_hat"]
        mag_ref, pi, perm = baseline_mag_streams(ih, gspp.k_prng)
        act, fallback = self._select(mag_ref, perm)
        u = sig * w_hat

        a_bar = mag_ref.copy()
        spread_sq = np.zeros(len(mag_ref), dtype=np.float64)
        active_mask = np.zeros(len(mag_ref), dtype=bool)
        if not fallback:
            active_mask[act] = True
            gf = quantile_flip(mag_ref[act])
            a_bar[act] = 0.5 * (mag_ref[act] + gf)
            spread_sq[act] = (0.5 * (mag_ref[act] - gf)) ** 2

        alpha_hat = float(np.clip(np.sum(u * a_bar) / (np.sum(a_bar * a_bar) + 1e-12), 0.3, 3.0))
        resid = u - alpha_hat * a_bar
        nu2 = max(float(np.mean(resid * resid) - np.mean((alpha_hat * alpha_hat) * spread_sq)), 1e-4)

        # Reference check: T_orig for full-slot Tripwire, Z1_all and Z1_shell for DCT-128
        uc, ac = u - np.mean(u), a_bar - np.mean(a_bar)
        t_orig = math.sqrt(len(u)) * float(np.dot(uc, ac) / (math.sqrt(float(np.sum(uc ** 2) * np.sum(ac ** 2))) + 1e-12))

        z1_all = t_orig
        z1_shell = t_orig
        untouched = ~active_mask
        if int(np.sum(untouched)) >= 512:
            def _z1(mask_idx):
                ord_ref = perm[mask_idx[perm]]
                n_sc = min(2048, len(ord_ref) // 4)
                r_sc, r_st = ord_ref[:n_sc], ord_ref[n_sc:]
                amed = float(np.clip(np.median(np.abs(w_hat[r_sc])) / 0.67448975, 0.25, 3.5))
                u_c = 2.0 * halfnorm_cdf(mag_ref[r_st]) - 1.0
                v_c = 2.0 * halfnorm_cdf(np.abs(w_hat[r_st]) / amed) - 1.0
                u0, v0 = u_c - np.mean(u_c), v_c - np.mean(v_c)
                return math.sqrt(len(r_st)) * float(np.dot(u0, v0) / (math.sqrt(float(np.sum(u0 ** 2) * np.sum(v0 ** 2))) + 1e-12))
            z1_all = _z1(untouched)
            if self.is_dct:
                z1_shell = _z1(untouched & (self.radii >= self.r_min))

        if fallback:
            return {
                "sign_detected": True, "ecc_decoded": False, "score": float("-inf"),
                "T_orig": t_orig, "Z1_all": z1_all, "Z1_shell": z1_shell, "verdict": "Unverified",
            }

        g = mag_ref[act]
        gf = quantile_flip(g)
        raw_llr = ((u[act] - alpha_hat * gf) ** 2 - (u[act] - alpha_hat * g) ** 2) / (2.0 * nu2)
        llrs = np.where(pi[act] == 0, 1.0, -1.0) * raw_llr
        h_dec, _ = self.codec.decode(llrs)

        veto = (z1_all < 5.0) if self.is_dct else False
        ref_tampered = (z1_all < 5.0) if self.is_dct else (t_orig < 2.0)

        score = float("-inf")
        if h_dec is not None:
            if self.is_dct:
                assert query_emb is not None and Q128 is not None
                score = score_sscd_asym(h_dec, query_emb, Q128)
            else:
                assert query_bits is not None and p_j is not None
                score = score_tripwire_llr(h_dec, query_bits, p_j)

        verdict = None
        if threshold is not None:
            if veto:
                verdict = "Forged"
            elif h_dec is None:
                verdict = "Forged" if ref_tampered else "Unverified"
            else:
                verdict = "Watermarked" if score >= threshold else "Forged"

        return {
            "sign_detected": True,
            "index_hat": ih,
            "ecc_decoded": h_dec is not None,
            "score": score,
            "score_eff": score if (h_dec is not None and not veto) else float("-inf"),
            "T_orig": t_orig,
            "Z1_all": z1_all,
            "Z1_shell": z1_shell,
            "verdict": verdict,
        }
