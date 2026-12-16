"""
Unified 100% Blind 4-State Verifier for PilotBind:
  - Watermarked   : sign detected, pilot intact, and all required channel estimates pass acceptance
  - Forged        : sign detected, AND (pilot tamper veto OR high-confidence content mismatch)
  - Unverified    : sign detected, pilot intact, but high channel noise (wide CI) spans ambiguity band
  - Unwatermarked : sign layer not detected

Separates global forgery verdict from localized 4x4 tamper heatmap diagnostics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .carrier import BlindGSPP, latent_to_dct
from .channel import PilotBindChannel


@dataclass(frozen=True)
class PilotBindThresholds:
    """
    Frozen operating thresholds calibrated strictly on disjoint calibration data.
    For each channel k, `accept_min[k]` is the minimum cosine estimate for acceptance,
    and `forge_max[k]` is the upper bound below which a high-confidence mismatch triggers Forged.
    When `rho_hat[k] < accept_min[k]`:
      - If upper CI bound `rho_hat[k] + z_alpha * se_hat[k] < forge_max[k]` -> Forged (high confidence!)
      - Else -> Unverified (noisy/heavily degraded genuine image -> avoids false forgery accusation!)
    """

    pooled_accept: float = 0.45
    pooled_forge: float = 0.45
    channel_accept: Dict[str, float] = field(default_factory=dict)
    channel_forge: Dict[str, float] = field(default_factory=dict)
    veto_z_abs_all: float = 5.0
    veto_z_abs_shell: float = 3.5
    use_shell_veto: bool = True
    ci_z_alpha: float = 1.96


def decide_pilotbind_verdict(
    obs: Dict[str, Any],
    th: PilotBindThresholds,
) -> Dict[str, Any]:
    """
    Four-state decision rule with pilot-calibrated confidence intervals.
    """
    # 1. Pilot tamper veto (catches ScrubMag, Reflect05, and optionally Shell-Scrub)
    pilot_all_tampered = bool(obs["Z_abs_all"] < th.veto_z_abs_all)
    # Note: Shell-scrub check only flags Forged when shell pilot collapses below threshold
    # while core is intact AND channel info is insufficient or shell is scrubbed.
    pilot_shell_tampered = bool(th.use_shell_veto and obs["Z_abs_shell"] < th.veto_z_abs_shell)
    if pilot_all_tampered:
        return {"verdict": "Forged", "reason": "pilot_all_veto", "pilot_tampered": True}
    if pilot_shell_tampered and obs["bands"].get("core_r0_12", {}).get("z_abs", 0.0) >= 4.0:
        # Distinguish clean shell scrub from blur: if midhigh band also collapsed to ~0 while core is huge
        z_mh = obs["bands"].get("midhigh_r24_40", {}).get("z_abs", 0.0)
        z_hi = obs["bands"].get("high_r40_inf", {}).get("z_abs", 0.0)
        if z_mh < 3.0 and z_hi < 3.0:
            return {"verdict": "Forged", "reason": "pilot_shell_veto", "pilot_tampered": True}

    # 2. Insufficient pilot SNR across all active bands -> Unverified (never accuse blindly!)
    if not math.isfinite(obs["rho_pooled"]) or not math.isfinite(obs["se_pooled"]):
        return {"verdict": "Unverified", "reason": "low_channel_info", "pilot_tampered": False}

    # 3. Conjunctive per-channel + pooled evaluation with CI-aware Forged vs Unverified split
    failed_channels: List[str] = []
    confident_forged_channels: List[str] = []

    if obs["rho_pooled"] < th.pooled_accept:
        failed_channels.append("pooled")
        if obs["rho_pooled"] + th.ci_z_alpha * obs["se_pooled"] < th.pooled_forge:
            confident_forged_channels.append("pooled")

    for ch_name, acc_th in th.channel_accept.items():
        val = obs["rho_hat"].get(ch_name, float("nan"))
        se = obs["se_hat"].get(ch_name, float("inf"))
        fg_th = th.channel_forge.get(ch_name, acc_th)
        if not math.isfinite(val) or val < acc_th:
            failed_channels.append(ch_name)
            if math.isfinite(val) and math.isfinite(se) and (val + th.ci_z_alpha * se < fg_th):
                confident_forged_channels.append(ch_name)

    if not failed_channels:
        return {"verdict": "Watermarked", "reason": "all_channels_passed", "pilot_tampered": False}
    if confident_forged_channels:
        return {
            "verdict": "Forged",
            "reason": f"confident_mismatch:{','.join(confident_forged_channels)}",
            "pilot_tampered": False,
        }
    return {
        "verdict": "Unverified",
        "reason": f"ambiguous_ci:{','.join(failed_channels)}",
        "pilot_tampered": False,
    }


def verify_pilotbind_blind(
    z_hat_4x64x64: np.ndarray,
    gspp: BlindGSPP,
    channel: PilotBindChannel,
    query_descriptors: Dict[str, np.ndarray],
    thresholds: Optional[PilotBindThresholds] = None,
) -> Dict[str, Any]:
    """End-to-end 100% blind verification for a single inverted latent + query descriptors."""
    z_arr = np.asarray(z_hat_4x64x64, dtype=np.float64)
    if z_arr.size != channel.d or not np.all(np.isfinite(z_arr)):
        return {
            "sign_detected": False,
            "invalid_input": True,
            "verdict": "Unwatermarked",
            "reason": "invalid_latent",
            "index_hat": None,
        }

    w_hat = latent_to_dct(z_arr)
    gdec = gspp.decode_blind(w_hat)
    if not gdec["detected"]:
        return {
            "sign_detected": False,
            "invalid_input": False,
            "verdict": "Unwatermarked",
            "reason": "sign_not_detected",
            "index_hat": None,
            "gs_raw_match": int(gdec["gs_raw_match"]),
            "gs_maj_match": int(gdec["gs_maj_match"]),
        }

    ih = int(gdec["index_hat"])
    obs = channel.observe(z_arr, ih, gdec["sigma_hat"], gspp.k_prng, query_descriptors)
    out = {
        "sign_detected": True,
        "invalid_input": False,
        "index_hat": ih,
        "gs_raw_match": int(gdec["gs_raw_match"]),
        "gs_maj_match": int(gdec["gs_maj_match"]),
        **obs,
    }
    if thresholds is not None:
        dec = decide_pilotbind_verdict(obs, thresholds)
        out.update(dec)
    return out
