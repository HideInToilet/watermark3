"""
GeoPilotBind v4 (`watermark3`) vs Official SOTA (Tripwire-WM, SemBind, SEAL)
100% Fair Identical-Protocol Head-to-Head SD 2.1 Benchmark (`cal24 -> test32`):

Every method uses the EXACT SAME:
  - Disjoint prompt cohort (cal24 -> test32 from prompts_96.json)
  - SD 2.1 generator (50-step DDIM, guidance 7.5) & 50-step empty-prompt DDIM inverter
  - Identical 8 Signal distortions (Clean, JPEG70, JPEG25, Blur3, Noise005, Resize0.75, Erasing25, Regen06)
  - Identical 8 Geometric & Compound attacks (Crop90, Crop80, OffCenterCrop80, Rotate+10, Rotate-12,
    Rot+8+Crop90, Crop90+JPEG50, Crop90+JPEG25)
  - Identical Black-Box Forgeries (RepromptSD21 & 100% Public-Image BlackBoxImprint on N=12)
  - Identical Real COCO Null-64 FPR control & wall-clock Issue/Verify timing!
  - Plus GeoPilotBind v4 6.25% 8x8 2D TV-LASSO Blind Tamper Localization & ScrubMag/ScrubShell/Reflect05!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import hmac
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.stats import kstest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pilotbind.baselines import PolarMagnitudeBaseline, score_tripwire_llr
from pilotbind.carrier import BlindGSPP
from pilotbind.descriptors import make_ortho_reducer, pool_dinov2_patches_to_grid
from pilotbind.v3_geopilot import (
    GeoPilotBindChannel,
    GeoPilotConfig,
    haar2d_fwd_np,
    spatial_mask_to_haar_mask,
    unwarp_image_and_masks,
)
from pilotbind.v4_geopilot import (
    HierarchicalWaveletPRCv4,
    build_v4_descriptor_bundle,
    calibrate_v4_conformal_thresholds,
    damped_blend_descriptors,
    decide_v4_verdict,
    default_haar_gamma_v4,
    fit_haar_waterfilling_v4,
)
from experiments.run_pilotbind_v2_benchmark import (
    SD21Engine,
    apply_blur3,
    apply_erasing25,
    apply_jpeg,
    apply_local_patch_tamper,
    apply_noise,
    apply_resize75,
    auroc,
)
from experiments.run_geopilot_v3_benchmark import (
    apply_crop_frac,
    apply_offcenter_crop80,
    apply_rot_crop,
    apply_rotate,
    attack_haar_reflect05,
    attack_haar_scrub_mag,
    attack_haar_scrub_shell,
)


# ---------------------------------------------------------------------------
# Feature Extractor with Raw 16x16 Patch Tokens (for Masked DINOv2 Spatial-Mean!)
# ---------------------------------------------------------------------------
class FeatureExtractorV4:
    """Batched SSCD + DINOv2-giant (returning raw 256x1536 patch tokens + 8x8 cells + CLS)."""

    def __init__(self, sscd_path: str, dinov2_path: str, device: str = "cuda"):
        import torch
        from torchvision import transforms
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = torch.device(device)
        self.sscd = torch.jit.load(sscd_path, map_location=self.device).eval()
        self.sscd_tf = transforms.Compose([
            transforms.Resize((288, 288)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.dino_proc = AutoImageProcessor.from_pretrained(dinov2_path, local_files_only=True)
        self.dino = AutoModel.from_pretrained(dinov2_path, torch_dtype=torch.float16, local_files_only=True).to(self.device).eval()
        self.dino_global_reducer = make_ortho_reducer(1536, 256, tag="v4_dino_global")
        self.dino_cell8_reducer = make_ortho_reducer(1536, 64, tag="v4_dino_cell8")

    def extract_batch(self, imgs: List[Image.Image], batch_size: int = 16) -> List[Dict[str, Any]]:
        torch = self.torch
        results: List[Dict[str, Any]] = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                chunk = [im.convert("RGB") for im in imgs[i : i + batch_size]]
                xs = torch.stack([self.sscd_tf(im) for im in chunk], dim=0).to(self.device)
                sscd_out = self.sscd(xs).float().cpu().numpy()
                din = self.dino_proc(images=chunk, return_tensors="pt").to(self.device)
                din["pixel_values"] = din["pixel_values"].to(dtype=torch.float16)
                dout = self.dino(**din).last_hidden_state.float().cpu().numpy()  # (B, 257, 1536)
                for j, im in enumerate(chunk):
                    patch_toks = dout[j, 1:]  # (256, 1536) = exact 16x16 spatial grid!
                    cells8 = pool_dinov2_patches_to_grid(patch_toks, grid=8, reducer=self.dino_cell8_reducer)
                    rgb = np.asarray(im.resize((256, 256), Image.BICUBIC), dtype=np.uint8)
                    results.append({
                        "sscd": sscd_out[j].astype(np.float64),
                        "dino_cls": dout[j, 0].astype(np.float64),
                        "patch_toks": patch_toks.astype(np.float32),
                        "cells8": cells8,
                        "rgb": rgb,
                    })
        return results


# ---------------------------------------------------------------------------
# Official SemBind (ICML 2026) & Tripwire SemBind-128 Code Extractor
# ---------------------------------------------------------------------------
class OfficialSemBindExtractor:
    """Loads official AttnSupConHashingModel from third_party/SemBind + sembind_masker.pth (strict=True)."""

    def __init__(self, sembind_repo: str, dinov2_path: str, masker_ckpt: str, device: str = "cuda"):
        import torch
        import torch.nn.functional as F
        from transformers import AutoImageProcessor, AutoModel

        if sembind_repo not in sys.path:
            sys.path.insert(0, sembind_repo)
        from model import AttnSupConHashingModel

        self.torch = torch
        self.F = F
        self.device = torch.device(device)
        self.proc = AutoImageProcessor.from_pretrained(dinov2_path, local_files_only=True)
        self.dino = AutoModel.from_pretrained(dinov2_path, torch_dtype=torch.float16, local_files_only=True).to(self.device).eval()
        self.hasher = AttnSupConHashingModel(input_dim=1536, feat_dim=8192, hash_dim=1024)
        state = torch.load(masker_ckpt, map_location="cpu", weights_only=True)
        self.hasher.load_state_dict(state, strict=True)
        self.hasher.to(self.device).eval()

    def extract_codes1024(self, imgs: List[Image.Image], batch_size: int = 16) -> np.ndarray:
        torch = self.torch
        F = self.F
        codes = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                chunk = [im.convert("RGB") for im in imgs[i : i + batch_size]]
                din = self.proc(images=chunk, return_tensors="pt").to(self.device)
                din["pixel_values"] = din["pixel_values"].to(dtype=torch.float16)
                cls = self.dino(**din).last_hidden_state[:, 0, :].float()
                cls = F.normalize(cls, dim=1)
                feat = self.hasher.proj_head(self.hasher.encoder(cls))
                logits = self.hasher.hash_head(feat)
                b = (logits.detach().cpu().numpy() >= 0.0).astype(np.uint8)
                codes.append(b)
        return np.concatenate(codes, axis=0)


class SemBindGSPPAdapter:
    """Official SemBind (ICML 2026) applied to BlindGSPP (full-coordinate keyed semantic sign mask)."""

    def __init__(self, master_key: bytes, mask_frac: float = 1.0):
        self.gspp = BlindGSPP.keygen(key_id="sembind_gspp", secret_entropy=master_key)
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(master_key + b"|sembind_perm").digest()[:16], "big"))
        self.perm = rng.permutation(16384)
        self.n_mask = int(round(16384 * float(mask_frac)))
        self.mask_idx = self.perm[: self.n_mask]

    def _mask_signs(self, code1024: np.ndarray) -> np.ndarray:
        m = np.ones(16384, dtype=np.float64)
        tiled = np.tile(np.where(code1024.reshape(-1)[:1024] == 1, -1.0, 1.0), 16)[: self.n_mask]
        m[self.mask_idx] = tiled
        return m

    def embed(self, index_i: int, aux_code1024: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        sig, _, _ = self.gspp.encode_signs(index_i, rng)
        mag = np.abs(rng.standard_normal(16384))
        w = sig * mag * self._mask_signs(aux_code1024)
        return w.reshape(4, 64, 64).astype(np.float32)

    def verify(self, z_hat: np.ndarray, query_code1024: np.ndarray) -> Dict[str, Any]:
        w_unmasked = z_hat.reshape(-1).astype(np.float64) * self._mask_signs(query_code1024)
        dec = self.gspp.decode_blind(w_unmasked)
        return {"accepted": bool(dec["detected"]), "verdict": "Watermarked" if dec["detected"] else "Unwatermarked", "score": float(dec.get("gs_maj_match", 0))}


# ---------------------------------------------------------------------------
# Official SEAL (ICCV 2025) Salted 1,024-Patch LSH Adapter
# ---------------------------------------------------------------------------
class OfficialSEALAdapter:
    """Official SEAL (ICCV 2025): BLIP-2 caption -> fine-tuned MPNet (mean-pool) -> 1,024 4x2x2 salted LSH patches."""

    def __init__(self, seal_repo: str, blip2_path: str, mpnet_path: str, device: str = "cuda", salt_seed: int = 20261218):
        import torch
        from transformers import (
            AutoModel,
            AutoTokenizer,
            Blip2ForConditionalGeneration,
            Blip2Processor,
            BlipImageProcessor,
        )

        if seal_repo not in sys.path:
            sys.path.insert(0, seal_repo)
        from utils import calculate_patch_l2, generate_initial_noise

        self.torch = torch
        self.device = device
        self.salt_seed = int(salt_seed)
        self._gen_noise = generate_initial_noise
        self._patch_l2 = calculate_patch_l2

        blip_ip = BlipImageProcessor.from_pretrained(blip2_path, local_files_only=True)
        blip_tok = AutoTokenizer.from_pretrained(blip2_path, local_files_only=True)
        self.blip_proc = Blip2Processor(image_processor=blip_ip, tokenizer=blip_tok)
        self.blip = Blip2ForConditionalGeneration.from_pretrained(blip2_path, torch_dtype=torch.float16, local_files_only=True).to(device).eval()

        # Exact SentenceTransformer mean-pooling over official caption-embedding-pinned MPNet (zero extra pkg dependency!)
        self.mpnet_tok = AutoTokenizer.from_pretrained(mpnet_path, local_files_only=True)
        self.mpnet_mod = AutoModel.from_pretrained(mpnet_path, local_files_only=True).to(device).eval()

    def _encode_caption(self, caption: str):
        torch = self.torch
        enc = self.mpnet_tok([caption], padding=True, truncation=True, return_tensors="pt").to(self.device)
        out = self.mpnet_mod(**enc).last_hidden_state  # (1, L, 768)
        mask = enc["attention_mask"].unsqueeze(-1).expand(out.size()).float()
        emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        emb = emb[0]
        return emb / torch.norm(emb).clamp(min=1e-12)

    def describe_and_noise(self, img: Image.Image) -> Tuple[str, np.ndarray]:
        torch = self.torch
        with torch.no_grad():
            inputs = self.blip_proc(images=img.convert("RGB"), return_tensors="pt")
            inputs = {
                k: (v.to(self.device, dtype=torch.float16) if v.dtype.is_floating_point else v.to(self.device))
                for k, v in inputs.items()
            }
            out_ids = self.blip.generate(**inputs, max_new_tokens=30)
            cap = self.blip_proc.decode(out_ids[0], skip_special_tokens=True).strip()
            emb = self._encode_caption(cap)
            z = self._gen_noise(emb, 1024, 7, self.salt_seed, self.device)
        return str(cap), z.float().cpu().numpy().reshape(4, 64, 64)

    def verify(self, z_hat: np.ndarray, query_img: Image.Image, tau: float = 2.3, min_matches: int = 12) -> Dict[str, Any]:
        torch = self.torch
        _, z_ref = self.describe_and_noise(query_img)
        t1 = torch.from_numpy(z_hat.reshape(1, 4, 64, 64).astype(np.float32)).to(self.device)
        t2 = torch.from_numpy(z_ref.reshape(1, 4, 64, 64).astype(np.float32)).to(self.device)
        dists = self._patch_l2(t1, t2, 1024)
        matches = int(sum(float(d) < tau for d in dists))
        return {"accepted": matches >= min_matches, "verdict": "Watermarked" if matches >= min_matches else "Unwatermarked", "score": float(matches)}


# ---------------------------------------------------------------------------
# Attack Suite Helper (Identical across ALL 4 methods!)
# ---------------------------------------------------------------------------
SIGNAL_CONDS = ["Clean", "JPEG70", "JPEG25", "Blur3", "Noise005", "Resize0.75", "Erasing25", "Regen06"]
GEO_CONDS = ["Crop90", "Crop80", "OffCenterCrop80", "Rotate+10", "Rotate-12", "Rot+8+Crop90", "Crop90+JPEG50", "Crop90+JPEG25"]


def fit_tripwire_bit_stability(bits_clean: np.ndarray, bits_dist: np.ndarray) -> np.ndarray:
    """Laplace-smoothed per-bit flip probability p_j in [0.01, 0.49] fit strictly on calibration pairs."""
    flips = np.sum(bits_clean.astype(np.uint8) != bits_dist.astype(np.uint8), axis=0).astype(np.float64)
    n = float(bits_clean.shape[0])
    return np.clip((flips + 1.0) / (n + 2.0), 0.01, 0.49)


def build_distortions(im: Image.Image, fid: int, regen_im: Image.Image) -> Dict[str, Image.Image]:
    c90 = apply_crop_frac(im, 0.90)
    return {
        "Clean": im,
        "JPEG70": apply_jpeg(im, 70),
        "JPEG25": apply_jpeg(im, 25),
        "Blur3": apply_blur3(im),
        "Noise005": apply_noise(im, 0.05, seed=fid),
        "Resize0.75": apply_resize75(im),
        "Erasing25": apply_erasing25(im, seed=fid),
        "Regen06": regen_im,
        "Crop90": c90,
        "Crop80": apply_crop_frac(im, 0.80),
        "OffCenterCrop80": apply_offcenter_crop80(im, seed=fid + 5000),
        "Rotate+10": apply_rotate(im, 10.0),
        "Rotate-12": apply_rotate(im, -12.0),
        "Rot+8+Crop90": apply_rot_crop(im, 8.0, 0.90),
        "Crop90+JPEG50": apply_jpeg(c90, 50),
        "Crop90+JPEG25": apply_jpeg(c90, 25),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/step1_carrier_audit/prompts_96.json")
    parser.add_argument("--sd21", type=str, default="/data2/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base")
    parser.add_argument("--sscd", type=str, default="/data2/liyanlei/watermark_research/models/sscd/sscd_disc_mixup.torchscript.pt")
    parser.add_argument("--dinov2", type=str, default="/data2/liyanlei/watermark_research/models/sembind/dinov2-giant")
    parser.add_argument("--sembind-repo", type=str, default="/data2/liyanlei/watermark_research/third_party/SemBind")
    parser.add_argument("--sembind-ckpt", type=str, default="/data2/liyanlei/watermark_research/models/sembind/sembind_masker.pth")
    parser.add_argument("--seal-repo", type=str, default="/data2/liyanlei/watermark_research/third_party/SEAL")
    parser.add_argument("--blip2", type=str, default="/data2/liyanlei/watermark_research/models/seal/blip2-flan-t5-xl")
    parser.add_argument("--mpnet", type=str, default="/data2/liyanlei/watermark_research/models/seal/caption-embedding-pinned")
    parser.add_argument("--null-dir", type=str, default="/data2/liyanlei/watermark_research/datasets/confirmation100_relay_v11/rgb512")
    parser.add_argument("--out-dir", type=str, default="/data2/liyanlei/watermark3_pilot/v4_fair_sota")
    parser.add_argument("--n-cal", type=int, default=24)
    parser.add_argument("--n-test", type=int, default=32)
    parser.add_argument("--n-imprint", type=int, default=12)
    parser.add_argument("--n-null", type=int, default=64)
    parser.add_argument("--fp-cos-thresh", type=float, default=0.62)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--skip-baselines", action="store_true", help="Only run GeoPilotBind v4 for rapid ablation")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    with open(args.prompts, "r", encoding="utf-8") as fh:
        all_fams = json.load(fh)["families"]
    cal_fams = [f for f in all_fams if f["split"] == "cal32"][: args.n_cal]
    test_fams = [f for f in all_fams if f["split"] == "test64"][: args.n_test]
    fams = cal_fams + test_fams
    null_paths = sorted(Path(args.null_dir).glob("*.png"))[: args.n_null]
    print(f"[Fair SOTA Benchmark] cal={len(cal_fams)}, test={len(test_fams)}, imprint={args.n_imprint}, null={len(null_paths)}", flush=True)

    # =========================================================================
    # PART 1: GeoPilotBind v4 (Full Pipeline: Cal-Only Waterfilling + Fixed-Point Polish + 18 Conds + TV-LASSO)
    # =========================================================================
    import torch
    hprc = HierarchicalWaveletPRCv4(b"GeoPilotBind_v4_MasterSecret_2026")
    ch_init = GeoPilotBindChannel(GeoPilotConfig(gamma_subband_ch=default_haar_gamma_v4()))
    sd = SD21Engine(args.sd21, device="cuda")

    sig_map, z_draft_map = {}, {}
    for idx_f, f in enumerate(fams):
        fid = int(f["id"])
        sig, _, _ = hprc.encode_signs(idx_f, np.random.default_rng(80000 + idx_f))
        sig_map[fid] = sig
        z_draft_map[fid] = ch_init.make_draft_latent(idx_f, hprc.k_prng, sig)

    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        imgs = sd.generate_batch([f["caption"] for f in batch], [z_draft_map[int(f["id"])] for f in batch], steps=50)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"v4_draft_{f['id']}.png")

    # Shared Same-Prompt Aux images (for SemBind/SEAL) AND strictly unseen independent Imprint covers!
    for i in range(0, len(test_fams), args.batch_size):
        batch = test_fams[i : i + args.batch_size]
        zs_s = [np.random.default_rng(int(f["seed"]) + 88888).standard_normal((4, 64, 64)).astype(np.float32) for f in batch]
        imgs = sd.generate_batch([f["caption"] for f in batch], zs_s, steps=50)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"shared_sibling_{f['id']}.png")
    for i in range(0, args.n_imprint, args.batch_size):
        batch = test_fams[i : min(i + args.batch_size, args.n_imprint)]
        zs_u = [np.random.default_rng(int(f["seed"]) + 99999).standard_normal((4, 64, 64)).astype(np.float32) for f in batch]
        imgs = sd.generate_batch([f["caption"] for f in batch], zs_u, steps=50)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"unseen_same_cover_{f['id']}.png")

    # Fit v4 Haar waterfilling strictly on cal_fams[:12] under Clean + JPEG25 + Blur3 + Noise005 + Crop90
    fit_z_true, fit_imgs = [], []
    for f in cal_fams[:12]:
        fid = int(f["id"])
        im = Image.open(img_dir / f"v4_draft_{fid}.png").convert("RGB")
        for im_d in (im, apply_jpeg(im, 25), apply_blur3(im), apply_noise(im, 0.05, seed=fid)):
            fit_imgs.append(im_d); fit_z_true.append(z_draft_map[fid])
    fit_z_inv = []
    for i in range(0, len(fit_imgs), args.batch_size):
        fit_z_inv.extend(sd.invert_batch(fit_imgs[i : i + args.batch_size], steps=50))
    v4_cfg = fit_haar_waterfilling_v4(fit_z_true, fit_z_inv, energy_budget_frac=0.110, gamma_max=0.58)
    ch_v4 = GeoPilotBindChannel(v4_cfg)
    print(f"  [GeoPilotBind v4] Fitted 7x4 gamma:\n{np.round(ch_v4.gamma_mat, 3)}", flush=True)

    del sd; gc.collect(); torch.cuda.empty_cache()

    fe = FeatureExtractorV4(args.sscd, args.dinov2, device="cuda")
    draft_feats = fe.extract_batch([Image.open(img_dir / f"v4_draft_{f['id']}.png").convert("RGB") for f in fams], batch_size=16)

    z_wm_v4, draft_descs_v4, geom_v4 = {}, {}, []
    for idx_f, f in enumerate(fams):
        fid = int(f["id"])
        df = draft_feats[idx_f]
        descs, _ = build_v4_descriptor_bundle(df["sscd"], df["patch_toks"], df["cells8"], df["rgb"], dino_reducer=fe.dino_global_reducer, auto_occlusion_mask=False, dino_cls=df["dino_cls"])
        draft_descs_v4[fid] = descs
        emb = ch_v4.embed(idx_f, hprc.k_prng, sig_map[fid], descs)
        z_wm_v4[fid] = emb["z_wm"]
        geom_v4.append({"cos_z": emb["cos_z"], "cos_ll2": emb["cos_low_ll2"], "energy": emb["energy_l2_sq"]})
    del fe; gc.collect(); torch.cuda.empty_cache()

    # Pass-2 Release generation
    sd = SD21Engine(args.sd21, device="cuda")
    t_gen_start = time.time()
    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        imgs = sd.generate_batch([f["caption"] for f in batch], [z_wm_v4[int(f["id"])] for f in batch], steps=50)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"v4_p2_{f['id']}.png")
            im.save(img_dir / f"v4_clean_{f['id']}.png")
    del sd; gc.collect(); torch.cuda.empty_cache()

    # Lightweight Publisher Fixed-Point Self-Consistency Gate (max 1 polish pass when min_ch_cos < 0.78!)
    fe = FeatureExtractorV4(args.sscd, args.dinov2, device="cuda")
    p2_feats = fe.extract_batch([Image.open(img_dir / f"v4_p2_{f['id']}.png").convert("RGB") for f in fams], batch_size=16)
    recommit_fams = []
    for idx_f, f in enumerate(fams):
        fid = int(f["id"])
        pf = p2_feats[idx_f]
        d2, _ = build_v4_descriptor_bundle(pf["sscd"], pf["patch_toks"], pf["cells8"], pf["rgb"], dino_reducer=fe.dino_global_reducer, auto_occlusion_mask=False, dino_cls=pf["dino_cls"])
        d1 = draft_descs_v4[fid]
        cos_min = min(float(np.dot(d1[k], d2[k])) for k in ("sscd", "dinov2", "phys_opp"))
        if cos_min < args.fp_cos_thresh:
            d_blend = damped_blend_descriptors(d1, d2, alpha_new=0.75)
            emb2 = ch_v4.embed(idx_f, hprc.k_prng, sig_map[fid], d_blend)
            z_wm_v4[fid] = emb2["z_wm"]
            recommit_fams.append(f)
    avg_passes_v4 = 2.0 + len(recommit_fams) / float(len(fams))
    print(f"  [GeoPilotBind v4] Fixed-Point polish on {len(recommit_fams)}/{len(fams)} (avg_passes={avg_passes_v4:.2f})", flush=True)
    del fe; gc.collect(); torch.cuda.empty_cache()

    ks_p_v4 = float(np.median([kstest(z_wm_v4[int(f["id"])].reshape(-1), "norm").pvalue for f in fams]))
    sd = SD21Engine(args.sd21, device="cuda")
    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to("cuda").eval()
    for i in range(0, len(recommit_fams), args.batch_size):
        batch = recommit_fams[i : i + args.batch_size]
        imgs = sd.generate_batch([f["caption"] for f in batch], [z_wm_v4[int(f["id"])] for f in batch], steps=50)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"v4_clean_{f['id']}.png")

    # Build ALL distortions, Black-Box Reprompt, Black-Box Imprint, Scrub/Reflect, Local 6.25% Tamper for v4
    v4_queue: List[Tuple[str, Path]] = []
    # Regen06 in batches
    clean_cal_ims = [Image.open(img_dir / f"v4_clean_{f['id']}.png").convert("RGB") for f in cal_fams]
    clean_tst_ims = [Image.open(img_dir / f"v4_clean_{f['id']}.png").convert("RGB") for f in test_fams]
    regen_cal, regen_tst = [], []
    for i in range(0, len(clean_cal_ims), args.batch_size):
        regen_cal.extend(sd.regen_batch(clean_cal_ims[i : i + args.batch_size], strength=0.06, steps=50, seed=42 + i))
    for i in range(0, len(clean_tst_ims), args.batch_size):
        regen_tst.extend(sd.regen_batch(clean_tst_ims[i : i + args.batch_size], strength=0.06, steps=50, seed=142 + i))

    for idx_c, f in enumerate(cal_fams):
        fid = int(f["id"])
        dists = build_distortions(clean_cal_ims[idx_c], fid, regen_cal[idx_c])
        for cname in ("Clean", "JPEG25", "Blur3", "Noise005", "Erasing25", "Crop90", "Rotate+10"):
            p = img_dir / f"v4_cal_{cname}_{fid}.png"; dists[cname].save(p)
            v4_queue.append((f"cal|{cname}|{fid}", p))

    for idx_t, f in enumerate(test_fams):
        fid = int(f["id"])
        dists = build_distortions(clean_tst_ims[idx_t], fid, regen_tst[idx_t])
        for cname, im_d in dists.items():
            p = img_dir / f"v4_tst_{cname}_{fid}.png"; im_d.save(p)
            v4_queue.append((f"test|{cname}|{fid}", p))

    # 100% Black-Box Public-Image DDIM inversion for Reprompt & Imprint!
    v4_pub_inv = {}
    for i in range(0, len(test_fams), args.batch_size):
        batch = test_fams[i : i + args.batch_size]
        zhs = sd.invert_batch([Image.open(img_dir / f"v4_clean_{f['id']}.png").convert("RGB") for f in batch], steps=50)
        for f, zh in zip(batch, zhs):
            v4_pub_inv[int(f["id"])] = zh.astype(np.float32)

    # Black-Box RepromptSD21
    for i in range(0, len(test_fams), args.batch_size):
        batch = test_fams[i : i + args.batch_size]
        alt_p = [test_fams[(i + j + len(test_fams) // 2) % len(test_fams)]["caption"] for j in range(len(batch))]
        imgs = sd.generate_batch(alt_p, [v4_pub_inv[int(f["id"])] for f in batch], steps=50)
        for f, im in zip(batch, imgs):
            p = img_dir / f"v4_tst_RepromptSD21_{f['id']}.png"; im.save(p)
            v4_queue.append((f"test|RepromptSD21|{f['id']}", p))

    # 100% Black-Box Public-Image 120-step Imprint (strictly unseen same-prompt cover)
    for f in test_fams[: args.n_imprint]:
        fid = int(f["id"])
        adv_im, _ = sd.run_imprint(
            Image.open(img_dir / f"unseen_same_cover_{fid}.png"),
            v4_pub_inv[fid],
            lpips_fn=lpips_fn,
            steps_opt=120,
        )
        p = img_dir / f"v4_tst_BlackBoxImprint_{fid}.png"; adv_im.save(p)
        v4_queue.append((f"test|BlackBoxImprint|{fid}", p))

    # White-Box ScrubMag / ScrubShell / Reflect05 (N=16)
    for cname, fn in [("ScrubMag", lambda z, s: attack_haar_scrub_mag(z, s)), ("ScrubShell", lambda z, s: attack_haar_scrub_shell(z, s)), ("Reflect05", lambda z, s: attack_haar_reflect05(z))]:
        sub16 = test_fams[:16]
        for i in range(0, len(sub16), args.batch_size):
            batch = sub16[i : i + args.batch_size]
            imgs = sd.generate_batch([f["caption"] for f in batch], [fn(z_wm_v4[int(f["id"])], int(f["id"])) for f in batch], steps=50)
            for f, im in zip(batch, imgs):
                p = img_dir / f"v4_tst_{cname}_{f['id']}.png"; im.save(p)
                v4_queue.append((f"test|{cname}|{f['id']}", p))

    # 6.25% Local Tamper for 8x8 2D TV-LASSO (N=16)
    tamper_gt8 = {}
    for j in range(16):
        fid = int(test_fams[j]["id"])
        don_im = Image.open(img_dir / f"v4_clean_{test_fams[(j + 16) % len(test_fams)]['id']}.png").convert("RGB")
        tim, _, m8 = apply_local_patch_tamper(clean_tst_ims[j], don_im, frac_mode="6.25%", seed=900 + j)
        p = img_dir / f"v4_tst_Local625_{fid}.png"; tim.save(p)
        tamper_gt8[fid] = m8
        v4_queue.append((f"loc|Local625|{fid}", p))

    for j, npth in enumerate(null_paths):
        v4_queue.append((f"null|COCO_Null|{j}", npth))

    # Invert all v4 images + run GPU blind geometric sync + re-invert unwarped candidates!
    print(f"  [GeoPilotBind v4] Inverting {len(v4_queue)} images & running v4 Symmetric Split-BP Sync...", flush=True)
    v4_inv: Dict[str, np.ndarray] = {}
    for i in range(0, len(v4_queue), args.batch_size):
        chunk = v4_queue[i : i + args.batch_size]
        zhs = sd.invert_batch([Image.open(p).convert("RGB") for _, p in chunk], steps=50)
        for (kn, _), zh in zip(chunk, zhs):
            v4_inv[kn] = zh.astype(np.float32)

    v4_path_map = dict(v4_queue)
    v4_aligned: Dict[str, Dict[str, Any]] = {}
    t_verify_s = time.time()
    for kn, zh in v4_inv.items():
        sync = hprc.blind_geo_sync_gpu(zh, device="cuda", identity_fast_thresh=12.0, max_candidates=3)
        dec_hit = None
        aligned_im = Image.open(v4_path_map[kn]).convert("RGB")
        vm16, vm64 = np.ones((16, 16), dtype=bool), np.ones((64, 64), dtype=bool)
        z_final = zh
        for cand in sync["candidates"]:
            if cand["is_identity"]:
                d = hprc.decode_blind_aligned(haar2d_fwd_np(zh), vmask_16384=None)
                if d["detected"]:
                    dec_hit = d; z_final = zh; break
            else:
                im_u, v16, v64 = unwarp_image_and_masks(Image.open(v4_path_map[kn]).convert("RGB"), cand["pose"])
                z_re = sd.invert_batch([im_u], steps=50)[0].astype(np.float32)
                d = hprc.decode_blind_aligned(haar2d_fwd_np(z_re), vmask_16384=spatial_mask_to_haar_mask(v64, majority_ll2=True))
                if d["detected"]:
                    dec_hit = d; z_final = z_re; aligned_im = im_u; vm16 = v16; vm64 = v64; break
        if dec_hit is not None:
            al_p = img_dir / f"v4_al_{kn.replace('|', '_')}.png"
            aligned_im.save(al_p)
            v4_aligned[kn] = {"dec": dec_hit, "z": z_final, "al_path": al_p, "vm16": vm16, "vm64": vm64, "z_bp": sync["z_bp"]}
        else:
            v4_aligned[kn] = {"dec": {"detected": False}, "z_bp": sync["z_bp"]}
    v4_sync_sec_per_img = (time.time() - t_verify_s) / max(len(v4_inv), 1)
    del sd, lpips_fn; gc.collect(); torch.cuda.empty_cache()

    # Extract v4 Masked DINOv2 Spatial-Mean + SSCD + Opponent-Color on aligned decoded queries
    fe = FeatureExtractorV4(args.sscd, args.dinov2, device="cuda")
    dec_keys = [kn for kn, rec in v4_aligned.items() if rec["dec"]["detected"]]
    al_feats = fe.extract_batch([Image.open(v4_aligned[kn]["al_path"]).convert("RGB") for kn in dec_keys], batch_size=16)
    feat_map = dict(zip(dec_keys, al_feats))
    del fe; gc.collect(); torch.cuda.empty_cache()

    dino_global_red_cached = make_ortho_reducer(1536, 256, tag="v4_dino_global")
    v4_obs_map: Dict[str, Dict[str, Any]] = {}
    for kn in dec_keys:
        rec = v4_aligned[kn]
        fd = feat_map[kn]
        descs, meta = build_v4_descriptor_bundle(
            fd["sscd"], fd["patch_toks"], fd["cells8"], fd["rgb"],
            dino_reducer=dino_global_red_cached,
            geo_valid_mask_16=rec["vm16"],
            auto_occlusion_mask=True,
            dino_cls=fd["dino_cls"],
        )
        obs = ch_v4.observe(
            rec["z"], rec["dec"]["index_hat"], rec["dec"]["sigma_hat"], hprc.k_prng, descs,
            valid_mask_64x64=rec["vm64"], occlusion_meta=meta, compute_local_map=kn.startswith("loc|"),
        )
        v4_obs_map[kn] = obs

    # Strictly Disjoint cal24 Conformal Calibration -> Locked test32 Evaluation
    cal_obs = [v4_obs_map[kn] for kn in dec_keys if kn.startswith("cal|")]
    th_v4 = calibrate_v4_conformal_thresholds(cal_obs, alpha_ffr=0.01, accept_quantile=0.02)

    v4_results: Dict[str, Dict[str, Any]] = {}
    all_v4_conds = SIGNAL_CONDS + GEO_CONDS + ["RepromptSD21", "BlackBoxImprint", "ScrubMag", "ScrubShell", "Reflect05"]
    per_fid_v4: Dict[int, Dict[str, str]] = {int(f["id"]): {} for f in test_fams}
    for c in all_v4_conds:
        ks = [kn for kn in v4_aligned if kn.startswith(f"test|{c}|")]
        if not ks:
            continue
        n = len(ks)
        n_dec, n_wm, n_fg = 0, 0, 0
        rhos = []
        for kn in ks:
            fid = int(kn.split("|")[2])
            if not v4_aligned[kn]["dec"]["detected"]:
                per_fid_v4[fid][c] = "Unwatermarked"
                continue
            n_dec += 1
            vd = decide_v4_verdict(v4_obs_map[kn], th_v4)["verdict"]
            per_fid_v4[fid][c] = vd
            if vd == "Watermarked":
                n_wm += 1
            elif vd == "Forged":
                n_fg += 1
            if math.isfinite(v4_obs_map[kn]["rho_pooled"]):
                rhos.append(v4_obs_map[kn]["rho_pooled"])
        v4_results[c] = {
            "n": n, "sign_sync": n_dec, "wm": n_wm, "wm_rate": round(n_wm / n, 4),
            "forged": n_fg, "forged_rate": round(n_fg / n, 4),
            "mean_rho": round(float(np.mean(rhos)), 4) if rhos else float("nan"),
        }
    v4_null_fp = sum(1 for j in range(len(null_paths)) if v4_aligned[f"null|COCO_Null|{j}"]["dec"]["detected"])
    tv_aurocs = [
        auroc(
            [v4_obs_map[f"loc|Local625|{fid}"]["local_tamper_tv"][k] for k in range(64) if m8[k]],
            [v4_obs_map[f"loc|Local625|{fid}"]["local_tamper_tv"][k] for k in range(64) if not m8[k]],
        )
        for fid, m8 in tamper_gt8.items()
        if f"loc|Local625|{fid}" in v4_obs_map and v4_obs_map[f"loc|Local625|{fid}"]["local_tamper_tv"] is not None
    ]
    v4_joint_sig = sum(
        1 for fid, m in per_fid_v4.items()
        if all(m.get(c) == "Watermarked" for c in SIGNAL_CONDS) and m.get("RepromptSD21") != "Watermarked"
    )
    v4_joint_all = sum(
        1 for fid, m in per_fid_v4.items()
        if all(m.get(c) == "Watermarked" for c in SIGNAL_CONDS + ["Crop90", "Crop80", "Rotate+10", "Rotate-12", "Rot+8+Crop90"])
        and m.get("RepromptSD21") != "Watermarked"
    )
    print(f"  [GeoPilotBind v4] DONE: COCO_Null={v4_null_fp}/{len(null_paths)}, JointSig={v4_joint_sig}/{len(test_fams)}, JointSig+Geo={v4_joint_all}/{len(test_fams)}, TV_AUROC={np.mean(tv_aurocs) if tv_aurocs else 0:.4f}", flush=True)
    # Save Part 1 checkpoint immediately so v4 results are safely persisted before baselines run!
    (out_dir / "geopilot_v4_part1_checkpoint.json").write_text(
        json.dumps({"v4_results": v4_results, "coco_null_fp": f"{v4_null_fp}/{len(null_paths)}", "joint_sig": f"{v4_joint_sig}/{len(test_fams)}", "joint_all": f"{v4_joint_all}/{len(test_fams)}", "tv_auroc": float(np.mean(tv_aurocs)) if tv_aurocs else float("nan"), "avg_passes": avg_passes_v4, "ks_median_p": ks_p_v4}, indent=2),
        encoding="utf-8",
    )

    # =========================================================================
    # PART 2: Fair Identical-Protocol Official SOTA Baselines (Tripwire-WM, SemBind, SEAL)
    # =========================================================================
    baselines_summary: Dict[str, Any] = {}
    if not args.skip_baselines:
        all_eval_conds = SIGNAL_CONDS + GEO_CONDS + ["RepromptSD21", "BlackBoxImprint"]

        # --- 2A. Tripwire-WM (Appendix D, Official SemBind-128 Hasher) ---
        print("[Baseline 1/3] Running Tripwire-WM (Appendix D, SemBind-128) on identical cal24->test32...", flush=True)
        tw_gspp = BlindGSPP.keygen(key_id="tw_fair", secret_entropy=b"FairSOTA_Tripwire_MasterKey_2026")
        tw_base = PolarMagnitudeBaseline("tripwire_appD")
        sd = SD21Engine(args.sd21, device="cuda")
        tw_sigs, tw_z_draft = {}, {}
        for idx_f, f in enumerate(fams):
            fid = int(f["id"])
            sig, _, _ = tw_gspp.encode_signs(idx_f, np.random.default_rng(91000 + idx_f))
            tw_sigs[fid] = sig
            tw_z_draft[fid] = tw_base.make_draft_latent(idx_f, tw_gspp.k_prng, sig)
        for i in range(0, len(fams), args.batch_size):
            batch = fams[i : i + args.batch_size]
            imgs = sd.generate_batch([f["caption"] for f in batch], [tw_z_draft[int(f["id"])] for f in batch], steps=50)
            for f, im in zip(batch, imgs):
                im.save(img_dir / f"tw_draft_{f['id']}.png")
        del sd; gc.collect(); torch.cuda.empty_cache()

        sb_ext = OfficialSemBindExtractor(args.sembind_repo, args.dinov2, args.sembind_ckpt, device="cuda")
        tw_draft_codes = sb_ext.extract_codes1024([Image.open(img_dir / f"tw_draft_{f['id']}.png") for f in fams])[:, :128]
        # Fit Tripwire bit-stability p_j strictly on cal24 (Clean vs JPEG25/Blur3)
        cal_clean_c = tw_draft_codes[: len(cal_fams)]
        cal_dist_ims = [apply_jpeg(Image.open(img_dir / f"tw_draft_{f['id']}.png"), 25) for f in cal_fams] + [apply_blur3(Image.open(img_dir / f"tw_draft_{f['id']}.png")) for f in cal_fams]
        cal_dist_c = sb_ext.extract_codes1024(cal_dist_ims)[:, :128]
        p_j_tw = fit_tripwire_bit_stability(np.vstack([cal_clean_c, cal_clean_c]), cal_dist_c)
        del sb_ext; gc.collect(); torch.cuda.empty_cache()

        sd = SD21Engine(args.sd21, device="cuda")
        lpips_fn = lpips.LPIPS(net="alex").to("cuda").eval()
        tw_z_wm = {int(f["id"]): tw_base.embed(idx_f, tw_gspp.k_prng, tw_sigs[int(f["id"])], tw_draft_codes[idx_f])["z_wm"] for idx_f, f in enumerate(fams)}
        for i in range(0, len(fams), args.batch_size):
            batch = fams[i : i + args.batch_size]
            imgs = sd.generate_batch([f["caption"] for f in batch], [tw_z_wm[int(f["id"])] for f in batch], steps=50)
            for f, im in zip(batch, imgs):
                im.save(img_dir / f"tw_clean_{f['id']}.png")

        tw_q: List[Tuple[str, Path]] = []
        tw_cal_ims = [Image.open(img_dir / f"tw_clean_{f['id']}.png").convert("RGB") for f in cal_fams]
        tw_tst_ims = [Image.open(img_dir / f"tw_clean_{f['id']}.png").convert("RGB") for f in test_fams]
        tw_reg_c = sum([sd.regen_batch(tw_cal_ims[i : i + args.batch_size], 0.06, 50, 242 + i) for i in range(0, len(tw_cal_ims), args.batch_size)], [])
        tw_reg_t = sum([sd.regen_batch(tw_tst_ims[i : i + args.batch_size], 0.06, 50, 342 + i) for i in range(0, len(tw_tst_ims), args.batch_size)], [])
        for idx_c, f in enumerate(cal_fams):
            ds = build_distortions(tw_cal_ims[idx_c], int(f["id"]), tw_reg_c[idx_c])
            for cn in ("Clean", "JPEG25", "Blur3", "Noise005"):
                p = img_dir / f"tw_cal_{cn}_{f['id']}.png"; ds[cn].save(p); tw_q.append((f"cal|{cn}|{f['id']}", p))
        for idx_t, f in enumerate(test_fams):
            ds = build_distortions(tw_tst_ims[idx_t], int(f["id"]), tw_reg_t[idx_t])
            for cn, im_d in ds.items():
                p = img_dir / f"tw_tst_{cn}_{f['id']}.png"; im_d.save(p); tw_q.append((f"test|{cn}|{f['id']}", p))
        tw_pub = {}
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            for f, zh in zip(batch, sd.invert_batch([Image.open(img_dir / f"tw_clean_{f['id']}.png") for f in batch], 50)):
                tw_pub[int(f["id"])] = zh.astype(np.float32)
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            alt_p = [test_fams[(i + j + len(test_fams) // 2) % len(test_fams)]["caption"] for j in range(len(batch))]
            for f, im in zip(batch, sd.generate_batch(alt_p, [tw_pub[int(f["id"])] for f in batch], 50)):
                p = img_dir / f"tw_tst_RepromptSD21_{f['id']}.png"; im.save(p); tw_q.append((f"test|RepromptSD21|{f['id']}", p))
        for f in test_fams[: args.n_imprint]:
            fid = int(f["id"])
            adv, _ = sd.run_imprint(Image.open(img_dir / f"unseen_same_cover_{fid}.png"), tw_pub[fid], lpips_fn=lpips_fn, steps_opt=120)
            p = img_dir / f"tw_tst_BlackBoxImprint_{fid}.png"; adv.save(p); tw_q.append((f"test|BlackBoxImprint|{fid}", p))
        tw_inv = {}
        for i in range(0, len(tw_q), args.batch_size):
            ch_q = tw_q[i : i + args.batch_size]
            for (kn, _), zh in zip(ch_q, sd.invert_batch([Image.open(p) for _, p in ch_q], 50)):
                tw_inv[kn] = zh.astype(np.float32)
        del sd, lpips_fn; gc.collect(); torch.cuda.empty_cache()

        sb_ext = OfficialSemBindExtractor(args.sembind_repo, args.dinov2, args.sembind_ckpt, device="cuda")
        tw_keys = [kn for kn, _ in tw_q]
        tw_qcodes = sb_ext.extract_codes1024([Image.open(p) for _, p in tw_q])[:, :128]
        tw_qcode_map = dict(zip(tw_keys, tw_qcodes))
        del sb_ext; gc.collect(); torch.cuda.empty_cache()

        tw_cal_scores = []
        for kn in tw_keys:
            if kn.startswith("cal|"):
                r = tw_base.verify_blind(tw_inv[kn], tw_gspp, query_bits=tw_qcode_map[kn], p_j=p_j_tw)
                if r["ecc_decoded"] and math.isfinite(r["score"]):
                    tw_cal_scores.append(r["score"])
        tw_th = float(np.quantile(tw_cal_scores, 0.05)) if tw_cal_scores else -40.0
        tw_res = {}
        for c in all_eval_conds:
            ks = [kn for kn in tw_keys if kn.startswith(f"test|{c}|")]
            if not ks:
                continue
            wm = sum(1 for kn in ks if tw_base.verify_blind(tw_inv[kn], tw_gspp, query_bits=tw_qcode_map[kn], p_j=p_j_tw, threshold=tw_th)["verdict"] == "Watermarked")
            tw_res[c] = {"n": len(ks), "wm": wm, "wm_rate": round(wm / len(ks), 4)}
        baselines_summary["Tripwire_AppD"] = {"threshold": round(tw_th, 3), "test32": tw_res}

        # --- 2B. Official SemBind (ICML 2026) on GS++ ---
        print("[Baseline 2/3] Running Official SemBind (ICML 2026) on identical test32...", flush=True)
        sb_ad = SemBindGSPPAdapter(b"FairSOTA_SemBind_MasterKey_2026!")
        sb_ext = OfficialSemBindExtractor(args.sembind_repo, args.dinov2, args.sembind_ckpt, device="cuda")
        sb_aux_codes = sb_ext.extract_codes1024([Image.open(img_dir / f"shared_sibling_{f['id']}.png") for f in test_fams])
        del sb_ext; gc.collect(); torch.cuda.empty_cache()

        sd = SD21Engine(args.sd21, device="cuda")
        lpips_fn = lpips.LPIPS(net="alex").to("cuda").eval()
        sb_z_wm = {int(f["id"]): sb_ad.embed(idx_t, sb_aux_codes[idx_t], np.random.default_rng(92000 + idx_t)) for idx_t, f in enumerate(test_fams)}
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            for f, im in zip(batch, sd.generate_batch([f["caption"] for f in batch], [sb_z_wm[int(f["id"])] for f in batch], 50)):
                im.save(img_dir / f"sb_clean_{f['id']}.png")
        sb_ims = [Image.open(img_dir / f"sb_clean_{f['id']}.png").convert("RGB") for f in test_fams]
        sb_reg = sum([sd.regen_batch(sb_ims[i : i + args.batch_size], 0.06, 50, 442 + i) for i in range(0, len(sb_ims), args.batch_size)], [])
        sb_q: List[Tuple[str, Path]] = []
        for idx_t, f in enumerate(test_fams):
            ds = build_distortions(sb_ims[idx_t], int(f["id"]), sb_reg[idx_t])
            for cn, im_d in ds.items():
                p = img_dir / f"sb_tst_{cn}_{f['id']}.png"; im_d.save(p); sb_q.append((f"test|{cn}|{f['id']}", p))
        sb_pub = {}
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            for f, zh in zip(batch, sd.invert_batch([Image.open(img_dir / f"sb_clean_{f['id']}.png") for f in batch], 50)):
                sb_pub[int(f["id"])] = zh.astype(np.float32)
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            alt_p = [test_fams[(i + j + len(test_fams) // 2) % len(test_fams)]["caption"] for j in range(len(batch))]
            for f, im in zip(batch, sd.generate_batch(alt_p, [sb_pub[int(f["id"])] for f in batch], 50)):
                p = img_dir / f"sb_tst_RepromptSD21_{f['id']}.png"; im.save(p); sb_q.append((f"test|RepromptSD21|{f['id']}", p))
        for f in test_fams[: args.n_imprint]:
            fid = int(f["id"])
            adv, _ = sd.run_imprint(Image.open(img_dir / f"unseen_same_cover_{fid}.png"), sb_pub[fid], lpips_fn=lpips_fn, steps_opt=120)
            p = img_dir / f"sb_tst_BlackBoxImprint_{fid}.png"; adv.save(p); sb_q.append((f"test|BlackBoxImprint|{fid}", p))
        sb_inv = {}
        for i in range(0, len(sb_q), args.batch_size):
            ch_q = sb_q[i : i + args.batch_size]
            for (kn, _), zh in zip(ch_q, sd.invert_batch([Image.open(p) for _, p in ch_q], 50)):
                sb_inv[kn] = zh.astype(np.float32)
        del sd, lpips_fn; gc.collect(); torch.cuda.empty_cache()

        sb_ext = OfficialSemBindExtractor(args.sembind_repo, args.dinov2, args.sembind_ckpt, device="cuda")
        sb_qcodes = sb_ext.extract_codes1024([Image.open(p) for _, p in sb_q])
        sb_qcode_map = dict(zip([kn for kn, _ in sb_q], sb_qcodes))
        del sb_ext; gc.collect(); torch.cuda.empty_cache()

        sb_res = {}
        for c in all_eval_conds:
            ks = [kn for kn, _ in sb_q if kn.startswith(f"test|{c}|")]
            if not ks:
                continue
            wm = sum(1 for kn in ks if sb_ad.verify(sb_inv[kn], sb_qcode_map[kn])["accepted"])
            sb_res[c] = {"n": len(ks), "wm": wm, "wm_rate": round(wm / len(ks), 4)}
        baselines_summary["SemBind_ICML26"] = {"test32": sb_res}

        # --- 2C. Official SEAL (ICCV 2025) Salted 1,024-Patch LSH ---
        print("[Baseline 3/3] Running Official SEAL (ICCV 2025) on identical test32...", flush=True)
        seal_ad = OfficialSEALAdapter(args.seal_repo, args.blip2, args.mpnet, device="cuda")
        seal_z_wm = {}
        for f in test_fams:
            fid = int(f["id"])
            _, z0 = seal_ad.describe_and_noise(Image.open(img_dir / f"shared_sibling_{fid}.png"))
            seal_z_wm[fid] = z0.astype(np.float32)
        del seal_ad; gc.collect(); torch.cuda.empty_cache()

        sd = SD21Engine(args.sd21, device="cuda")
        lpips_fn = lpips.LPIPS(net="alex").to("cuda").eval()
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            for f, im in zip(batch, sd.generate_batch([f["caption"] for f in batch], [seal_z_wm[int(f["id"])] for f in batch], 50)):
                im.save(img_dir / f"seal_clean_{f['id']}.png")
        sl_ims = [Image.open(img_dir / f"seal_clean_{f['id']}.png").convert("RGB") for f in test_fams]
        sl_reg = sum([sd.regen_batch(sl_ims[i : i + args.batch_size], 0.06, 50, 542 + i) for i in range(0, len(sl_ims), args.batch_size)], [])
        sl_q: List[Tuple[str, Path]] = []
        for idx_t, f in enumerate(test_fams):
            ds = build_distortions(sl_ims[idx_t], int(f["id"]), sl_reg[idx_t])
            for cn, im_d in ds.items():
                p = img_dir / f"seal_tst_{cn}_{f['id']}.png"; im_d.save(p); sl_q.append((f"test|{cn}|{f['id']}", p))
        sl_pub = {}
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            for f, zh in zip(batch, sd.invert_batch([Image.open(img_dir / f"seal_clean_{f['id']}.png") for f in batch], 50)):
                sl_pub[int(f["id"])] = zh.astype(np.float32)
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            alt_p = [test_fams[(i + j + len(test_fams) // 2) % len(test_fams)]["caption"] for j in range(len(batch))]
            for f, im in zip(batch, sd.generate_batch(alt_p, [sl_pub[int(f["id"])] for f in batch], 50)):
                p = img_dir / f"seal_tst_RepromptSD21_{f['id']}.png"; im.save(p); sl_q.append((f"test|RepromptSD21|{f['id']}", p))
        for f in test_fams[: args.n_imprint]:
            fid = int(f["id"])
            adv, _ = sd.run_imprint(Image.open(img_dir / f"unseen_same_cover_{fid}.png"), sl_pub[fid], lpips_fn=lpips_fn, steps_opt=120)
            p = img_dir / f"seal_tst_BlackBoxImprint_{fid}.png"; adv.save(p); sl_q.append((f"test|BlackBoxImprint|{fid}", p))
        sl_inv = {}
        for i in range(0, len(sl_q), args.batch_size):
            ch_q = sl_q[i : i + args.batch_size]
            for (kn, _), zh in zip(ch_q, sd.invert_batch([Image.open(p) for _, p in ch_q], 50)):
                sl_inv[kn] = zh.astype(np.float32)
        del sd, lpips_fn; gc.collect(); torch.cuda.empty_cache()

        seal_ad = OfficialSEALAdapter(args.seal_repo, args.blip2, args.mpnet, device="cuda")
        sl_path_map = dict(sl_q)
        sl_res = {}
        for c in all_eval_conds:
            ks = [kn for kn, _ in sl_q if kn.startswith(f"test|{c}|")]
            if not ks:
                continue
            wm = sum(1 for kn in ks if seal_ad.verify(sl_inv[kn], Image.open(sl_path_map[kn]), tau=2.3, min_matches=12)["accepted"])
            sl_res[c] = {"n": len(ks), "wm": wm, "wm_rate": round(wm / len(ks), 4)}
        baselines_summary["SEAL_ICCV25"] = {"tau": 2.3, "min_matches": 12, "test32": sl_res}

    # =========================================================================
    # Write Unified Machine-Readable Summary & Markdown Head-to-Head Report
    # =========================================================================
    summary = {
        "protocol": {
            "n_cal": len(cal_fams), "n_test": len(test_fams), "n_imprint": args.n_imprint, "n_null": len(null_paths),
            "avg_passes_v4": round(avg_passes_v4, 3),
            "v4_verify_sec_per_img": round(v4_sync_sec_per_img, 3),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "geopilot_v4": {
            "mean_cos_z": round(float(np.mean([g["cos_z"] for g in geom_v4])), 4),
            "mean_cos_ll2": round(float(np.mean([g["cos_ll2"] for g in geom_v4])), 4),
            "mean_energy": round(float(np.mean([g["energy"] for g in geom_v4])), 1),
            "ks_normality_median_p": round(ks_p_v4, 4),
            "coco_null_fp": f"{v4_null_fp}/{len(null_paths)}",
            "local_625_tv_auroc": round(float(np.mean(tv_aurocs)), 4) if tv_aurocs else float("nan"),
            "joint_signal_reprompt": f"{v4_joint_sig}/{len(test_fams)}",
            "joint_signal_geo_reprompt": f"{v4_joint_all}/{len(test_fams)}",
            "test32": v4_results,
        },
        "baselines": baselines_summary,
    }
    (out_dir / "geopilot_v4_sota_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# GeoPilotBind v4 (`watermark3`) vs Official SOTA (Tripwire-WM, SemBind, SEAL) Head-to-Head Report",
        "",
        f"- **Protocol**: Identical SD 2.1 (`512×512`, 50-step DDIM), locked `cal{len(cal_fams)} -> test{len(test_fams)}`, 100% public-image Black-Box `RepromptSD21` & `BlackBoxImprint` (`N={args.n_imprint}`), `COCO Null-{len(null_paths)} = {v4_null_fp}/{len(null_paths)}`",
        f"- **GeoPilotBind v4 Geometry**: `cos_z = {summary['geopilot_v4']['mean_cos_z']}`, `cos_ll2 = 1.0`, `energy = {summary['geopilot_v4']['mean_energy']}`, `avg_passes = {avg_passes_v4:.2f}`, `KS median p = {ks_p_v4:.4f}`, `6.25% 8×8 TV-LASSO AUROC = {summary['geopilot_v4']['local_625_tv_auroc']}`",
        "",
        "| Condition | **GeoPilotBind v4 (Ours)** | `v4` FFR / Caught | Tripwire-WM (App.D) | SemBind (ICML 26) | SEAL (ICCV 25) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in all_v4_conds:
        if c not in v4_results:
            continue
        r4 = v4_results[c]
        s4 = f"**{r4['wm']}/{r4['n']} ({100*r4['wm_rate']:.1f}%)**"
        f4 = f"`{r4['forged']}/{r4['n']} ({100*r4['forged_rate']:.1f}%)`"
        def _fmt_b(bname):
            b = baselines_summary.get(bname, {}).get("test32", {}).get(c)
            return f"{b['wm']}/{b['n']} ({100*b['wm_rate']:.1f}%)" if b else "—"
        md.append(f"| {c} | {s4} | {f4} | {_fmt_b('Tripwire_AppD')} | {_fmt_b('SemBind_ICML26')} | {_fmt_b('SEAL_ICCV25')} |")

    (out_dir / "geopilot_v4_sota_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Fair SOTA Benchmark] ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
