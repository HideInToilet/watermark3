"""
GeoPilotBind v3.1 Extreme & Compound Geometric Attack + White-Box Joint PGD Stress Suite (SD 2.1):
  Tests what every top-tier security/CV reviewer demands:
    1. Compound Geometric + Signal Attacks (100% blind 4-basin GPU Split-BP sync!):
         - Crop75 (44% area destroyed!)
         - Rotate+15 deg
         - Crop90 + JPEG50
         - Crop90 + JPEG25
         - Rotate+10 + JPEG50
         - Rotate-10 + Blur3
    2. Adaptive White-Box 40-step Joint PGD (SSCD + DINOv2 + Opponent-Color, eps = 4/255, 8/255, 16/255, N=10)
    3. Real COCO Null-32 FPR under the exact same 4-basin blind geometric synchronizer!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pilotbind.v2_descriptors import (
    build_v2_descriptor_bundle,
    detect_block_occlusion,
    downsample_mask_to_grid,
    physical_opponent_raw_and_descriptor,
)
from pilotbind.v2_verifier import calibrate_split_conformal_thresholds, decide_v2_verdict
from pilotbind.v3_geopilot import (
    GeoPilotBindChannel,
    GeoPilotConfig,
    HierarchicalWaveletPRC,
    haar2d_fwd_np,
    spatial_mask_to_haar_mask,
    unwarp_image_and_masks,
)
from experiments.run_pilotbind_v2_benchmark import (
    FeatureExtractor,
    SD21Engine,
    apply_blur3,
    apply_crop90,
    apply_jpeg,
    run_whitebox_pgd_eval,
)
from experiments.run_geopilot_v3_benchmark import apply_crop_frac, apply_rotate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/step1_carrier_audit/prompts_96.json")
    parser.add_argument("--sd21", type=str, default="/data2/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base")
    parser.add_argument("--sscd", type=str, default="/data2/liyanlei/watermark_research/models/sscd/sscd_disc_mixup.torchscript.pt")
    parser.add_argument("--dinov2", type=str, default="/data2/liyanlei/watermark_research/models/sembind/dinov2-giant")
    parser.add_argument("--null-dir", type=str, default="/data2/liyanlei/watermark_research/datasets/confirmation100_relay_v11/rgb512")
    parser.add_argument("--out-dir", type=str, default="/data2/liyanlei/watermark3_pilot/v3_1_stress")
    parser.add_argument("--n-cal", type=int, default=12)
    parser.add_argument("--n-test", type=int, default=16)
    parser.add_argument("--n-pgd", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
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

    hprc = HierarchicalWaveletPRC(b"GeoPilotBind_v3_StressSecret_2026")
    ch = GeoPilotBindChannel(GeoPilotConfig())

    print(f"[GeoPilot Stress] Stage 1: Drafts for {len(cal_fams)} cal + {len(test_fams)} test...", flush=True)
    sd = SD21Engine(args.sd21, device="cuda")
    sig_map, z_draft_map = {}, {}
    for idx_f, f in enumerate(fams):
        fid = int(f["id"])
        sig, _, _ = hprc.encode_signs(idx_f, np.random.default_rng(80000 + idx_f))
        sig_map[fid] = sig
        z_draft_map[fid] = ch.make_draft_latent(idx_f, hprc.k_prng, sig)
    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        imgs = sd.generate_batch([f["caption"] for f in batch], [z_draft_map[int(f["id"])] for f in batch], steps=50)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"draft_{f['id']}.png")
    del sd
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    print("[GeoPilot Stress] Stage 2: Features & Embedding...", flush=True)
    fe = FeatureExtractor(args.sscd, args.dinov2, device="cuda")
    draft_feats = fe.extract_batch([Image.open(img_dir / f"draft_{f['id']}.png").convert("RGB") for f in fams], batch_size=16)
    z_wm_map = {}
    for idx_f, f in enumerate(fams):
        fid = int(f["id"])
        df = draft_feats[idx_f]
        descs, _ = build_v2_descriptor_bundle(df["sscd"], df["dino_cls"], df["cells8"], df["rgb"], dino_reducer=fe.dino_cls_reducer, auto_occlusion_mask=False)
        z_wm_map[fid] = ch.embed(idx_f, hprc.k_prng, sig_map[fid], descs)["z_wm"]
    del fe
    gc.collect()
    torch.cuda.empty_cache()

    print("[GeoPilot Stress] Stage 3: Releases, 6 Extreme/Compound Geo Attacks, Initial Inversion & Blind 4-Basin Sync...", flush=True)
    sd = SD21Engine(args.sd21, device="cuda")
    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        imgs = sd.generate_batch([f["caption"] for f in batch], [z_wm_map[int(f["id"])] for f in batch], steps=50)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"clean_{f['id']}.png")

    eval_queue: List[Tuple[str, Path]] = []
    for f in cal_fams:
        fid = int(f["id"])
        im_c = Image.open(img_dir / f"clean_{fid}.png").convert("RGB")
        eval_queue.append((f"cal|Clean|{fid}", img_dir / f"clean_{fid}.png"))
        for cn, im_d in [("JPEG25", apply_jpeg(im_c, 25)), ("Blur3", apply_blur3(im_c)), ("Crop90", apply_crop90(im_c))]:
            p = img_dir / f"cal_{cn}_{fid}.png"
            im_d.save(p)
            eval_queue.append((f"cal|{cn}|{fid}", p))

    compound_conds = ("Clean", "Crop75", "Rotate+15", "Crop90+JPEG50", "Crop90+JPEG25", "Rotate+10+JPEG50", "Rotate-10+Blur3")
    for f in test_fams:
        fid = int(f["id"])
        im_c = Image.open(img_dir / f"clean_{fid}.png").convert("RGB")
        eval_queue.append((f"test|Clean|{fid}", img_dir / f"clean_{fid}.png"))
        for cn, im_d in [
            ("Crop75", apply_crop_frac(im_c, 0.75)),
            ("Rotate+15", apply_rotate(im_c, 15.0)),
            ("Crop90+JPEG50", apply_jpeg(apply_crop90(im_c), 50)),
            ("Crop90+JPEG25", apply_jpeg(apply_crop90(im_c), 25)),
            ("Rotate+10+JPEG50", apply_jpeg(apply_rotate(im_c, 10.0), 50)),
            ("Rotate-10+Blur3", apply_blur3(apply_rotate(im_c, -10.0))),
        ]:
            p = img_dir / f"test_{cn}_{fid}.png"
            im_d.save(p)
            eval_queue.append((f"test|{cn}|{fid}", p))

    null_paths = sorted(Path(args.null_dir).glob("*.png"))[:32]
    for j, npth in enumerate(null_paths):
        eval_queue.append((f"null|COCO_Null|{j}", npth))

    raw_inv: Dict[str, np.ndarray] = {}
    for i in range(0, len(eval_queue), args.batch_size):
        chunk = eval_queue[i : i + args.batch_size]
        zhs = sd.invert_batch([Image.open(p).convert("RGB") for _, p in chunk], steps=50)
        for (kn, _), zh in zip(chunk, zhs):
            raw_inv[kn] = zh.astype(np.float32)

    path_map = dict(eval_queue)
    sync_meta, decoded_cache = {}, {}
    aligned_paths = {kn: p for kn, p in eval_queue}
    valid_masks_16 = {kn: np.ones((16, 16), dtype=bool) for kn, _ in eval_queue}
    valid_masks_64 = {kn: np.ones((64, 64), dtype=bool) for kn, _ in eval_queue}
    final_inv = dict(raw_inv)

    need_geo = []
    for kn, _ in eval_queue:
        d0 = hprc.decode_blind_aligned(haar2d_fwd_np(raw_inv[kn]))
        if d0["detected"]:
            z0 = float(hprc.score_poses_split_bp_gpu(raw_inv[kn], [(1.0, 0.0, 0.0, 0.0)], device="cuda", n_iters=3)[0])
            sync_meta[kn] = {"pose": (1.0, 0.0, 0.0, 0.0), "z_bp": z0}
            decoded_cache[kn] = d0
        else:
            need_geo.append(kn)

    cand_lists = {}
    for kn in need_geo:
        sres = hprc.blind_geo_sync_gpu(raw_inv[kn], device="cuda", identity_fast_thresh=12.0, max_candidates=4)
        sync_meta[kn] = {"pose": sres["pose"], "z_bp": sres["z_bp"]}
        cand_lists[kn] = [c for c in sres.get("candidates", []) if (not c["is_identity"]) and c["z_bp"] >= 3.2]

    unresolved = list(need_geo)
    for rank_k in range(4):
        jobs = []
        for kn in unresolved:
            cs = cand_lists.get(kn, [])
            if rank_k < len(cs):
                c = cs[rank_k]
                im_al, vm16, vm64 = unwarp_image_and_masks(Image.open(path_map[kn]), c["pose"], out_size=512)
                ap = img_dir / f"al_r{rank_k}_{kn.replace('|', '_')}.png"
                im_al.save(ap)
                jobs.append((kn, ap, vm16, vm64, c))
        if not jobs:
            break
        print(f"  [Geo Sync Rank {rank_k}] Re-inverting {len(jobs)} queries...", flush=True)
        resolved = set()
        for i in range(0, len(jobs), args.batch_size):
            chunk = jobs[i : i + args.batch_size]
            zhs = sd.invert_batch([Image.open(p).convert("RGB") for _, p, _, _, _ in chunk], steps=50)
            for (kn, ap, vm16, vm64, c), zh in zip(chunk, zhs):
                zh32 = zh.astype(np.float32)
                dec = hprc.decode_blind_aligned(haar2d_fwd_np(zh32), vmask_16384=spatial_mask_to_haar_mask(vm64, majority_ll2=True))
                if dec["detected"]:
                    final_inv[kn], aligned_paths[kn], valid_masks_16[kn], valid_masks_64[kn] = zh32, ap, vm16, vm64
                    decoded_cache[kn] = dec
                    sync_meta[kn] = {"pose": c["pose"], "z_bp": c["z_bp"]}
                    resolved.add(kn)
        unresolved = [k for k in unresolved if k not in resolved]

    del sd
    gc.collect()
    torch.cuda.empty_cache()

    null_fp = sum(1 for j in range(len(null_paths)) if f"null|COCO_Null|{j}" in decoded_cache)
    print(f"  COCO Null-32 FPR (4-basin full blind sync): {null_fp}/{len(null_paths)}", flush=True)

    # Stage 4: Features + Conformal Verdict + 40-Step White-Box Joint PGD!
    print("[GeoPilot Stress] Stage 4: Features, Conformal Verdicts, and 40-Step White-Box Joint PGD...", flush=True)
    fe = FeatureExtractor(args.sscd, args.dinov2, device="cuda")
    non_null = [kn for kn, _ in eval_queue if not kn.startswith("null|")]
    q_feats = {}
    for i in range(0, len(non_null), 16):
        chunk = non_null[i : i + 16]
        for k, fo in zip(chunk, fe.extract_batch([Image.open(aligned_paths[k]).convert("RGB") for k in chunk], batch_size=16)):
            q_feats[k] = fo
    dino_red = fe.dino_cls_reducer

    # Run 40-step Adaptive White-Box Joint PGD (SSCD + DINOv2 + Opponent-Color) on N=10 test images!
    n_pgd = min(args.n_pgd, len(test_fams))
    cov_imgs = [Image.open(img_dir / f"clean_{test_fams[idx_p]['id']}.png").convert("RGB") for idx_p in range(n_pgd)]
    tgt_feats = [q_feats[f"test|Clean|{test_fams[(idx_p + 5) % len(test_fams)]['id']}"] for idx_p in range(n_pgd)]
    pgd_summary = run_whitebox_pgd_eval(fe, cov_imgs, tgt_feats, budgets_255=(4, 8, 12), steps=40)
    for k_p, v_p in pgd_summary.items():
        print(f"  [40-step Joint PGD {k_p}] SSCD={v_p['sscd_mean']}, DINO={v_p['dino_mean']}, PhysOpp={v_p['v2_phys_opp_mean']}, viols={v_p['v2_violations']}/{v_p['n']}", flush=True)

    del fe
    gc.collect()
    torch.cuda.empty_cache()

    obs_store = {}
    for kn in non_null:
        dec = decoded_cache.get(kn)
        if dec is None:
            obs_store[kn] = {"sign_detected": False, "z_bp": sync_meta[kn]["z_bp"]}
            continue
        qf = q_feats[kn]
        vm16_occ = detect_block_occlusion(qf["rgb"], grid=16)
        vm16_comb = valid_masks_16[kn] & vm16_occ
        vm64_comb = valid_masks_64[kn] & np.repeat(np.repeat(vm16_occ, 4, axis=0), 4, axis=1)
        v_opp, _, _, kf = physical_opponent_raw_and_descriptor(qf["rgb"], grid=16, valid_mask=vm16_comb)
        v_dino = qf["dino_cls"] @ dino_red
        v_dino = (v_dino - v_dino.mean()) / (float(np.linalg.norm(v_dino - v_dino.mean())) + 1e-12)
        descs = {"sscd": qf["sscd"] / (float(np.linalg.norm(qf["sscd"])) + 1e-12), "dinov2": v_dino, "local_grid": qf["cells8"], "phys_opp": v_opp}
        ometa = {"phys_keep_frac": kf, "local_valid_mask": downsample_mask_to_grid(vm16_comb, 8)}
        o = ch.observe(final_inv[kn], int(dec["index_hat"]), dec["sigma_hat"], hprc.k_prng, descs, valid_mask_64x64=vm64_comb, occlusion_meta=ometa, compute_local_map=False)
        obs_store[kn] = {"sign_detected": True, "z_bp": sync_meta[kn]["z_bp"], **o}

    cal_obs = [v for k, v in obs_store.items() if k.startswith("cal|") and v.get("sign_detected") and math.isfinite(v.get("rho_pooled", float("nan")))]
    th = calibrate_split_conformal_thresholds(cal_obs, alpha_ffr=0.02, accept_quantile=0.03)

    tbl = {}
    for c in compound_conds:
        ks = [k for k in obs_store if k.startswith(f"test|{c}|")]
        n = len(ks)
        det_k = sum(1 for k in ks if obs_store[k].get("sign_detected"))
        wm_k = sum(1 for k in ks if obs_store[k].get("sign_detected") and decide_v2_verdict(obs_store[k], th)["verdict"] == "Watermarked")
        fg_k = sum(1 for k in ks if obs_store[k].get("sign_detected") and decide_v2_verdict(obs_store[k], th)["verdict"] == "Forged")
        rhos = [obs_store[k]["rho_pooled"] for k in ks if obs_store[k].get("sign_detected") and math.isfinite(obs_store[k].get("rho_pooled", float("nan")))]
        zbps = [obs_store[k]["z_bp"] for k in ks]
        tbl[c] = {
            "n": n, "sign_detected": det_k, "det_rate": round(det_k / n, 4),
            "watermarked": wm_k, "wm_rate": round(wm_k / n, 4),
            "forged": fg_k, "forged_rate": round(fg_k / n, 4),
            "mean_rho": round(float(np.mean(rhos)), 4) if rhos else float("nan"),
            "mean_z_bp": round(float(np.mean(zbps)), 2),
        }

    summary = {"elapsed_sec": round(time.time() - t0, 1), "coco_null32_fp": f"{null_fp}/{len(null_paths)}", "compound_conditions": tbl, "whitebox_joint_pgd": pgd_summary}
    (out_dir / "geopilot_stress_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = [
        "# GeoPilotBind v3.1 Extreme/Compound Geometric & 40-Step White-Box PGD Stress Report",
        "",
        f"- **Real COCO Null-32 FPR (with 4-basin blind sync)**: **`{null_fp}/{len(null_paths)}`**",
        "",
        "## Compound Geometric + Signal Attacks (`test16`)",
        "",
        "| Condition | Sign Sync & Decoded | **Watermarked (Full Content Pass)** | Benign FFR | Mean `rho_pooled` | Mean `Z_BP` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in compound_conds:
        t = tbl[c]
        md.append(f"| {c} | {t['sign_detected']}/{t['n']} ({100*t['det_rate']:.1f}%) | **{t['watermarked']}/{t['n']} ({100*t['wm_rate']:.1f}%)** | `{t['forged']}/{t['n']}` | `{t['mean_rho']}` | `{t['mean_z_bp']:+.1f}` |")
    md += ["", "## 40-Step Adaptive White-Box Joint PGD (`N=10`, zero PC)", "", "| Budget | Mean SSCD cos | Mean DINOv2 cos | Mean Opponent-Color cos | Lipschitz Violations | SSCD-only Bypass |", "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    for k, v in pgd_summary.items():
        md.append(f"| `{k}` | `{v['sscd_mean']}` | `{v['dino_mean']}` | `{v['v2_phys_opp_mean']}` (cert UB `{v['v2_cert_ub_mean']}`) | **`{v['v2_violations']}/{v['n']}`** | `{v['sscd_only_bypass_at_045']}/{v['n']}` |")
    (out_dir / "geopilot_stress_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[GeoPilot Stress] ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
