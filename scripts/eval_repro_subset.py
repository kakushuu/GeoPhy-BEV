#!/usr/bin/env python3
"""One-command standalone reproducibility evaluator for GeoPhy-BEV (Release v1.0.0).

Reproduces the geographically blind agricultural benchmark results reported in the paper
(Val-Day, Val-Night, Far-Dark 22-32 m, 3-seed mean +/- std, and 54/54 paired Wilcoxon
signed-rank test with 95% bootstrap CI) directly from the downloaded Release v1.0.0
archives (`geophy-bev-checkpoints-v1.0.0.tar.gz` and `geophy-bev-repro-eval-v1.0.0.tar.gz`).

Runs cleanly on either CPU or CUDA GPU in < 15 seconds.

Usage:
    python scripts/eval_repro_subset.py \
        --repro-dir ./repro_eval \
        --checkpoints-dir ./checkpoints
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.traversability.geophy_bev import GeoPhyBEVNet, build_lidar_guided_image_grids_gpu
from src.traversability.vfm_bev_utils import bev_cell_centers_xy, evaluate_binary_segmentation


MODEL_SPECS = [
    ("b1_rgb_wvn_s2026", "rgb_only", "B1_RGB_WVN"),
    ("b1_rgb_wvn_s2027", "rgb_only", "B1_RGB_WVN"),
    ("b1_rgb_wvn_s2028", "rgb_only", "B1_RGB_WVN"),
    ("b2_lidar_pu_s2026", "lidar_only", "B2_LiDAR_PU"),
    ("b3_hdif_raw_s2026", "fusion", "B3_HDIF_Raw"),
    ("b4_nodistill_s2026", "fusion", "B4_Stage1_NoDistill"),
    ("b4_nodistill_s2027", "fusion", "B4_Stage1_NoDistill"),
    ("b4_nodistill_s2028", "fusion", "B4_Stage1_NoDistill"),
    ("b5_stage2_full_s2026", "fusion", "B5_GeoPhy_BEV"),
    ("b5_stage2_full_s2027", "fusion", "B5_GeoPhy_BEV"),
    ("b5_stage2_full_s2028", "fusion", "B5_GeoPhy_BEV"),
    ("b5_stage2_no_mstatic_s2026", "fusion", "Ablation_No_Mstatic"),
    ("b5_scratch_full_s2026", "fusion", "Ablation_ColdStart"),
]


def sha256_prefix16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


@torch.no_grad()
def infer_probs(
    ckpt_path: Path,
    modality: str,
    vfm_all: np.ndarray,
    npz: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 27,
) -> np.ndarray:
    model = GeoPhyBEVNet(
        modality=modality,
        vfm_in_dim=768,
        vfm_proj_dim=96,
        lidar_in_ch=8,
        lidar_proj_dim=64,
        emb_dim=96,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    K_t = torch.from_numpy(npz["K_out"].astype(np.float32)).to(device)
    C_eff_t = torch.from_numpy(npz["C_eff"].astype(np.float32)).to(device)

    n = len(npz["is_night"])
    probs = np.zeros((n, 128, 128), dtype=np.float32)
    use_amp = device.type == "cuda"

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        vfm = torch.from_numpy(np.array(vfm_all[s:e], dtype=np.float32, copy=True)).to(device)
        lid = torch.from_numpy(npz["lidar_bev_feats"][s:e].astype(np.float32)).to(device)
        fov = torch.from_numpy(npz["cam_fov_mask"][s:e].astype(np.float32)).unsqueeze(1).to(device)
        pn = torch.from_numpy(npz["ground_plane_normal"][s:e].astype(np.float32)).to(device)
        pc = torch.from_numpy(npz["ground_plane_center"][s:e].astype(np.float32)).to(device)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
            grid_g, grid_min, grid_max, fov_g = build_lidar_guided_image_grids_gpu(
                lid, K_t, C_eff_t, plane_n=pn, plane_c=pc
            )
            use_fov = fov if fov is not None else fov_g
            vfm_bev = model.lift_vfm_to_bev(vfm, grid_g, grid_min, grid_max, use_fov) if modality != "lidar_only" else None
            lid_in = lid if modality != "rgb_only" else None
            out = model.forward_from_bev(vfm_bev, lid_in, use_fov)
        probs[s:e] = out["trav_prob"][:, 0].float().cpu().numpy()

    return probs


def per_frame_auroc(probs: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> np.ndarray:
    scores = []
    for i in range(len(probs)):
        m = valid[i] > 0
        y = (gt[i][m] > 0).astype(np.int32)
        p = probs[i][m]
        if y.min() != y.max():
            scores.append(float(roc_auc_score(y, p)))
    return np.array(scores, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce GeoPhy-BEV geographically blind benchmark results.")
    ap.add_argument("--repro-dir", type=Path, default=ROOT / "repro_eval")
    ap.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    print(f"=== GeoPhy-BEV Reproducibility Evaluation (device={device}) ===")

    with np.load(args.repro_dir / "blind_val_81.npz") as z:
        npz = {k: z[k] for k in z.files}
    vfm_all = np.load(str(args.repro_dir / "blind_val_81_dinov2_vitb14_fp16.npy"), mmap_mode="r")

    is_night = npz["is_night"] > 0
    day_idx = np.where(~is_night)[0]
    night_idx = np.where(is_night)[0]
    gt = npz["road_bev_mask"]
    valid = npz["eval_valid_bev_mask"] > 0
    xx, _ = bev_cell_centers_xy()
    far_mask = valid[night_idx] & ((xx >= 22.0) & (xx < 32.0))[None, :, :]

    all_res = {}
    group_metrics: dict[str, list[dict]] = {}
    probs_cache: dict[str, np.ndarray] = {}

    header = f"{'Checkpoint':28s} | {'SHA256[:16]':16s} | {'Day IoU':7s} | {'Night IoU':9s} | {'Night AUC':9s} | {'Far-Dark IoU':12s}"
    print(header)
    print("-" * len(header))

    for cid, modality, group in MODEL_SPECS:
        ckpt_path = args.checkpoints_dir / f"{cid}.pt"
        if not ckpt_path.exists():
            print(f"[SKIP] Missing {ckpt_path}")
            continue
        sha16 = sha256_prefix16(ckpt_path)
        probs = infer_probs(ckpt_path, modality, vfm_all, npz, device)
        probs_cache[cid] = probs

        m_day = evaluate_binary_segmentation(probs[day_idx], gt[day_idx], valid[day_idx])
        m_night = evaluate_binary_segmentation(probs[night_idx], gt[night_idx], valid[night_idx])
        m_far = evaluate_binary_segmentation(probs[night_idx], gt[night_idx], far_mask)

        row = {
            "sha256_prefix16": sha16,
            "val_day_best_iou": m_day["best_iou"],
            "val_day_auroc": m_day["auroc"],
            "val_night_best_iou": m_night["best_iou"],
            "val_night_iou05": m_night["iou_05"],
            "val_night_auroc": m_night["auroc"],
            "far_dark_22_32m_auroc": m_far["auroc"],
            "far_dark_22_32m_best_iou": m_far["best_iou"],
        }
        all_res[cid] = row
        group_metrics.setdefault(group, []).append(row)
        print(
            f"{cid:28s} | {sha16:16s} | {m_day['best_iou']:7.4f} | "
            f"{m_night['best_iou']:9.4f} | {m_night['auroc']:9.4f} | {m_far['best_iou']:12.4f}"
        )

    print("\n=== 3-Seed Summary (Mean +/- Sample Std, ddof=1) ===")
    summary_3seed = {}
    for gname in ("B1_RGB_WVN", "B4_Stage1_NoDistill", "B5_GeoPhy_BEV"):
        rows = group_metrics.get(gname, [])
        if not rows:
            continue
        s = {}
        for k in ("val_day_best_iou", "val_night_best_iou", "val_night_auroc", "far_dark_22_32m_auroc", "far_dark_22_32m_best_iou"):
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            ddof = 1 if len(vals) > 1 else 0
            s[k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=ddof)), 4)}
        summary_3seed[gname] = s
        print(
            f"  {gname:22s}: Day IoU = {s['val_day_best_iou']['mean']:.3f} +/- {s['val_day_best_iou']['std']:.3f} | "
            f"Night IoU = {s['val_night_best_iou']['mean']:.3f} +/- {s['val_night_best_iou']['std']:.3f} | "
            f"Night AUC = {s['val_night_auroc']['mean']:.3f} +/- {s['val_night_auroc']['std']:.3f} | "
            f"Far-Dark IoU = {s['far_dark_22_32m_best_iou']['mean']:.3f} +/- {s['far_dark_22_32m_best_iou']['std']:.3f}"
        )

    paired_stats = {}
    if "b5_stage2_full_s2026" in probs_cache and "b4_nodistill_s2026" in probs_cache:
        auc_b5 = per_frame_auroc(probs_cache["b5_stage2_full_s2026"][night_idx], gt[night_idx], valid[night_idx])
        auc_b4 = per_frame_auroc(probs_cache["b4_nodistill_s2026"][night_idx], gt[night_idx], valid[night_idx])
        diff = auc_b5 - auc_b4
        wins = int((diff > 0).sum())
        stat = wilcoxon(diff, alternative="greater")
        rng = np.random.default_rng(2026)
        boot = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(1000)])
        ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        paired_stats = {
            "n_night_frames": len(diff),
            "wins": wins,
            "mean_delta_auroc": round(float(diff.mean()), 4),
            "bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "wilcoxon_p": float(stat.pvalue),
        }
        print(
            f"\n=== Paired Blind-Night Significance (GeoPhy-BEV vs Stage-1 B4, n={len(diff)}) ===\n"
            f"  Wins: {wins}/{len(diff)} | Mean ΔAUROC: +{diff.mean():.4f} | "
            f"95% Bootstrap CI: [+{ci_lo:.4f}, +{ci_hi:.4f}] | Wilcoxon p = {stat.pvalue:.2e}"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"per_checkpoint": all_res, "summary_3seed": summary_3seed, "paired_night": paired_stats}, indent=2) + "\n"
        )
        print(f"\nSaved JSON report -> {args.out_json}")


if __name__ == "__main__":
    main()
