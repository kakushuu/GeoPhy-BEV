#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 3 Unified Trainer & Frozen Dual-Axis Evaluator for GeoPhy-BEV & All SOTA Baselines.

Supported variants (identical split, identical sampler, identical frozen evaluator):
  - b1_rgb_wvn:         RGB-only frozen DINOv2 + Ground IPM + nnPU/Proto/Physics
  - b2_lidar_pu:        LiDAR-only 8-ch BEV + nnPU/Proto/Physics
  - b3_hdif_fullband:   Fusion trained on raw HDIF full-band RMS (no bandpass, no gyro stability)
  - b4_ours_no_distill: Dual-elevation LiDAR-guided DINOv2-BEV + Reliability-gated Fusion + Bandpass/Gyro Physics
  - b5_ours_full:       B4 + Geo-Paired, LiDAR-Gated (M_static) Two-Stage Day->Night BEV Distillation
  - b5_no_mstatic:      Ablation of B5 WITHOUT M_static dynamic-obstacle gate

Strict Compliance Guards:
  1. Physical GPU strictly restricted to {2, 3, 4, 5, 6} (NEVER GPU 0 or GPU 1).
  2. Training uses ONLY spatial_split == 'train' frames (ZERO Val/Buffer/Test/CVAT labels).
  3. Checkpoint selection uses ONLY self-supervised Spatial-Val score (ZERO CVAT selection leakage).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.traversability.geophy_bev import (
    GeoPhyBEVNet,
    build_lidar_guided_image_grids_gpu,
    compute_heteroscedastic_physics_loss,
    compute_lidar_gated_d2n_distillation_loss,
    compute_nnpu_and_hardneg_loss,
    compute_prototype_contrastive_loss,
    joint_bev_spatial_augment,
)
from src.traversability.physics_supervision import BEV_H, BEV_W, static_mounting_matrix
from src.traversability.vfm_bev_utils import (
    DEFAULT_MOUNT_PITCH_DEG,
    DEFAULT_MOUNT_ROLL_DEG,
    bev_cell_centers_xy,
    compute_day_to_night_bev_warp,
    evaluate_binary_segmentation,
    evaluate_physics_regression,
)

DEFAULT_PHASE1_ROOT = Path("./data/agri_trav_phase1")


def enforce_allowed_gpu_rule():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.strip():
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be explicitly set within {2,3,4,5,6}!")
    devs = [int(x.strip()) for x in vis.split(",") if x.strip()]
    if not devs or any(d not in (2, 3, 4, 5, 6) for d in devs):
        raise RuntimeError(f"Forbidden physical GPU in CUDA_VISIBLE_DEVICES={vis!r}! Allowed: 2..6 only.")
    return devs


def seed_everything(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PreloadedPhase1Store:
    """Preloads all 33 bags' compressed BEV .npz into RAM (~650 MB) + zero-copy DINOv2 memmap."""

    def __init__(self, phase1_root: Path):
        t0 = time.time()
        self.root = phase1_root
        self.kfs = json.loads((phase1_root / "phase1_keyframe_index.json").read_text())
        self.p1_rep = json.loads((phase1_root / "validation_report/phase1_validation_report.json").read_text())
        self.vfm_mm = np.load(str(phase1_root / "vfm_cache/phase1_dinov2_vitb14_fp16.npy"), mmap_mode="r")

        self.bags: dict[str, dict[str, np.ndarray]] = {}
        unique_bags = sorted({r["bag"] for r in self.kfs})
        keys_to_load = (
            "K_out",
            "utm_xyz",
            "quat_fixed",
            "lidar_bev_feats",
            "pos_mask",
            "hard_neg_mask",
            "unlabeled_mask",
            "cam_fov_mask",
            "phys_valid_mask",
            "rough_bp_map",
            "gyro_map",
            "full_rms_map",
        )
        for b in unique_bags:
            with np.load(phase1_root / "bags" / b / "keyframes_bev.npz") as z:
                self.bags[b] = {k: z[k] for k in keys_to_load}
            raw_hdif_p = phase1_root / "bags" / b / "hdif_raw_map.npz"
            if raw_hdif_p.exists():
                with np.load(raw_hdif_p) as hz:
                    self.bags[b]["full_rms_raw_mps2_map"] = hz["full_rms_raw_mps2_map"]

        self.K_out = self.bags[unique_bags[0]]["K_out"].astype(np.float32)

        # Compute STRICTLY TRAIN-ONLY robust p05/p95 normalization bounds for bp_norm, gyro_norm, full_rms_norm, and raw HDIF m/s^2
        q_rep = self.p1_rep["train_only_norm_quantiles"]
        self.bp_p05, self.bp_p95 = float(q_rep["roughness_bp_norm_p05_p50_p95"][0]), float(q_rep["roughness_bp_norm_p05_p50_p95"][2])
        self.gy_p05, self.gy_p95 = float(q_rep["stability_gyro_norm_p05_p50_p95"][0]), float(q_rep["stability_gyro_norm_p05_p50_p95"][2])

        tr_full = [
            float(r["roughness_full_norm"])
            for r in self.kfs
            if r["spatial_split"] == "train" and r["ego_is_moving"] and r.get("roughness_full_norm") is not None
        ]
        self.fl_p05, self.fl_p95 = float(np.percentile(tr_full, 5)), float(np.percentile(tr_full, 95))
        hb_p = phase1_root / "hdif_raw_norm_bounds.json"
        if hb_p.exists():
            hb = json.loads(hb_p.read_text())["hdif_raw_full_mps2_p05_p50_p95"]
            self.raw_fl_p05, self.raw_fl_p95 = float(hb[0]), float(hb[2])
        else:
            self.raw_fl_p05, self.raw_fl_p95 = 0.12, 1.05
        print(
            f"[STORE] Preloaded {len(unique_bags)} bags ({len(self.kfs)} keyframes) in {time.time()-t0:.1f}s | "
            f"Train norm bp=[{self.bp_p05:.4f},{self.bp_p95:.4f}] gy=[{self.gy_p05:.4f},{self.gy_p95:.4f}] "
            f"full=[{self.fl_p05:.4f},{self.fl_p95:.4f}] raw_hdif=[{self.raw_fl_p05:.4f},{self.raw_fl_p95:.4f}]",
            flush=True,
        )

    def fetch_item(self, global_idx: int, hdif_mode: str = "none") -> dict[str, np.ndarray]:
        r = self.kfs[global_idx]
        b = self.bags[r["bag"]]
        k = int(r["kf_idx"])

        vfm = np.array(self.vfm_mm[global_idx], dtype=np.float16, copy=True)
        lid = b["lidar_bev_feats"][k].astype(np.float32)
        pos = b["pos_mask"][k].astype(np.float32)[None, :, :]
        hneg = b["hard_neg_mask"][k].astype(np.float32)[None, :, :]
        ul = b["unlabeled_mask"][k].astype(np.float32)[None, :, :]
        fov = b["cam_fov_mask"][k].astype(np.float32)[None, :, :]
        pval = b["phys_valid_mask"][k].astype(np.float32)[None, :, :]

        bp_raw = b["rough_bp_map"][k].astype(np.float32)
        gy_raw = b["gyro_map"][k].astype(np.float32)
        fl_raw = b["full_rms_map"][k].astype(np.float32)

        if hdif_mode == "raw_mps2":
            rf_raw = b["full_rms_raw_mps2_map"][k].astype(np.float32)
            c0 = np.clip((rf_raw - self.raw_fl_p05) / max(self.raw_fl_p95 - self.raw_fl_p05, 1e-6), 0.0, 1.8)
            fin_src = rf_raw
        elif hdif_mode == "norm_full":
            c0 = np.clip((fl_raw - self.fl_p05) / max(self.fl_p95 - self.fl_p05, 1e-6), 0.0, 1.8)
            fin_src = fl_raw
        else:
            c0 = np.clip((bp_raw - self.bp_p05) / max(self.bp_p95 - self.bp_p05, 1e-6), 0.0, 1.8)
            fin_src = bp_raw
        c1 = np.clip((gy_raw - self.gy_p05) / max(self.gy_p95 - self.gy_p05, 1e-6), 0.0, 1.8)
        phys_norm = np.stack([np.nan_to_num(c0, nan=0.0), np.nan_to_num(c1, nan=0.0)], axis=0).astype(np.float32)
        fin_ok = np.isfinite(fin_src) & np.isfinite(gy_raw)
        pval = pval * fin_ok.astype(np.float32)[None, :, :]

        return {
            "global_idx": global_idx,
            "vfm": vfm,
            "lidar": lid,
            "pos": pos,
            "hneg": hneg,
            "ul": ul,
            "fov": fov,
            "pval": pval,
            "phys_norm": phys_norm,
            "bp_raw": np.nan_to_num(bp_raw, nan=-1.0).astype(np.float32),
            "gy_raw": np.nan_to_num(gy_raw, nan=-1.0).astype(np.float32),
        }


class Phase1FrameDataset(Dataset):
    def __init__(self, store: PreloadedPhase1Store, indices: list[int], hdif_mode: str = "none"):
        self.store = store
        self.indices = indices
        self.hdif_mode = hdif_mode

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        return self.store.fetch_item(self.indices[i], hdif_mode=self.hdif_mode)


class GeoPairedDayNightDataset(Dataset):
    """Strictly Train-only geo-paired Night <-> Day BEV distillation dataset with precomputed SE(2) warp grids."""

    def __init__(self, store: PreloadedPhase1Store, pairs_json_path: Path):
        t0 = time.time()
        self.store = store
        raw = json.loads(pairs_json_path.read_text())
        assert raw.get("strictly_train_only") is True
        self.entries = []

        for pr in raw["pairs"]:
            ngi = int(pr["night_global_idx"])
            assert store.kfs[ngi]["spatial_split"] == "train", "Non-train night frame in distillation!"
            nb = store.bags[pr["night_bag"]]
            nk = int(pr["night_kf_idx"])
            n_pos, n_quat, n_fov = nb["utm_xyz"][nk], nb["quat_fixed"][nk], nb["cam_fov_mask"][nk]

            teachers = []
            for dt in pr["day_teachers"]:
                dgi = int(dt["day_global_idx"])
                assert store.kfs[dgi]["spatial_split"] == "train", "Non-train day teacher in distillation!"
                db = store.bags[dt["day_bag"]]
                dk = int(dt["day_kf_idx"])
                w = compute_day_to_night_bev_warp(
                    db["utm_xyz"][dk], db["quat_fixed"][dk], n_pos, n_quat,
                    day_cam_fov=db["cam_fov_mask"][dk], night_cam_fov=n_fov,
                )
                teachers.append({
                    "day_global_idx": dgi,
                    "grid_norm": w["grid_norm"].astype(np.float32),
                    "overlap_mask": w["valid_mask"].astype(np.float32)[None, :, :],
                    "is_same_dir": bool(dt["direction_type"] == "same"),
                })
            if teachers:
                self.entries.append({"night_global_idx": ngi, "teachers": teachers})
        print(f"[D2N-PAIRS] Precomputed warps for {len(self.entries)} strictly Train-only Night->Day pairs in {time.time()-t0:.1f}s", flush=True)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        e = self.entries[idx]
        # Randomly pick among top-3 spatially paired daytime teachers for natural viewpoint/illumination diversity
        t_sel = e["teachers"][random.randrange(len(e["teachers"]))]
        n_item = self.store.fetch_item(e["night_global_idx"], hdif_mode="none")
        d_item = self.store.fetch_item(t_sel["day_global_idx"], hdif_mode="none")
        return {
            "n_vfm": n_item["vfm"],
            "n_lidar": n_item["lidar"],
            "n_fov": n_item["fov"],
            "n_hneg": n_item["hneg"],
            "d_vfm": d_item["vfm"],
            "d_lidar": d_item["lidar"],
            "d_fov": d_item["fov"],
            "warp_grid": t_sel["grid_norm"],
            "overlap_mask": t_sel["overlap_mask"],
            "is_same_dir": t_sel["is_same_dir"],
        }


def forward_inference_batch(
    model: GeoPhyBEVNet,
    vfm: torch.Tensor,
    lidar: torch.Tensor,
    fov: torch.Tensor,
    K_t: torch.Tensor,
    C_eff_t: torch.Tensor,
    plane_n: torch.Tensor | None = None,
    plane_c: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    grid_g, grid_min, grid_max, fov_g = build_lidar_guided_image_grids_gpu(
        lidar, K_t, C_eff_t, plane_n=plane_n, plane_c=plane_c
    )
    use_fov = fov if fov is not None else fov_g
    vfm_bev = model.lift_vfm_to_bev(vfm, grid_g, grid_min, grid_max, use_fov) if model.modality != "lidar_only" else None
    lid_in = lidar if model.modality != "rgb_only" else None
    return model.forward_from_bev(vfm_bev, lid_in, use_fov)


@torch.no_grad()
def evaluate_spatial_val_selfsup(
    model: GeoPhyBEVNet,
    store: PreloadedPhase1Store,
    val_loader: DataLoader,
    K_t: torch.Tensor,
    C_eff_t: torch.Tensor,
    device: torch.device,
    hdif_mode: str = "none",
    full_metrics: bool = False,
) -> dict:
    """Zero-leakage Axis-B evaluation on Spatial-Val (1,996 frames; ZERO CVAT labels touched!)."""
    model.eval()
    # Collect per-lighting Pos/HardNeg scores and footprint roughness predictions
    trav_y = {"all": [], "day": [], "night": []}
    trav_p = {"all": [], "day": [], "night": []}
    bp_pred_list = {"all": [], "day": [], "night": []}
    bp_gt_list = {"all": [], "day": [], "night": []}
    gy_pred_list, gy_gt_list = [], []
    frame_terrain_preds: dict[str, list[float]] = {}

    scale_lo = store.raw_fl_p05 if hdif_mode == "raw_mps2" else (store.fl_p05 if hdif_mode == "norm_full" else store.bp_p05)
    scale_hi = store.raw_fl_p95 if hdif_mode == "raw_mps2" else (store.fl_p95 if hdif_mode == "norm_full" else store.bp_p95)

    for batch in val_loader:
        vfm = batch["vfm"].to(device, dtype=torch.float32, non_blocking=True)
        lidar = batch["lidar"].to(device, non_blocking=True)
        fov = batch["fov"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            out = forward_inference_batch(model, vfm, lidar, fov, K_t, C_eff_t)

        prob = out["trav_prob"][:, 0].float().cpu().numpy()
        p_c0 = (scale_lo + out["phys_mean"][:, 0].float().cpu().numpy() * (scale_hi - scale_lo))
        p_c1 = (store.gy_p05 + out["phys_mean"][:, 1].float().cpu().numpy() * (store.gy_p95 - store.gy_p05))

        pos_m = batch["pos"][:, 0].numpy() > 0.5
        hn_m = batch["hneg"][:, 0].numpy() > 0.5
        pv_m = batch["pval"][:, 0].numpy() > 0.5
        bp_gt = batch["bp_raw"].numpy()
        gy_gt = batch["gy_raw"].numpy()
        gidxs = batch["global_idx"].numpy()

        for b_i, gi in enumerate(gidxs):
            rec = store.kfs[int(gi)]
            lt = rec["lighting"]
            tc = rec["terrain_class"]
            buckets = ["all"] + ([lt] if lt in ("day", "night") else [])

            # Pos vs HardNeg discrimination (subsample max 256 per frame for ultra-fast exact AUROC)
            p_pos = prob[b_i][pos_m[b_i]]
            p_neg = prob[b_i][hn_m[b_i]]
            if len(p_pos) > 0 and len(p_neg) > 0:
                sp = p_pos[::max(1, len(p_pos) // 128)]
                sn = p_neg[::max(1, len(p_neg) // 128)]
                yy = np.concatenate([np.ones(len(sp), dtype=np.uint8), np.zeros(len(sn), dtype=np.uint8)])
                pp = np.concatenate([sp, sn])
                for bk in buckets:
                    trav_y[bk].append(yy)
                    trav_p[bk].append(pp)

            # Continuous IMU physics accuracy inside traversed footprint
            ok_bp = pv_m[b_i] & (bp_gt[b_i] >= 0.0)
            if ok_bp.sum() >= 20:
                pr_sub = p_c0[b_i][ok_bp][::max(1, int(ok_bp.sum()) // 128)]
                gt_sub = bp_gt[b_i][ok_bp][::max(1, int(ok_bp.sum()) // 128)]
                for bk in buckets:
                    bp_pred_list[bk].append(pr_sub)
                    bp_gt_list[bk].append(gt_sub)
                frame_terrain_preds.setdefault(tc, []).append(float(np.median(p_c0[b_i][ok_bp])))

            ok_gy = pv_m[b_i] & (gy_gt[b_i] >= 0.0)
            if ok_gy.sum() >= 20:
                gy_pred_list.append(p_c1[b_i][ok_gy][::max(1, int(ok_gy.sum()) // 128)])
                gy_gt_list.append(gy_gt[b_i][ok_gy][::max(1, int(ok_gy.sum()) // 128)])

    res: dict = {}
    for bk in ("all", "day", "night"):
        if trav_y[bk]:
            yy = np.concatenate(trav_y[bk])
            pp = np.concatenate(trav_p[bk])
            res[f"pos_hneg_{bk}"] = {
                "auroc": round(float(roc_auc_score(yy, pp)), 4),
                "auprc": round(float(average_precision_score(yy, pp)), 4),
            }
        if bp_pred_list[bk]:
            pr = np.concatenate(bp_pred_list[bk])
            gt = np.concatenate(bp_gt_list[bk])
            res[f"roughness_bp_{bk}"] = evaluate_physics_regression(pr, gt, np.ones(len(pr), dtype=bool))

    if gy_pred_list:
        pr = np.concatenate(gy_pred_list)
        gt = np.concatenate(gy_gt_list)
        res["stability_gyro_all"] = evaluate_physics_regression(pr, gt, np.ones(len(pr), dtype=bool))

    # Cross-terrain roughness ranking AUROC strictly on Spatial-Val frames!
    terrain_auroc = {}
    if "FTT" in frame_terrain_preds:
        ftt_vals = np.array(frame_terrain_preds["FTT"])
        for smooth_name, smooth_keys in (("FTT_vs_NH", ["NH"]), ("FTT_vs_BR", ["BR"]), ("FTT_vs_Paved_NH_BR", ["NH", "BR"])):
            sv = np.concatenate([np.array(frame_terrain_preds[k]) for k in smooth_keys if k in frame_terrain_preds]) if any(k in frame_terrain_preds for k in smooth_keys) else np.empty(0)
            if len(sv) >= 10:
                y_t = np.concatenate([np.ones(len(ftt_vals)), np.zeros(len(sv))])
                p_t = np.concatenate([ftt_vals, sv])
                terrain_auroc[smooth_name] = round(float(roc_auc_score(y_t, p_t)), 4)
    res["val_terrain_ranking_auroc"] = terrain_auroc

    # Composite purely self-supervised checkpoint selection score (ZERO CVAT labels!)
    au_n = res.get("pos_hneg_night", {}).get("auroc", 0.5)
    au_d = res.get("pos_hneg_day", {}).get("auroc", 0.5)
    sp_bp = max(0.0, res.get("roughness_bp_all", {}).get("spearman_r") or 0.0)
    res["selfsup_selection_score"] = round(float(0.45 * au_n + 0.30 * au_d + 0.25 * sp_bp), 4)
    return res


@torch.no_grad()
def evaluate_frozen_cvat_benchmark(
    model: GeoPhyBEVNet,
    store: PreloadedPhase1Store,
    K_t: torch.Tensor,
    C_eff_t: torch.Tensor,
    device: torch.device,
    hdif_mode: str = "none",
    save_qual_path: Path | None = None,
) -> dict:
    """Frozen Axis-A Evaluation on 888 Human-Annotated CVAT road_surface frames (ZERO training exposure!)."""
    model.eval()
    ev_dir = store.root / "eval_benchmark"
    ev_idx = json.loads((ev_dir / "cvat_eval_index.json").read_text())
    ev_frames = ev_idx["frames"]
    with np.load(ev_dir / "cvat_eval_dataset.npz") as z:
        ev_npz = {k: z[k] for k in z.files}
    ev_vfm_mm = np.load(str(store.root / "vfm_cache/eval_cvat_dinov2_vitb14_fp16.npy"), mmap_mode="r")

    n_ev = len(ev_frames)
    probs_all = np.zeros((n_ev, BEV_H, BEV_W), dtype=np.float32)
    rough_all = np.zeros((n_ev, BEV_H, BEV_W), dtype=np.float32)
    unc_all = np.zeros((n_ev, BEV_H, BEV_W), dtype=np.float32)

    scale_lo = store.raw_fl_p05 if hdif_mode == "raw_mps2" else (store.fl_p05 if hdif_mode == "norm_full" else store.bp_p05)
    scale_hi = store.raw_fl_p95 if hdif_mode == "raw_mps2" else (store.fl_p95 if hdif_mode == "norm_full" else store.bp_p95)

    bs = 32
    for s in range(0, n_ev, bs):
        e = min(s + bs, n_ev)
        vfm = torch.from_numpy(np.array(ev_vfm_mm[s:e], dtype=np.float32, copy=True)).to(device)
        lid = torch.from_numpy(ev_npz["lidar_bev_feats"][s:e].astype(np.float32)).to(device)
        fov = torch.from_numpy(ev_npz["cam_fov_mask"][s:e].astype(np.float32)).unsqueeze(1).to(device)
        pn = torch.from_numpy(ev_npz["ground_plane_normal"][s:e].astype(np.float32)).to(device)
        pc = torch.from_numpy(ev_npz["ground_plane_center"][s:e].astype(np.float32)).to(device)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            out = forward_inference_batch(model, vfm, lid, fov, K_t, C_eff_t, plane_n=pn, plane_c=pc)
        probs_all[s:e] = out["trav_prob"][:, 0].float().cpu().numpy()
        rough_all[s:e] = scale_lo + out["phys_mean"][:, 0].float().cpu().numpy() * (scale_hi - scale_lo)
        unc_all[s:e] = np.exp(0.5 * out["phys_logvar"][:, 0].float().cpu().numpy())

    gt_road = ev_npz["road_bev_mask"]
    ev_valid = ev_npz["eval_valid_bev_mask"] > 0
    xx, _ = bev_cell_centers_xy()

    subsets = {
        "all_day": [i for i, m in enumerate(ev_frames) if m["lighting"] == "day"],
        "all_night": [i for i, m in enumerate(ev_frames) if m["lighting"] == "night"],
        "val_day": [i for i, m in enumerate(ev_frames) if m["spatial_split"] == "val" and m["lighting"] == "day"],
        "val_night": [i for i, m in enumerate(ev_frames) if m["spatial_split"] == "val" and m["lighting"] == "night"],
    }

    res = {}
    for name, idxs in subsets.items():
        if not idxs:
            continue
        ii = np.array(idxs, dtype=np.int32)
        m = evaluate_binary_segmentation(probs_all[ii], gt_road[ii], ev_valid[ii])
        m["n_frames"] = len(idxs)
        res[name] = m

    # Range-stratified Night evaluation (near 4.5-12m headlights vs mid 12-22m vs far 22-32m pitch-black!)
    range_res = {}
    for sname in ("val_night", "all_night"):
        idxs = subsets[sname]
        if not idxs:
            continue
        ii = np.array(idxs, dtype=np.int32)
        range_res[sname] = {}
        for lo, hi, rlbl in ((4.5, 12.0, "near_4.5_12m"), (12.0, 22.0, "mid_12_22m"), (22.0, 32.0, "far_22_32m")):
            rm = ev_valid[ii] & ((xx >= lo) & (xx < hi))[None, :, :]
            range_res[sname][rlbl] = evaluate_binary_segmentation(probs_all[ii], gt_road[ii], rm)
    res["night_by_range"] = range_res

    # Save qualitative predictions on 6 fixed canonical frames (2 Val-Day + 2 Val-Night + 2 Pitch-Black Night!)
    if save_qual_path is not None:
        val_d = subsets["val_day"]
        val_n = subsets["val_night"]
        dark_farm = [i for i, m in enumerate(ev_frames) if m["bag"] == "rosbag2_2026_01_15-17_47_40"]
        dark_vill = [i for i, m in enumerate(ev_frames) if m["bag"] == "rosbag2_2026_01_15-17_58_15"]
        q_idxs = []
        if len(val_d) >= 2: q_idxs.extend([val_d[len(val_d) // 4], val_d[3 * len(val_d) // 4]])
        if len(val_n) >= 2: q_idxs.extend([val_n[len(val_n) // 5], val_n[3 * len(val_n) // 5]])
        if dark_farm: q_idxs.append(dark_farm[len(dark_farm) // 2])
        if dark_vill: q_idxs.append(dark_vill[len(dark_vill) // 2])
        q_arr = np.array(q_idxs, dtype=np.int32)
        np.savez_compressed(
            save_qual_path,
            eval_idxs=q_arr,
            trav_prob=probs_all[q_arr],
            rough_pred=rough_all[q_arr],
            unc_pred=unc_all[q_arr],
        )

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variant",
        required=True,
        choices=[
            "b1_rgb_wvn",
            "b2_lidar_pu",
            "b3_hdif_fullband",
            "b3_hdif_raw",
            "b4_ours_no_distill",
            "b5_ours_full",
            "b5_no_mstatic",
            "b5_b4teacher_only",
            "b5_stage2_full",
            "b5_stage2_no_mstatic",
        ],
    )
    ap.add_argument("--run-name", default="")
    ap.add_argument("--phase1-root", default=str(DEFAULT_PHASE1_ROOT))
    ap.add_argument("--out-root", default=str(DEFAULT_PHASE1_ROOT / "phase3_runs"))
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--teacher-ckpt", default="")
    ap.add_argument("--vfm-teacher-ckpt", default="")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--steps-per-epoch", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--pair-batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    devs = enforce_allowed_gpu_rule()
    seed_everything(args.seed)
    device = torch.device("cuda:0")
    t_start = time.time()

    run_name = args.run_name if args.run_name else args.variant
    run_dir = Path(args.out_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== PHASE 3/4 RUN: {run_name} ({args.variant}, seed={args.seed}) | GPU={devs} ({torch.cuda.get_device_name(0)}) -> {run_dir} ===", flush=True)

    p1 = Path(args.phase1_root)
    store = PreloadedPhase1Store(p1)

    ad = json.loads((ROOT / "outputs/reports/audit_details.json").read_text())
    cal_params = next(x["calibration"]["parameters"] for x in ad if x.get("calibration", {}).get("parameters"))
    D_mount = static_mounting_matrix(DEFAULT_MOUNT_PITCH_DEG, DEFAULT_MOUNT_ROLL_DEG)
    C_eff_np = (D_mount @ np.array(cal_params["cam2ego"], dtype=np.float64)).astype(np.float32)
    K_t = torch.from_numpy(store.K_out).to(device)
    C_eff_t = torch.from_numpy(C_eff_np).to(device)

    # Variant configuration
    hdif_mode = "none"
    is_stage2 = False
    if args.variant == "b1_rgb_wvn":
        modality, use_d2n, use_mstatic = "rgb_only", False, False
    elif args.variant == "b2_lidar_pu":
        modality, use_d2n, use_mstatic = "lidar_only", False, False
    elif args.variant == "b3_hdif_fullband":
        modality, hdif_mode, use_d2n, use_mstatic = "fusion", "norm_full", False, False
    elif args.variant == "b3_hdif_raw":
        modality, hdif_mode, use_d2n, use_mstatic = "fusion", "raw_mps2", False, False
    elif args.variant == "b4_ours_no_distill":
        modality, use_d2n, use_mstatic = "fusion", False, False
    elif args.variant == "b5_ours_full":
        modality, use_d2n, use_mstatic = "fusion", True, True
    elif args.variant == "b5_no_mstatic":
        modality, use_d2n, use_mstatic = "fusion", True, False
    elif args.variant == "b5_b4teacher_only":
        modality, use_d2n, use_mstatic = "fusion", True, True
    elif args.variant == "b5_stage2_full":
        modality, use_d2n, use_mstatic, is_stage2 = "fusion", True, True, True
    elif args.variant == "b5_stage2_no_mstatic":
        modality, use_d2n, use_mstatic, is_stage2 = "fusion", True, False, True
    else:
        raise ValueError(args.variant)
    use_hdif = hdif_mode != "none"

    # Build STRICT Train & Spatial-Val index lists (ZERO buffer, ZERO test, ZERO CVAT!)
    train_idxs = [i for i, r in enumerate(store.kfs) if r["spatial_split"] == "train"]
    val_idxs = [i for i, r in enumerate(store.kfs) if r["spatial_split"] == "val"]
    assert len(train_idxs) == 9275 and len(val_idxs) == 1996

    # Identical 3x Night balancing across ALL variants (fair apples-to-apples!)
    sample_weights = [3.0 if store.kfs[i]["lighting"] == "night" else 1.0 for i in train_idxs]
    n_samples_epoch = args.steps_per_epoch * args.batch_size
    sampler = WeightedRandomSampler(sample_weights, num_samples=n_samples_epoch, replacement=True)

    train_ds = Phase1FrameDataset(store, train_idxs, hdif_mode=hdif_mode)
    val_ds = Phase1FrameDataset(store, val_idxs, hdif_mode=hdif_mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    # Instantiate model (optionally warm-started from Stage-1 B4 checkpoint!)
    model = GeoPhyBEVNet(modality=modality, vfm_in_dim=768, vfm_proj_dim=96, lidar_in_ch=8, lidar_proj_dim=64, emb_dim=96).to(device)
    if args.init_ckpt:
        ic_p = Path(args.init_ckpt)
        assert ic_p.exists(), f"Missing init checkpoint: {ic_p}"
        ic = torch.load(ic_p, map_location=device)
        model.load_state_dict(ic["model_state"])
        print(f"[WARM-START] Initialized student weights from Stage-1 {ic_p} (val_score={ic.get('val_score')})", flush=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] {run_name} modality={modality} params={n_params/1e6:.2f}M | hdif_mode={hdif_mode} | d2n={use_d2n} (m_static={use_mstatic}, stage2={is_stage2})", flush=True)

    teacher = None
    vfm_teacher = None
    pair_loader = None
    if use_d2n:
        t_path = Path(args.teacher_ckpt) if args.teacher_ckpt else (Path(args.out_root) / "b4_ours_no_distill/best.pt")
        assert t_path.exists(), f"Missing frozen Daytime Teacher checkpoint: {t_path}"
        teacher = GeoPhyBEVNet(modality="fusion", vfm_in_dim=768, vfm_proj_dim=96, lidar_in_ch=8, lidar_proj_dim=64, emb_dim=96).to(device)
        ckpt_t = torch.load(t_path, map_location=device)
        teacher.load_state_dict(ckpt_t["model_state"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        # Optional Daytime VFM Semantic Teacher (B1, strictly daytime-trained) for wide-road visual semantic transfer!
        if args.vfm_teacher_ckpt:
            vt_path = Path(args.vfm_teacher_ckpt)
            assert vt_path.exists(), f"Missing VFM teacher checkpoint: {vt_path}"
            vfm_teacher = GeoPhyBEVNet(modality="rgb_only", vfm_in_dim=768, vfm_proj_dim=96, lidar_in_ch=8, lidar_proj_dim=64, emb_dim=96).to(device)
            ckpt_vt = torch.load(vt_path, map_location=device)
            vfm_teacher.load_state_dict(ckpt_vt["model_state"])
            vfm_teacher.eval()
            for p in vfm_teacher.parameters():
                p.requires_grad_(False)
            print(f"[VFM-TEACHER] Loaded frozen Daytime VFM Semantic Teacher from {vt_path}", flush=True)

        pair_ds = GeoPairedDayNightDataset(store, p1 / "train_day_night_pairs.json")
        pair_loader = DataLoader(pair_ds, batch_size=args.pair_batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[TEACHER] Loaded frozen Daytime Teacher from {t_path} (val_score={ckpt_t.get('val_score')})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler()

    active_phys_ch = (0,) if use_hdif else (0, 1)
    best_score = -1.0
    best_epoch = -1
    history = []

    pair_iter = iter(pair_loader) if pair_loader is not None else None

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        acc = {"loss": 0.0, "pu": 0.0, "proto": 0.0, "phys": 0.0, "d2n": 0.0, "blk": 0.0}
        n_steps = 0

        # Smooth 3-epoch linear warm-up for Day->Night distillation weight
        d2n_scale = min(1.0, epoch / 3.0) * 0.85 if use_d2n else 0.0

        for batch in train_loader:
            vfm = batch["vfm"].to(device, dtype=torch.float32, non_blocking=True)
            lidar = batch["lidar"].to(device, non_blocking=True)
            pos = batch["pos"].to(device, non_blocking=True)
            hneg = batch["hneg"].to(device, non_blocking=True)
            ul = batch["ul"].to(device, non_blocking=True)
            fov = batch["fov"].to(device, non_blocking=True)
            pval = batch["pval"].to(device, non_blocking=True)
            phys_gt = batch["phys_norm"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                grid_g, grid_min, grid_max, _ = build_lidar_guided_image_grids_gpu(lidar, K_t, C_eff_t)
                vfm_bev = model.lift_vfm_to_bev(vfm, grid_g, grid_min, grid_max, fov) if modality != "lidar_only" else None

                # Joint BEV spatial affine jitter + L/R flip destroys center-column (y=0) shortcuts!
                bi_list = ([vfm_bev] if vfm_bev is not None else []) + ([lidar] if modality != "rgb_only" else []) + [phys_gt]
                nn_list = [pos, hneg, ul, fov, pval]
                bi_aug, nn_aug = joint_bev_spatial_augment(bi_list, nn_list, flip_prob=0.5, max_shift_y_frac=0.14, max_shift_x_frac=0.06, max_rot_deg=12.0)

                ptr = 0
                vfm_a = bi_aug[ptr] if vfm_bev is not None else None
                if vfm_bev is not None: ptr += 1
                lid_a = bi_aug[ptr] if modality != "rgb_only" else None
                if modality != "rgb_only": ptr += 1
                phys_a = bi_aug[ptr]
                pos_a, hneg_a, ul_a, fov_a, pval_a = nn_aug

                # Cross-modal modality dropout (fusion only): prevents LiDAR shortcut laziness & boosts night robustness!
                if modality == "fusion" and vfm_a is not None and lid_a is not None:
                    r_mod = torch.rand(vfm_a.shape[0], device=device)
                    drop_lid = (r_mod < 0.22)[:, None, None, None]
                    drop_vfm = ((r_mod >= 0.22) & (r_mod < 0.32))[:, None, None, None]
                    lid_a = torch.where(drop_lid, torch.zeros_like(lid_a), lid_a)
                    vfm_a = torch.where(drop_vfm, torch.zeros_like(vfm_a), vfm_a)

                out = model.forward_from_bev(vfm_a, lid_a, fov_a)

                l_pu, _ = compute_nnpu_and_hardneg_loss(out["trav_logit"], pos_a, hneg_a, ul_a, pi_prior=0.22, hard_neg_weight=1.2)
                l_proto = compute_prototype_contrastive_loss(out["bev_emb"], pos_a, hneg_a, margin=0.25)
                l_phys = compute_heteroscedastic_physics_loss(out["phys_mean"], out["phys_logvar"], phys_a, pval_a, active_channels=active_phys_ch)
                phys_loss_w = 1.00 if is_stage2 else 0.70
                loss = l_pu + 0.15 * l_proto + phys_loss_w * l_phys

                l_d2n_val = 0.0
                blk_val = 0.0
                if use_d2n and pair_loader is not None and teacher is not None:
                    try:
                        pb = next(pair_iter)
                    except StopIteration:
                        pair_iter = iter(pair_loader)
                        pb = next(pair_iter)

                    nv = pb["n_vfm"].to(device, dtype=torch.float32, non_blocking=True)
                    nl = pb["n_lidar"].to(device, non_blocking=True)
                    nf = pb["n_fov"].to(device, non_blocking=True)
                    nh = pb["n_hneg"].to(device, non_blocking=True)
                    dv = pb["d_vfm"].to(device, dtype=torch.float32, non_blocking=True)
                    dl = pb["d_lidar"].to(device, non_blocking=True)
                    df = pb["d_fov"].to(device, non_blocking=True)
                    wg = pb["warp_grid"].to(device, non_blocking=True)
                    om = pb["overlap_mask"].to(device, non_blocking=True)
                    is_same = pb["is_same_dir"].to(device, non_blocking=True)

                    # Frozen Daytime Teacher on Day frames (optionally blended with Daytime VFM Semantic Teacher!)
                    with torch.no_grad():
                        t_out = forward_inference_batch(teacher, dv, dl, df, K_t, C_eff_t)
                        if vfm_teacher is not None:
                            vt_out = forward_inference_batch(vfm_teacher, dv, dl, df, K_t, C_eff_t)
                            # Blend Daytime Fusion + Daytime VFM semantic road probability; keep pure B4 physics in Stage-2!
                            t_out = {
                                "bev_emb": t_out["bev_emb"],
                                "trav_prob": 0.50 * t_out["trav_prob"] + 0.50 * vt_out["trav_prob"],
                                "phys_mean": t_out["phys_mean"] if is_stage2 else (0.65 * t_out["phys_mean"] + 0.35 * vt_out["phys_mean"]),
                            }

                    # Student on Night frames (no affine shift before warp so warp_grid stays exact!)
                    s_out = forward_inference_batch(model, nv, nl, nf, K_t, C_eff_t)

                    l_d2n, d_info = compute_lidar_gated_d2n_distillation_loss(
                        s_out, t_out, wg, om, nl, dl, nh, is_same,
                        use_static_gate=use_mstatic,
                        z_diff_thr_m=0.35,
                        feat_weight=0.50,
                        trav_weight=1.00,
                        phys_weight=1.00 if is_stage2 else 0.60,
                    )
                    if epoch == 1 and n_steps == 0:
                        assert l_d2n.requires_grad, "Distillation loss must carry gradients to student!"
                    loss = loss + d2n_scale * l_d2n
                    l_d2n_val = float(l_d2n.detach().item())
                    blk_val = d_info["m_static_blocked_frac"]

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(opt)
            scaler.update()

            acc["loss"] += float(loss.detach().item())
            acc["pu"] += float(l_pu.detach().item())
            acc["proto"] += float(l_proto.detach().item())
            acc["phys"] += float(l_phys.detach().item())
            acc["d2n"] += l_d2n_val
            acc["blk"] += blk_val
            n_steps += 1

        sched.step()
        for k in acc:
            acc[k] /= max(n_steps, 1)

        # Evaluate ONLY on self-supervised Spatial-Val (ZERO CVAT!) at selected epochs
        eval_eps = (2, 4, 6, 8, 10, 12) if is_stage2 else (4, 8, 12, 14, 16, 18, 20)
        if epoch in eval_eps or epoch == args.epochs:
            val_m = evaluate_spatial_val_selfsup(model, store, val_loader, K_t, C_eff_t, device, hdif_mode=hdif_mode)
            sc = val_m["selfsup_selection_score"]
            is_best = sc > best_score
            if is_best:
                best_score = sc
                best_epoch = epoch
                torch.save({
                    "variant": args.variant,
                    "epoch": epoch,
                    "val_score": sc,
                    "val_metrics": val_m,
                    "model_state": model.state_dict(),
                }, run_dir / "best.pt")
            history.append({"epoch": epoch, "train": {k: round(v, 4) for k, v in acc.items()}, "val_score": sc, "val": val_m})
            print(
                f"Ep {epoch:02d}/{args.epochs} ({time.time()-ep_t0:4.1f}s) | "
                f"loss={acc['loss']:.3f} (pu={acc['pu']:.3f} phys={acc['phys']:.3f} d2n={acc['d2n']:.3f} blk={acc['blk']*100:.1f}%) | "
                f"ValScore={sc:.4f} (N_au={val_m['pos_hneg_night']['auroc']:.4f} D_au={val_m['pos_hneg_day']['auroc']:.4f} "
                f"bp_rho={val_m['roughness_bp_all']['spearman_r']:.4f} FTTvNH={val_m['val_terrain_ranking_auroc'].get('FTT_vs_NH', 0):.4f})"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )

    # Load frozen best checkpoint (selected strictly via self-supervised Spatial-Val!) & run BOTH Axes once!
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"\n=== FINAL FROZEN DUAL-AXIS EVALUATION ({run_name}, best_epoch={best_epoch}, selfsup_val={best_score:.4f}) ===", flush=True)
    axis_b = evaluate_spatial_val_selfsup(model, store, val_loader, K_t, C_eff_t, device, hdif_mode=hdif_mode, full_metrics=True)
    axis_a = evaluate_frozen_cvat_benchmark(
        model, store, K_t, C_eff_t, device, hdif_mode=hdif_mode, save_qual_path=run_dir / "qualitative_preds.npz"
    )

    final_report = {
        "run_name": run_name,
        "variant": args.variant,
        "seed": args.seed,
        "modality": modality,
        "hdif_mode": hdif_mode,
        "is_stage2": is_stage2,
        "use_d2n_distill": use_d2n,
        "use_m_static_gate": use_mstatic,
        "n_params": n_params,
        "physical_gpu_used": devs,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_selfsup_val_score": best_score,
        "elapsed_total_s": round(time.time() - t_start, 1),
        "axis_a_cvat_zero_annotation": axis_a,
        "axis_b_spatial_val_physics": axis_b,
        "training_history": history,
        "test_accessed": False,
        "CVAT_used_for_training_or_selection": False,
    }
    (run_dir / "eval_report.json").write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact headline printout
    print(f"DONE {args.variant} in {final_report['elapsed_total_s']}s!", flush=True)
    print("  [Axis A CVAT Zero-Annotation Best-IoU / AUROC / AUPRC]:", flush=True)
    for k in ("val_day", "val_night", "all_day", "all_night"):
        m = axis_a.get(k, {})
        print(f"    {k:10s}: AUROC={m.get('auroc')} | AUPRC={m.get('auprc')} | Best-F1={m.get('best_f1')} | Best-IoU={m.get('best_iou')} | IoU@0.5={m.get('iou_05')}", flush=True)
    print("  [Axis A Val-Night by Range Best-IoU]:", {k: v.get("best_iou") for k, v in axis_a.get("night_by_range", {}).get("val_night", {}).items()}, flush=True)
    print("  [Axis B Spatial-Val Physics]:", {
        "pos_hneg_val_night": axis_b.get("pos_hneg_night", {}).get("auroc"),
        "bp_spearman_all": axis_b.get("roughness_bp_all", {}).get("spearman_r"),
        "bp_spearman_night": axis_b.get("roughness_bp_night", {}).get("spearman_r"),
        "gyro_spearman": axis_b.get("stability_gyro_all", {}).get("spearman_r"),
        "terrain_auroc": axis_b.get("val_terrain_ranking_auroc"),
    }, flush=True)


if __name__ == "__main__":
    main()
