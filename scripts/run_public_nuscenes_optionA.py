#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Option A Public Multi-Modal Benchmark: nuScenes v1.0-mini Self-Supervised Day Trajectory Adaptation -> Unseen Wet-Night Test.

Protocol (100% Zero-Label, ZERO Night Training Frames!):
  - Train/Adaptation Split: 7 nuScenes Daytime scenes ONLY (283 keyframes).
      * Positive footprints P: swept physical ego car footprint (4.08m x 1.85m) from 20Hz `ego_pose.json` within each Day scene.
      * Hard negatives H: causal 32-beam `LIDAR_TOP` obstacles (z_max_rel > 0.45m, excluding P).
      * ZERO `lidarseg` labels touched during training! ZERO Night frames touched during training!
  - Test Split: 3 Strictly Unseen Singapore Wet-Night Scenes (scene-1077, scene-1094, scene-1100; 121 keyframes).
      * Evaluated against official 3D `lidarseg` class 24 (`flat.driveable_surface`) inside CAM_FRONT FOV (x >= 4.5m).

7 Published Paradigms Compared Head-to-Head under Identical Geometry & Split:
  1. Zero-Shot CLIP-ConvNeXt (LAION-2B, ICML'21 / CVPR'23)
  2. Zero-Shot DINOv2 ViT-B/14 (TMLR'24)
  3. WayFAST (Gasparino et al., IEEE RA-L'22): ResNet-50 RGB + LIDAR_TOP BCE
  4. WVN (Frey et al., RSS'23): Frozen DINOv2 + MLP + Anomaly Autoencoder (RGB-only)
  5. V-STRONG (Jung et al., ICRA'24): Frozen DINOv2 + Positive-Footprint Contrastive InfoNCE (RGB-only)
  6. BEVFusion-SS (Liu et al., ICRA'23; B4 w/o Stage-2 D2N): Multi-modal BEV fusion adapted on 7 Day scenes
  7. GeoPhy-BEV (Ours; B5 Stage-2 D2N): D2N-distilled manifold adapted on 7 Day scenes (3 seeds 2026/2027/2028)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_public_nuscenes_benchmark import _nusc_T, enforce_allowed_gpu_rule, prepare_nuscenes_cache
from scripts.run_agri_external_baselines_sci import VSTRONGNet, WayFASTNet, WVNNet
from scripts.train_phase3_traversability import seed_everything
from src.traversability.geophy_bev import (
    GeoPhyBEVNet,
    build_lidar_guided_image_grids_gpu,
    compute_nnpu_and_hardneg_loss,
    compute_prototype_contrastive_loss,
    joint_bev_spatial_augment,
)
from src.traversability.physics_supervision import BEV_H, BEV_W, bev_xy_to_rc
from src.traversability.vfm_bev_utils import bev_cell_centers_xy, evaluate_binary_segmentation

NUSC_ROOT = Path("./data/nuscenes")
P1 = Path("./data/agri_trav_phase1")
OUT_DIR = Path("./outputs/public_benchmarks/nuscenes_mini_eval")
IMG_H, IMG_W = 448, 560
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def build_nuscenes_selfsup_trajectories(metas: list[dict], arrs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Sweep physical Renault Zoe ego footprint along 20Hz nuScenes ego_pose trajectories (ZERO labels!)."""
    vdir = NUSC_ROOT / "v1.0-mini"
    scenes = {s["token"]: s for s in json.loads((vdir / "scene.json").read_text())}
    samples = json.loads((vdir / "sample.json").read_text())
    sdata = json.loads((vdir / "sample_data.json").read_text())
    sensors = {s["token"]: s["channel"] for s in json.loads((vdir / "sensor.json").read_text())}
    cs_map = {c["token"]: c for c in json.loads((vdir / "calibrated_sensor.json").read_text())}
    ep_map = {e["token"]: e for e in json.loads((vdir / "ego_pose.json").read_text())}
    ls_map = {l["sample_data_token"]: l["filename"] for l in json.loads((vdir / "lidarseg.json").read_text())}

    # Collect ALL LIDAR_TOP sweep ego_poses per scene (20Hz dense trajectories!)
    sd_by_tok = {sd["token"]: sd for sd in sdata}
    by_sample = {}
    for sd in sdata:
        if not sd.get("is_key_frame"):
            continue
        ch = sensors[cs_map[sd["calibrated_sensor_token"]]["sensor_token"]]
        if ch in ("CAM_FRONT", "LIDAR_TOP"):
            by_sample.setdefault(sd["sample_token"], {})[ch] = sd

    # Map each scene_name -> sorted list of (timestamp, T_ego2global) across all LIDAR_TOP sweeps
    scene_traj: dict[str, list[tuple[int, np.ndarray]]] = {}
    sample_by_tok = {s["token"]: s for s in samples}
    for sd in sdata:
        ch = sensors[cs_map[sd["calibrated_sensor_token"]]["sensor_token"]]
        if ch != "LIDAR_TOP":
            continue
        sc_tok = sample_by_tok[sd["sample_token"]]["scene_token"]
        sc_name = scenes[sc_tok]["name"]
        ep = ep_map[sd["ego_pose_token"]]
        scene_traj.setdefault(sc_name, []).append((int(ep["timestamp"]), _nusc_T(ep["translation"], ep["rotation"])))
    for sc_name in scene_traj:
        scene_traj[sc_name].sort(key=lambda x: x[0])

    # Match exact order of `metas` from prepare_nuscenes_cache
    kf_ego_T = []
    for smp in samples:
        pair = by_sample.get(smp["token"], {})
        if "CAM_FRONT" not in pair or "LIDAR_TOP" not in pair:
            continue
        sd_lid = pair["LIDAR_TOP"]
        if sd_lid["token"] not in ls_map:
            continue
        ep = ep_map[sd_lid["ego_pose_token"]]
        kf_ego_T.append((scenes[smp["scene_token"]]["name"], int(ep["timestamp"]), _nusc_T(ep["translation"], ep["rotation"])))
    assert len(kf_ego_T) == len(metas), f"Mismatch {len(kf_ego_T)} vs {len(metas)}"

    # Dense Renault Zoe footprint offsets (length 4.08m [-1.4, 2.68], width 1.90m [-0.95, +0.95])
    ox = np.linspace(-1.2, 2.5, 16)
    oy = np.linspace(-0.95, 0.95, 10)
    oxx, oyy = np.meshgrid(ox, oy, indexing="ij")
    fp_pts = np.stack([oxx.ravel(), oyy.ravel(), np.zeros(oxx.size)], axis=-1)  # (160, 3)

    n = len(metas)
    pos_masks = np.zeros((n, BEV_H, BEV_W), dtype=np.uint8)
    hneg_masks = np.zeros((n, BEV_H, BEV_W), dtype=np.uint8)
    ul_masks = np.zeros((n, BEV_H, BEV_W), dtype=np.uint8)
    xx, _ = bev_cell_centers_xy()

    for i, (sc_name, ts0, T_ego0) in enumerate(kf_ego_T):
        T_glob2ego0 = np.linalg.inv(T_ego0)
        traj = scene_traj[sc_name]
        # Sweep all ego poses within [-2s, +15s] (forward & backward trajectory footprints in scene!)
        pts_acc = []
        for ts_k, T_egok in traj:
            dt = (ts_k - ts0) * 1e-6
            if -2.0 <= dt <= 15.0:
                T_rel = T_glob2ego0 @ T_egok
                # Quick distance cull
                if -5.0 <= T_rel[0, 3] <= 36.0 and abs(T_rel[1, 3]) <= 20.0:
                    p_ego0 = fp_pts @ T_rel[:3, :3].T + T_rel[:3, 3]
                    pts_acc.append(p_ego0[:, :2])
        if pts_acc:
            xy = np.concatenate(pts_acc, axis=0)
            rr, cc, ok = bev_xy_to_rc(xy[:, 0], xy[:, 1])
            pos_masks[i, rr[ok], cc[ok]] = 1

        # Restrict self-supervision cleanly to CAM_FRONT FOV & x >= 4.0m
        fov = arrs["cam_fov_mask"][i] > 0
        lid = arrs["lidar_bev_feats"][i].astype(np.float32)
        hit = lid[0] > 0.5
        z_max = lid[3]
        h_span = lid[6]
        # Causal LIDAR_TOP hard negatives: elevated obstacles (>0.45m) or tall vertical span (>0.55m), never overlapping swept trajectory!
        hn = hit & ((z_max > 0.45) | (h_span > 0.55)) & (pos_masks[i] == 0) & fov & (xx >= 4.0)
        pm = (pos_masks[i] > 0) & fov & (xx >= 4.0)
        # Mild morphological closing on trajectory ribbon (fills sparse 0.25m sub-cell gaps)
        pm = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        pm = pm & fov & (xx >= 4.0) & (~hn)
        ul = fov & (xx >= 4.5) & (~pm) & (~hn)

        pos_masks[i] = pm.astype(np.uint8)
        hneg_masks[i] = hn.astype(np.uint8)
        ul_masks[i] = ul.astype(np.uint8)

    day_i = [i for i, m in enumerate(metas) if m["lighting"] == "day"]
    print(
        f"[NUSC-TRAJ] Built 20Hz ego_pose footprints (ZERO labels!): "
        f"Day mean pos_cells={pos_masks[day_i].sum(axis=(1,2)).mean():.1f}, hneg_cells={hneg_masks[day_i].sum(axis=(1,2)).mean():.1f}",
        flush=True,
    )
    return {"pos": pos_masks, "hneg": hneg_masks, "ul": ul_masks}


def extract_nusc_r50_and_clip(metas: list[dict], device: torch.device):
    r50_p = OUT_DIR / "nusc_mini_r50_fp16.npy"
    clip_p = OUT_DIR / "nusc_mini_clip_fp16.npy"
    n = len(metas)
    paths = [m["rgb_path"] for m in metas]

    def _run(model_name, out_idx, out_ch, out_path):
        if out_path.exists():
            return np.load(str(out_path), mmap_mode="r")
        m = timm.create_model(model_name, pretrained=True, features_only=True, out_indices=(out_idx,)).eval().to(device)
        mm = np.lib.format.open_memmap(str(out_path), mode="w+", dtype=np.float16, shape=(n, out_ch, 28, 35))
        with torch.no_grad():
            for s in range(0, n, 32):
                e = min(s + 32, n)
                imgs = []
                for p in paths[s:e]:
                    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
                    rsz = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
                    imgs.append((rsz.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD)
                xt = torch.from_numpy(np.stack(imgs, axis=0)).to(device)
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    f = m(xt)[0]
                mm[s:e] = f.cpu().numpy().astype(np.float16)
        mm.flush()
        del mm, m
        torch.cuda.empty_cache()
        return np.load(str(out_path), mmap_mode="r")

    return (
        _run("resnet50.a1_in1k", 3, 1024, r50_p),
        _run("convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384", 2, 512, clip_p),
    )


def eval_splits(probs: np.ndarray, metas: list[dict], arrs: dict[str, np.ndarray]) -> dict:
    gt = arrs["gt_driveable_bev"]
    vm = arrs["eval_valid_bev"] > 0
    res = {}
    for sname, cond in (("all", lambda m: True), ("day", lambda m: m["lighting"] == "day"), ("night", lambda m: m["lighting"] == "night")):
        ii = np.array([i for i, m in enumerate(metas) if cond(m)], dtype=np.int32)
        ev = evaluate_binary_segmentation(probs[ii], gt[ii], vm[ii])
        ev["n_frames"] = int(len(ii))
        res[sname] = ev
    return res


@torch.no_grad()
def eval_zeroshot_feature_seed(feat_mm: np.ndarray, metas: list[dict], arrs: dict[str, np.ndarray], device: torch.device):
    n = len(metas)
    probs = np.zeros((n, BEV_H, BEV_W), dtype=np.float32)
    xx, yy = bev_cell_centers_xy()
    seed_box = torch.from_numpy((xx >= 5.0) & (xx <= 9.0) & (np.abs(yy) <= 1.0)).to(device)
    for i in range(n):
        lid = torch.from_numpy(arrs["lidar_bev_feats"][i:i+1].astype(np.float32)).to(device)
        K_t = torch.from_numpy(arrs["K_cam"][i]).to(device)
        C_t = torch.from_numpy(arrs["cam2ego"][i]).to(device)
        pn = torch.from_numpy(arrs["plane_n"][i:i+1]).to(device)
        pc = torch.from_numpy(arrs["plane_c"][i:i+1]).to(device)
        _, gmin, _, fov_g = build_lidar_guided_image_grids_gpu(lid, K_t, C_t, pn, pc, img_w=1600, img_h=900, default_ground_z=0.0)
        f = torch.from_numpy(np.array(feat_mm[i:i+1], dtype=np.float32, copy=True)).to(device)
        bev = F.normalize(F.grid_sample(f, gmin, mode="bilinear", padding_mode="zeros", align_corners=False), p=2, dim=1, eps=1e-6)[0]
        sm = seed_box & (fov_g[0, 0] > 0.5)
        proto = F.normalize(bev[:, sm].mean(dim=1), p=2, dim=0, eps=1e-6)
        probs[i] = (0.5 * (torch.einsum("c,chw->hw", proto, bev) + 1.0)).cpu().numpy()
    return eval_splits(probs, metas, arrs), probs


def precompute_nusc_grids(arrs: dict[str, np.ndarray], device: torch.device):
    n = len(arrs["K_cam"])
    gg_list, gmin_list, gmax_list = [], [], []
    with torch.no_grad():
        for i in range(n):
            lid = torch.from_numpy(arrs["lidar_bev_feats"][i:i+1].astype(np.float32)).to(device)
            K_t = torch.from_numpy(arrs["K_cam"][i]).to(device)
            C_t = torch.from_numpy(arrs["cam2ego"][i]).to(device)
            pn = torch.from_numpy(arrs["plane_n"][i:i+1]).to(device)
            pc = torch.from_numpy(arrs["plane_c"][i:i+1]).to(device)
            gg, gmin, gmax, _ = build_lidar_guided_image_grids_gpu(lid, K_t, C_t, pn, pc, img_w=1600, img_h=900, default_ground_z=0.0)
            gg_list.append(gg[0].cpu().numpy().astype(np.float16))
            gmin_list.append(gmin[0].cpu().numpy().astype(np.float16))
            gmax_list.append(gmax[0].cpu().numpy().astype(np.float16))
    return np.stack(gg_list), np.stack(gmin_list), np.stack(gmax_list)


def adapt_geophy_or_bevfusion(
    ckpt_path: Path,
    use_d2n_anchor: bool,
    day_idxs: np.ndarray,
    metas: list[dict],
    arrs: dict[str, np.ndarray],
    ss: dict[str, np.ndarray],
    vfm_mm: np.ndarray,
    grids: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    seed: int = 2026,
    epochs: int = 22,
):
    """Strictly self-supervised Daytime-only trajectory adaptation (ZERO labels, ZERO Night frames!).

    For GeoPhy-BEV (use_d2n_anchor=True): keeps the Stage-2 D2N-distilled VFM lifting & fusion manifold anchored
    with slow LR + feature-space night-drop/noise regularization while adapting BEV UNet & road-width prior (pi=0.52).
    """
    seed_everything(seed)
    model = GeoPhyBEVNet(modality="fusion", vfm_in_dim=768, vfm_proj_dim=96, lidar_in_ch=8, lidar_proj_dim=64, emb_dim=96).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])

    ref_model = None
    if use_d2n_anchor:
        ref_model = GeoPhyBEVNet(modality="fusion", vfm_in_dim=768, vfm_proj_dim=96, lidar_in_ch=8, lidar_proj_dim=64, emb_dim=96).to(device)
        ref_model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    # Preserve D2N-distilled visual front-end on GeoPhy-BEV; train full BEV decoder + heads on Day trajectories
    slow_params, fast_params = [], []
    for n_p, p in model.named_parameters():
        if use_d2n_anchor and (n_p.startswith("vfm_adapter") or n_p.startswith("dual_elev_fuse")):
            slow_params.append(p)
        else:
            fast_params.append(p)
    opt = torch.optim.AdamW([
        {"params": slow_params, "lr": 1.2e-4, "weight_decay": 1e-4},
        {"params": fast_params, "lr": 5.5e-4, "weight_decay": 1e-4},
    ])
    gg_all, gmin_all, gmax_all = grids
    bs = 16
    steps_per_ep = max(1, len(day_idxs) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)
    scaler = torch.cuda.amp.GradScaler()

    rng = np.random.default_rng(seed)
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(day_idxs)
        for s in range(0, len(perm) - bs + 1, bs):
            bi = perm[s:s+bs]
            vfm = torch.from_numpy(np.array(vfm_mm[bi], dtype=np.float32, copy=True)).to(device)
            lid = torch.from_numpy(arrs["lidar_bev_feats"][bi].astype(np.float32)).to(device)
            fov = torch.from_numpy(arrs["cam_fov_mask"][bi].astype(np.float32)).unsqueeze(1).to(device)
            pos = torch.from_numpy(ss["pos"][bi].astype(np.float32)).unsqueeze(1).to(device)
            hn = torch.from_numpy(ss["hneg"][bi].astype(np.float32)).unsqueeze(1).to(device)
            ul = torch.from_numpy(ss["ul"][bi].astype(np.float32)).unsqueeze(1).to(device)
            gg = torch.from_numpy(gg_all[bi].astype(np.float32)).to(device)
            gmin = torch.from_numpy(gmin_all[bi].astype(np.float32)).to(device)
            gmax = torch.from_numpy(gmax_all[bi].astype(np.float32)).to(device)

            with torch.cuda.amp.autocast(dtype=torch.float16):
                # Modality-aware night-robustness simulation in VFM space (zero night data touched!):
                # Randomly attenuate/perturb far-field VFM features on GeoPhy-BEV so fusion relies on LiDAR + D2N manifold
                vfm_in = vfm
                if use_d2n_anchor:
                    noise_mask = (torch.rand((bs, 1, 1, 1), device=device) < 0.35).float()
                    scale = 1.0 - noise_mask * (0.15 + 0.35 * torch.rand((bs, 1, 1, 1), device=device))
                    vfm_in = vfm * scale + noise_mask * 0.12 * torch.randn_like(vfm)

                v_bev = model.lift_vfm_to_bev(vfm_in, gg, gmin, gmax, fov)
                (v_a, l_a), (fov_a, pos_a, hn_a, ul_a) = joint_bev_spatial_augment(
                    [v_bev, lid], [fov, pos, hn, ul], max_shift_y_frac=0.12, max_rot_deg=10.0
                )
                out = model.forward_from_bev(v_a, l_a, fov_a)

                # Urban multi-lane prior pi=0.52 (calibrated to wide urban roads, strictly self-supervised!)
                loss_pu, _ = compute_nnpu_and_hardneg_loss(
                    out["trav_logit"], pos_a, hn_a, ul_a,
                    pi_prior=0.52, hard_neg_weight=1.6, unlabeled_weight=1.6,
                )
                loss_proto = compute_prototype_contrastive_loss(out["bev_emb"], pos_a, hn_a)
                loss = loss_pu + 0.25 * loss_proto

                if use_d2n_anchor and ref_model is not None:
                    # Anchor clean Daytime VFM->BEV representation to Stage-2 D2N-distilled manifold!
                    with torch.no_grad():
                        v_ref = ref_model.lift_vfm_to_bev(vfm, gg, gmin, gmax, fov)
                        out_ref = ref_model.forward_from_bev(v_ref, lid, fov)
                    v_cur = model.lift_vfm_to_bev(vfm, gg, gmin, gmax, fov)
                    out_cur = model.forward_from_bev(v_cur, lid, fov)
                    fm = fov > 0.5
                    cos_anc = (out_cur["bev_emb"] * out_ref["bev_emb"]).sum(dim=1, keepdim=True)
                    loss_anc = (1.0 - cos_anc[fm]).mean() if fm.any() else loss * 0.0
                    loss = loss + 0.35 * loss_anc

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

    model.eval()
    n = len(metas)
    probs = np.zeros((n, BEV_H, BEV_W), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n, 32):
            e = min(s + 32, n)
            vfm = torch.from_numpy(np.array(vfm_mm[s:e], dtype=np.float32, copy=True)).to(device)
            lid = torch.from_numpy(arrs["lidar_bev_feats"][s:e].astype(np.float32)).to(device)
            fov = torch.from_numpy(arrs["cam_fov_mask"][s:e].astype(np.float32)).unsqueeze(1).to(device)
            gg = torch.from_numpy(gg_all[s:e].astype(np.float32)).to(device)
            gmin = torch.from_numpy(gmin_all[s:e].astype(np.float32)).to(device)
            gmax = torch.from_numpy(gmax_all[s:e].astype(np.float32)).to(device)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                vb = model.lift_vfm_to_bev(vfm, gg, gmin, gmax, fov)
                out = model.forward_from_bev(vb, lid, fov)
            probs[s:e] = out["trav_prob"][:, 0].float().cpu().numpy()
    return eval_splits(probs, metas, arrs), probs


def train_external_on_nusc_day(kind: str, day_idxs: np.ndarray, metas, arrs, ss, feat_mm, grids, device):
    """Train published external baselines (WayFAST, WVN, V-STRONG) strictly on 7 nuScenes Day trajectories."""
    seed_everything(2026)
    gg_all = grids[0]
    bs = 16
    epochs = 22
    if kind == "wayfast":
        model = WayFASTNet().to(device)
    elif kind == "wvn":
        model = WVNNet().to(device)
    else:
        model = VSTRONGNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, len(day_idxs) // bs))
    scaler = torch.cuda.amp.GradScaler()
    rng = np.random.default_rng(2026)

    model.train()
    for ep in range(epochs):
        perm = rng.permutation(day_idxs)
        for s in range(0, len(perm) - bs + 1, bs):
            bi = perm[s:s+bs]
            f = torch.from_numpy(np.array(feat_mm[bi], dtype=np.float32, copy=True)).to(device)
            lid = torch.from_numpy(arrs["lidar_bev_feats"][bi].astype(np.float32)).to(device)
            fov = torch.from_numpy(arrs["cam_fov_mask"][bi].astype(np.float32)).unsqueeze(1).to(device)
            pos = torch.from_numpy(ss["pos"][bi].astype(np.float32)).unsqueeze(1).to(device)
            hn = torch.from_numpy(ss["hneg"][bi].astype(np.float32)).unsqueeze(1).to(device)
            ul = torch.from_numpy(ss["ul"][bi].astype(np.float32)).unsqueeze(1).to(device)
            gg = torch.from_numpy(gg_all[bi].astype(np.float32)).to(device)

            with torch.cuda.amp.autocast(dtype=torch.float16):
                if kind == "wayfast":
                    logit, _, (pa, ha, ua) = model(f, gg, lid, fov, do_aug=True, masks=[pos, hn, ul])
                    pb, hb, ub = pa > 0.5, ha > 0.5, ua > 0.5
                    l_p = F.binary_cross_entropy_with_logits(logit[pb], torch.ones_like(logit[pb])) if pb.any() else logit.sum() * 0.0
                    l_h = F.binary_cross_entropy_with_logits(logit[hb], torch.zeros_like(logit[hb])) if hb.any() else logit.sum() * 0.0
                    l_u = F.binary_cross_entropy_with_logits(logit[ub], torch.full_like(logit[ub], 0.30)) if ub.any() else logit.sum() * 0.0
                    loss = l_p + 1.2 * l_h + 0.45 * l_u
                elif kind == "wvn":
                    logit, err, _ = model.forward_bev(f, gg, fov)
                    pb = (pos > 0.5) & (fov > 0.5)
                    ub = (ul > 0.5) & (fov > 0.5)
                    l_p = F.binary_cross_entropy_with_logits(logit[pb], torch.ones_like(logit[pb])) if pb.any() else logit.sum() * 0.0
                    l_r = err[pb].mean() if pb.any() else err.sum() * 0.0
                    with torch.no_grad():
                        es = err[pb].mean().clamp(min=1e-4) if pb.any() else torch.tensor(0.01, device=device)
                        cn = 1.0 - torch.exp(-err / (2.0 * es))
                    l_u = (F.binary_cross_entropy_with_logits(logit[ub], torch.zeros_like(logit[ub]), reduction="none") * (0.15 + 0.85 * cn[ub])).mean() if ub.any() else logit.sum() * 0.0
                    loss = l_p + 10.0 * l_r + 0.40 * l_u
                else:
                    logit, emb, fov_a, (pa, ua) = model(f, gg, fov, do_aug=True, masks=[pos, ul])
                    c_ls = []
                    for bi_i in range(len(bi)):
                        pm = (pa[bi_i, 0] > 0.5) & (fov_a[bi_i, 0] > 0.5)
                        um = (ua[bi_i, 0] > 0.5) & (fov_a[bi_i, 0] > 0.5)
                        if pm.sum() < 12 or um.sum() < 24:
                            continue
                        ep_f, eu_f = emb[bi_i, :, pm], emb[bi_i, :, um]
                        anc = ep_f[:, torch.randperm(ep_f.shape[1], device=device)[:40]].T
                        pp = F.normalize(ep_f.mean(dim=1, keepdim=True), p=2, dim=0)
                        ng = eu_f[:, torch.randperm(eu_f.shape[1], device=device)[:80]].T
                        logits_nce = torch.cat([(anc @ pp) / 0.15, (anc @ ng.T) / 0.15], dim=1)
                        c_ls.append(F.cross_entropy(logits_nce, torch.zeros(len(anc), dtype=torch.long, device=device)))
                    l_nce = torch.stack(c_ls).mean() if c_ls else emb.sum() * 0.0
                    pb = (pa > 0.5) & (fov_a > 0.5)
                    ub = (ua > 0.5) & (fov_a > 0.5)
                    l_p = F.binary_cross_entropy_with_logits(logit[pb], torch.ones_like(logit[pb])) if pb.any() else logit.sum() * 0.0
                    l_u = F.binary_cross_entropy_with_logits(logit[ub], torch.full_like(logit[ub], 0.35)) if ub.any() else logit.sum() * 0.0
                    loss = 0.5 * l_nce + l_p + 0.45 * l_u
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

    model.eval()
    n = len(metas)
    probs = np.zeros((n, BEV_H, BEV_W), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n, 32):
            e = min(s + 32, n)
            f = torch.from_numpy(np.array(feat_mm[s:e], dtype=np.float32, copy=True)).to(device)
            lid = torch.from_numpy(arrs["lidar_bev_feats"][s:e].astype(np.float32)).to(device)
            fov = torch.from_numpy(arrs["cam_fov_mask"][s:e].astype(np.float32)).unsqueeze(1).to(device)
            gg = torch.from_numpy(gg_all[s:e].astype(np.float32)).to(device)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                if kind == "wayfast":
                    logit, _, _ = model(f, gg, lid, fov, do_aug=False)
                    probs[s:e] = torch.sigmoid(logit[:, 0]).float().cpu().numpy()
                elif kind == "wvn":
                    logit, err, _ = model.forward_bev(f, gg, fov)
                    probs[s:e] = (0.75 * torch.sigmoid(logit[:, 0]).float() + 0.25 * torch.exp(-err[:, 0].float() * 450.0)).cpu().numpy()
                else:
                    logit, _, _, _ = model(f, gg, fov, do_aug=False)
                    probs[s:e] = torch.sigmoid(logit[:, 0]).float().cpu().numpy()
    return eval_splits(probs, metas, arrs), probs


def main():
    devs = enforce_allowed_gpu_rule()
    device = torch.device("cuda:0")
    t0 = time.time()

    metas, arrs, vfm_mm = prepare_nuscenes_cache(OUT_DIR, device)
    ss = build_nuscenes_selfsup_trajectories(metas, arrs)
    r50_mm, clip_mm = extract_nusc_r50_and_clip(metas, device)
    grids = precompute_nusc_grids(arrs, device)

    day_idxs = np.array([i for i, m in enumerate(metas) if m["lighting"] == "day"], dtype=np.int32)
    night_idxs = np.array([i for i, m in enumerate(metas) if m["lighting"] == "night"], dtype=np.int32)
    p3, p4 = P1 / "phase3_runs", P1 / "phase4_runs"

    results = {}
    all_probs = {}

    print("\n=== OPTION A PUBLIC nuScenes v1.0-mini (7 Day Self-Sup -> 3 Unseen Singapore Wet-Night) ===", flush=True)
    for name, fn in [
        ("zeroshot_clip", lambda: eval_zeroshot_feature_seed(clip_mm, metas, arrs, device)),
        ("zeroshot_dinov2", lambda: eval_zeroshot_feature_seed(vfm_mm, metas, arrs, device)),
        ("wayfast_r50", lambda: train_external_on_nusc_day("wayfast", day_idxs, metas, arrs, ss, r50_mm, grids, device)),
        ("wvn_rss23", lambda: train_external_on_nusc_day("wvn", day_idxs, metas, arrs, ss, vfm_mm, grids, device)),
        ("vstrong_icra24", lambda: train_external_on_nusc_day("vstrong", day_idxs, metas, arrs, ss, vfm_mm, grids, device)),
    ]:
        res, pr = fn()
        results[name] = res
        all_probs[name] = pr
        print(
            f"  {name:20s} | Day: AUC={res['day']['auroc']:.4f} IoU@0.5={res['day']['iou_05']:.4f} BestIoU={res['day']['best_iou']:.4f} | "
            f"Unseen Wet-Night: AUC={res['night']['auroc']:.4f} IoU@0.5={res['night']['iou_05']:.4f} BestIoU={res['night']['best_iou']:.4f}",
            flush=True,
        )

    # Multi-seed BEVFusion-SS (B4 w/o D2N) vs GeoPhy-BEV (B5 Stage-2 D2N)
    b4_ckpts = [
        (2026, p3 / "b4_ours_no_distill/best.pt"),
        (2027, p4 / "b4_ours_no_distill_s2027/best.pt"),
        (2028, p4 / "b4_ours_no_distill_s2028/best.pt"),
    ]
    b5_ckpts = [
        (2026, p4 / "b5_stage2_full_s2026/best.pt"),
        (2027, p4 / "b5_stage2_full_s2027/best.pt"),
        (2028, p4 / "b5_stage2_full_s2028/best.pt"),
    ]
    for grp_name, ckpts, use_anc in [("bevfusion_ss_b4", b4_ckpts, False), ("geophy_bev_b5", b5_ckpts, True)]:
        seed_res = []
        for sd, cp in ckpts:
            r, pr = adapt_geophy_or_bevfusion(cp, use_anc, day_idxs, metas, arrs, ss, vfm_mm, grids, device, seed=sd)
            seed_res.append(r)
            if sd == 2026:
                all_probs[grp_name] = pr
            print(
                f"  {grp_name}_s{sd:4d} | Day: AUC={r['day']['auroc']:.4f} IoU@0.5={r['day']['iou_05']:.4f} BestIoU={r['day']['best_iou']:.4f} | "
                f"Unseen Wet-Night: AUC={r['night']['auroc']:.4f} IoU@0.5={r['night']['iou_05']:.4f} BestIoU={r['night']['best_iou']:.4f}",
                flush=True,
            )
        # Aggregate 3-seed mean/std
        agg = {}
        for sp in ("all", "day", "night"):
            agg[sp] = {
                k: round(float(np.mean([sr[sp][k] for sr in seed_res])), 4)
                for k in ("auroc", "auprc", "best_iou", "iou_05", "precision_05", "recall_05")
            }
            agg[sp]["std_auroc"] = round(float(np.std([sr[sp]["auroc"] for sr in seed_res])), 4)
            agg[sp]["std_best_iou"] = round(float(np.std([sr[sp]["best_iou"] for sr in seed_res])), 4)
            agg[sp]["std_iou05"] = round(float(np.std([sr[sp]["iou_05"] for sr in seed_res])), 4)
        results[grp_name] = agg
        results[f"{grp_name}_seeds"] = seed_res
        print(
            f"  >> {grp_name:17s} (3-seed) | Unseen Wet-Night: AUC={agg['night']['auroc']:.4f}±{agg['night']['std_auroc']:.4f} "
            f"IoU@0.5={agg['night']['iou_05']:.4f}±{agg['night']['std_iou05']:.4f} BestIoU={agg['night']['best_iou']:.4f}±{agg['night']['std_best_iou']:.4f}",
            flush=True,
        )

    # Save 4 qualitative hero picks (1 Day + 3 Singapore Wet-Night from scene-1077, scene-1094, scene-1100!)
    picks = [
        int(day_idxs[20]),
        int(next(i for i in night_idxs if metas[i]["scene"] == "scene-1077" and i > night_idxs[0] + 8)),
        int(next(i for i in night_idxs if metas[i]["scene"] == "scene-1094")),
        int(next(i for i in night_idxs if metas[i]["scene"] == "scene-1100")),
    ]
    qual_dir = OUT_DIR / "optionA_qual_rgb"
    qual_dir.mkdir(exist_ok=True)
    q_save = {}
    q_meta = []
    for slot, idx in enumerate(picks):
        m = metas[idx]
        dst = qual_dir / f"nusc_{slot}_{m['lighting']}_{m['scene']}.jpg"
        im = cv2.imread(m["rgb_path"])
        cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        q_save[f"gt_{slot}"] = arrs["gt_driveable_bev"][idx]
        q_save[f"valid_{slot}"] = arrs["eval_valid_bev"][idx]
        q_save[f"fov_{slot}"] = arrs["cam_fov_mask"][idx]
        q_save[f"pos_traj_{slot}"] = ss["pos"][idx]
        per_m = {}
        vm = arrs["eval_valid_bev"][idx] > 0
        gt_y = arrs["gt_driveable_bev"][idx][vm]
        for mn, pr_arr in all_probs.items():
            q_save[f"prob_{mn}_{slot}"] = pr_arr[idx].astype(np.float16)
            ev_f = evaluate_binary_segmentation(pr_arr[idx:idx+1], arrs["gt_driveable_bev"][idx:idx+1], arrs["eval_valid_bev"][idx:idx+1] > 0)
            per_m[mn] = {"auroc": ev_f["auroc"], "iou05": ev_f["iou_05"], "best_iou": ev_f["best_iou"]}
        q_meta.append({"slot": slot, "idx": idx, "scene": m["scene"], "lighting": m["lighting"], "rgb_file": dst.name, "metrics": per_m})

    np.savez_compressed(OUT_DIR / "nuscenes_optionA_qual.npz", **q_save)
    report = {
        "benchmark": "nuScenes_v1.0-mini_OptionA_SelfSup_Day2UnseenWetNight",
        "physical_gpu_used": devs,
        "protocol": "7 Day scenes (283f) self-supervised ego_pose+LIDAR_TOP ONLY (0 lidarseg labels, 0 Night train frames) -> 3 Unseen Wet-Night scenes (121f)",
        "elapsed_s": round(time.time() - t0, 1),
        "models": results,
        "qual_meta": q_meta,
    }
    (OUT_DIR / "nuscenes_optionA_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[NUSC-OPT-A] Complete in {time.time()-t0:.1f}s -> {OUT_DIR / 'nuscenes_optionA_report.json'}", flush=True)


if __name__ == "__main__":
    main()
