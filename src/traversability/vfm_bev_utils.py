# -*- coding: utf-8 -*-
"""Phase 2 geometric lifting, Day-to-Night BEV warping, CVAT mask lifting, and frozen eval metrics.

Strictly shares the exact coordinate conventions of src/traversability/physics_supervision.py:
  - Ego frame: x forward, y left, z up (Exp-1 corrected with pitch flip + static mount tilt)
  - BEV grid: 128 x 128 @ 0.25 m/px
      row r in [0..127] -> x_center = BEV_X_MIN + (r + 0.5) * BEV_RES_M in [0.125 .. 31.875] m
      col c in [0..127] -> y_center = BEV_Y_MAX - (c + 0.5) * BEV_RES_M in [+15.875 .. -15.875] m
  - PyTorch grid_sample convention (align_corners=False):
      u_norm = 2.0 * x_px / W - 1.0  (indexes width/col axis)
      v_norm = 2.0 * y_px / H - 1.0  (indexes height/row axis)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.traversability.physics_supervision import (
    BEV_H,
    BEV_RES_M,
    BEV_W,
    BEV_X_MAX,
    BEV_X_MIN,
    BEV_Y_MAX,
    BEV_Y_MIN,
    static_mounting_matrix,
)

# Standard Exp-1 validated tractor static mounting angles (deg)
DEFAULT_MOUNT_PITCH_DEG = -0.99
DEFAULT_MOUNT_ROLL_DEG = -2.46
DEFAULT_GROUND_Z_M = -3.30
HOOD_EXCLUSION_X_M = 4.50


def bev_cell_centers_xy() -> tuple[np.ndarray, np.ndarray]:
    """Return (xx, yy) metric center grids of shape (BEV_H, BEV_W) in ego frame."""
    xs = BEV_X_MIN + (np.arange(BEV_H, dtype=np.float64) + 0.5) * BEV_RES_M
    ys = BEV_Y_MAX - (np.arange(BEV_W, dtype=np.float64) + 0.5) * BEV_RES_M
    return np.meshgrid(xs, ys, indexing="ij")


def compute_bev_to_image_grid(
    K_out: np.ndarray,
    cam2ego_raw: np.ndarray,
    plane_n: np.ndarray | None = None,
    plane_c: np.ndarray | None = None,
    lidar_bev_feats: np.ndarray | None = None,
    height_mode: str = "ground",
    mount_pitch_deg: float = DEFAULT_MOUNT_PITCH_DEG,
    mount_roll_deg: float = DEFAULT_MOUNT_ROLL_DEG,
    img_w: int = 960,
    img_h: int = 768,
) -> dict:
    """Project every (128, 128) ego BEV cell into rectified camera pixel & normalized grid_sample coords.

    Args:
        height_mode:
            - 'ground': lift strictly on local ground plane (pure IPM for RGB-only baseline / road_surface GT).
            - 'lidar_min': on LiDAR-observed cells, add clipped z_min_rel to ground plane (surface elevation).
            - 'lidar_mean': on LiDAR-observed cells, add clipped z_mean_rel to ground plane.
            - 'lidar_max': on LiDAR-observed cells, add clipped z_max_rel (captures tall rigid obstacles!).

    Returns dict:
        grid_norm: (128, 128, 2) float32 in [-1, 1] for F.grid_sample(feat_map, grid, align_corners=False)
        uv_px:     (128, 128, 2) float32 pixel coordinates (u in [0..W], v in [0..H])
        in_fov:    (128, 128) bool
    """
    D_mount = static_mounting_matrix(mount_pitch_deg, mount_roll_deg)
    C_eff = D_mount @ np.asarray(cam2ego_raw, dtype=np.float64)
    K = np.asarray(K_out, dtype=np.float64)

    xx, yy = bev_cell_centers_xy()
    if plane_n is not None and plane_c is not None and abs(float(plane_n[2])) >= 0.5:
        pn = np.asarray(plane_n, dtype=np.float64)
        pc = np.asarray(plane_c, dtype=np.float64)
        zz = pc[2] - (pn[0] * (xx - pc[0]) + pn[1] * (yy - pc[1])) / pn[2]
    else:
        zz = np.full_like(xx, DEFAULT_GROUND_Z_M)

    if height_mode != "ground" and lidar_bev_feats is not None:
        hit = np.asarray(lidar_bev_feats[0], dtype=np.float64) > 0.5
        if height_mode == "lidar_min":
            z_off = np.clip(np.asarray(lidar_bev_feats[2], dtype=np.float64), -1.5, 2.0)
        elif height_mode == "lidar_mean":
            z_off = np.clip(np.asarray(lidar_bev_feats[4], dtype=np.float64), -1.5, 2.0)
        elif height_mode == "lidar_max":
            z_off = np.clip(np.asarray(lidar_bev_feats[3], dtype=np.float64), -1.5, 2.2)
        else:
            raise ValueError(f"Unknown height_mode: {height_mode}")
        zz = np.where(hit, zz + z_off, zz)

    grid_ego = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    grid_cam = (grid_ego - C_eff[:3, 3]) @ C_eff[:3, :3]
    h_proj = grid_cam @ K.T
    depth_c = h_proj[:, 2]
    valid_d = depth_c > 0.5
    uv = np.full((len(depth_c), 2), -10.0, dtype=np.float64)
    uv[valid_d] = h_proj[valid_d, :2] / depth_c[valid_d, None]

    in_fov = (
        valid_d
        & np.isfinite(uv).all(1)
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < float(img_w))
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < float(img_h))
    ).reshape(BEV_H, BEV_W)

    uv_px = uv.reshape(BEV_H, BEV_W, 2).astype(np.float32)
    # align_corners=False maps pixel center (u + 0.5) / W -> [-1, 1]
    u_norm = 2.0 * (uv_px[:, :, 0] + 0.5) / float(img_w) - 1.0
    v_norm = 2.0 * (uv_px[:, :, 1] + 0.5) / float(img_h) - 1.0
    grid_norm = np.stack([u_norm, v_norm], axis=-1).astype(np.float32)
    # Push out-of-FOV coords cleanly outside [-1, 1] so zero-padding never leaks edge pixels
    grid_norm[~in_fov] = -2.0

    return {"grid_norm": grid_norm, "uv_px": uv_px, "in_fov": in_fov}


def compute_day_to_night_bev_warp(
    day_pos: np.ndarray,
    day_quat: np.ndarray,
    night_pos: np.ndarray,
    night_quat: np.ndarray,
    day_cam_fov: np.ndarray | None = None,
    night_cam_fov: np.ndarray | None = None,
) -> dict:
    """Compute exact SE(2)/SE(3) grid_sample warp pulling Day ego BEV features into Night ego BEV.

    Uses horizontal yaw-aligned 2D ego frame (plus exact 3D RTK UTM translation) because BEV cells
    lie on the local road surface in each frame's leveled ego XY plane.

    Returns dict:
        grid_norm:    (128, 128, 2) float32 for F.grid_sample(day_bev, grid, align_corners=False)
        valid_mask:   (128, 128) bool (both inside Day BEV & co-visible in Day/Night camera FOV if provided)
        overlap_frac: float fraction of Night FOV cells covered by valid Day FOV cells
        heading_diff_deg: float absolute heading angle difference in [0, 180] deg
        ego_dist_m:   float 2D horizontal distance between ego origins
    """
    p_d = np.asarray(day_pos, dtype=np.float64)
    p_n = np.asarray(night_pos, dtype=np.float64)
    R_d = Rotation.from_quat(np.asarray(day_quat, dtype=np.float64)).as_matrix()
    R_n = Rotation.from_quat(np.asarray(night_quat, dtype=np.float64)).as_matrix()

    # Use world XY heading vectors (robust to small instantaneous pitch/roll bumps!)
    yaw_d = float(np.arctan2(R_d[1, 0], R_d[0, 0]))
    yaw_n = float(np.arctan2(R_n[1, 0], R_n[0, 0]))
    cd, sd = np.cos(yaw_d), np.sin(yaw_d)
    cn, sn = np.cos(yaw_n), np.sin(yaw_n)
    R2_d = np.array([[cd, -sd], [sd, cd]], dtype=np.float64)
    R2_n = np.array([[cn, -sn], [sn, cn]], dtype=np.float64)

    # Point in Night ego: p_world = p_n[:2] + R2_n @ xy_n
    # Point in Day ego:   xy_d    = R2_d.T @ (p_world - p_d[:2])
    R_rel = R2_d.T @ R2_n
    t_rel = R2_d.T @ (p_n[:2] - p_d[:2])

    xx_n, yy_n = bev_cell_centers_xy()
    xy_n = np.stack([xx_n, yy_n], axis=-1).reshape(-1, 2)
    xy_d = xy_n @ R_rel.T + t_rel[None, :]
    xd = xy_d[:, 0].reshape(BEV_H, BEV_W)
    yd = xy_d[:, 1].reshape(BEV_H, BEV_W)

    # Continuous fractional cell coordinates in Day BEV (row r along +x, col c along -y)
    # Cell center of index i is at (i + 0.5) * res, so continuous pixel coord in [0, N] is (val - start)/res
    r_f = (xd - BEV_X_MIN) / BEV_RES_M  # in [0, BEV_H]
    c_f = (BEV_Y_MAX - yd) / BEV_RES_M  # in [0, BEV_W]

    in_day_bev = (r_f >= 0.5) & (r_f <= BEV_H - 0.5) & (c_f >= 0.5) & (c_f <= BEV_W - 0.5)

    # align_corners=False: pixel center (i + 0.5) maps to 2*(i+0.5)/N - 1 = 2*coord/N - 1
    u_norm = 2.0 * c_f / float(BEV_W) - 1.0  # col -> W axis (x in grid_sample)
    v_norm = 2.0 * r_f / float(BEV_H) - 1.0  # row -> H axis (y in grid_sample)
    grid_norm = np.stack([u_norm, v_norm], axis=-1).astype(np.float32)

    valid = in_day_bev.copy()
    if day_cam_fov is not None:
        ri = np.clip(np.floor(r_f).astype(np.int32), 0, BEV_H - 1)
        ci = np.clip(np.floor(c_f).astype(np.int32), 0, BEV_W - 1)
        day_fov_b = np.asarray(day_cam_fov, dtype=bool)
        valid &= day_fov_b[ri, ci]

    if night_cam_fov is not None:
        night_fov_b = np.asarray(night_cam_fov, dtype=bool)
        valid &= night_fov_b
        denom = max(int(night_fov_b.sum()), 1)
    else:
        denom = BEV_H * BEV_W

    grid_norm[~valid] = -2.0
    d_yaw = abs((yaw_n - yaw_d + np.pi) % (2.0 * np.pi) - np.pi)
    return {
        "grid_norm": grid_norm,
        "valid_mask": valid,
        "overlap_frac": float(valid.sum() / denom),
        "heading_diff_deg": float(np.degrees(d_yaw)),
        "ego_dist_m": float(np.linalg.norm(p_n[:2] - p_d[:2])),
        "R_day_from_night_2d": R_rel.astype(np.float32),
        "t_day_from_night_2d": t_rel.astype(np.float32),
    }


def warp_numpy_bev_bilinear(src_bev: np.ndarray, grid_norm: np.ndarray) -> np.ndarray:
    """Pure-NumPy equivalent of F.grid_sample(src_bev, grid_norm, mode='bilinear', padding_mode='zeros', align_corners=False).

    Args:
        src_bev: (C, H, W) or (H, W) float32 array
        grid_norm: (H_out, W_out, 2) float32 array (u_norm for W, v_norm for H)
    """
    squeeze = src_bev.ndim == 2
    src = src_bev[None, ...].astype(np.float32) if squeeze else src_bev.astype(np.float32)
    C, H, W = src.shape
    Ho, Wo = grid_norm.shape[:2]

    # Inverse of align_corners=False: idx = (norm + 1) * N / 2 - 0.5
    cx = (grid_norm[:, :, 0] + 1.0) * 0.5 * W - 0.5
    cy = (grid_norm[:, :, 1] + 1.0) * 0.5 * H - 0.5

    x0 = np.floor(cx).astype(np.int32)
    y0 = np.floor(cy).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    wx1 = cx - x0
    wx0 = 1.0 - wx1
    wy1 = cy - y0
    wy0 = 1.0 - wy1

    out = np.zeros((C, Ho, Wo), dtype=np.float32)
    for yi, wy in ((y0, wy0), (y1, wy1)):
        for xi, wx in ((x0, wx0), (x1, wx1)):
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            if not np.any(ok):
                continue
            w = (wx * wy)[ok]
            vals = src[:, yi[ok], xi[ok]]
            out[:, ok] += vals * w[None, :]
    return out[0] if squeeze else out


def rasterize_polygons_to_image_mask(
    polygons: list[np.ndarray],
    img_w: int = 960,
    img_h: int = 768,
) -> np.ndarray:
    """Rasterize a list of (N, 2) CVAT polygons into a crisp uint8 (img_h, img_w) binary mask."""
    import cv2

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for pts in polygons:
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(arr) < 3:
            continue
        cv2.fillPoly(mask, [np.round(arr).astype(np.int32)], 1)
    return mask


def lift_image_mask_to_bev(
    img_mask: np.ndarray,
    K_out: np.ndarray,
    cam2ego_raw: np.ndarray,
    plane_n: np.ndarray | None = None,
    plane_c: np.ndarray | None = None,
    hood_excl_x_m: float = HOOD_EXCLUSION_X_M,
    mount_pitch_deg: float = DEFAULT_MOUNT_PITCH_DEG,
    mount_roll_deg: float = DEFAULT_MOUNT_ROLL_DEG,
) -> dict:
    """Lift a rectified 2D road_surface binary mask to ego BEV (128, 128) + valid evaluation mask."""
    img_h, img_w = img_mask.shape[:2]
    proj = compute_bev_to_image_grid(
        K_out=K_out,
        cam2ego_raw=cam2ego_raw,
        plane_n=plane_n,
        plane_c=plane_c,
        height_mode="ground",
        mount_pitch_deg=mount_pitch_deg,
        mount_roll_deg=mount_roll_deg,
        img_w=img_w,
        img_h=img_h,
    )
    in_fov = proj["in_fov"]
    uv = proj["uv_px"]
    bev_mask = np.zeros((BEV_H, BEV_W), dtype=np.uint8)
    if np.any(in_fov):
        u_i = np.clip(np.round(uv[in_fov, 0]).astype(np.int32), 0, img_w - 1)
        v_i = np.clip(np.round(uv[in_fov, 1]).astype(np.int32), 0, img_h - 1)
        bev_mask[in_fov] = (img_mask[v_i, u_i] > 0).astype(np.uint8)

    xx, _ = bev_cell_centers_xy()
    eval_valid = in_fov & (xx >= hood_excl_x_m)
    return {
        "road_bev_mask": bev_mask,
        "eval_valid_mask": eval_valid.astype(np.uint8),
        "cam_fov_mask": in_fov.astype(np.uint8),
    }


def evaluate_binary_segmentation(
    probs: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float | None = 0.5,
) -> dict:
    """Frozen Axis-A evaluator for zero-annotation CVAT road_surface traversability segmentation.

    Supports both fixed threshold (default 0.5) and best-F1 threshold sweep for threshold-free
    comparison across self-supervised methods with different score calibrations!
    """
    v = np.asarray(valid_mask, dtype=bool)
    y = np.asarray(gt_mask, dtype=np.uint8)[v]
    p = np.asarray(probs, dtype=np.float64)[v]
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) == 0 or y.min() == y.max():
        return {"n_pixels": int(len(y)), "auroc": None, "auprc": None, "iou": None, "f1": None, "best_f1": None, "best_iou": None}

    auroc = float(roc_auc_score(y, p))
    auprc = float(average_precision_score(y, p))

    def _stats_at(thr: float) -> tuple[float, float, float, float]:
        pred = p >= thr
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        fn = float(np.sum((~pred) & (y == 1)))
        iou = tp / max(tp + fp + fn, 1.0)
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
        return iou, f1, prec, rec

    iou_fix, f1_fix, prec_fix, rec_fix = _stats_at(0.5 if threshold is None else float(threshold))

    # Exact threshold-free best F1 & best IoU via precision_recall_curve (zero grid discretization error!)
    prec_arr, rec_arr, thr_arr = precision_recall_curve(y, p)
    # precision_recall_curve returns len(thr)+1 points; drop final sentinel (rec=0)
    p_v, r_v = prec_arr[:-1], rec_arr[:-1]
    denom_f1 = np.maximum(p_v + r_v, 1e-12)
    f1_arr = 2.0 * p_v * r_v / denom_f1
    best_idx = int(np.argmax(f1_arr))
    best_f1 = float(f1_arr[best_idx])
    best_thr = float(thr_arr[best_idx])
    # Exact IoU at best-F1 threshold: IoU = F1 / (2 - F1)
    best_iou = float(best_f1 / max(2.0 - best_f1, 1e-12))

    return {
        "n_pixels": int(len(y)),
        "pos_rate": round(float(y.mean()), 4),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "iou_05": round(iou_fix, 4),
        "f1_05": round(f1_fix, 4),
        "precision_05": round(prec_fix, 4),
        "recall_05": round(rec_fix, 4),
        "best_f1": round(best_f1, 4),
        "best_iou": round(best_iou, 4),
        "best_thr": round(best_thr, 4),
    }


def evaluate_physics_regression(
    pred_cost: np.ndarray,
    gt_cost: np.ndarray,
    valid_mask: np.ndarray,
) -> dict:
    """Frozen Axis-B evaluator for continuous physical roughness / stability regression inside footprints."""
    v = np.asarray(valid_mask, dtype=bool)
    p = np.asarray(pred_cost, dtype=np.float64)[v]
    g = np.asarray(gt_cost, dtype=np.float64)[v]
    ok = np.isfinite(p) & np.isfinite(g)
    p, g = p[ok], g[ok]
    if len(p) < 10:
        return {"n_cells": int(len(p)), "spearman_r": None, "pearson_r": None, "mae": None, "rmse": None}

    sp = float(spearmanr(p, g)[0])
    pr = float(pearsonr(p, g)[0]) if (np.std(p) > 1e-8 and np.std(g) > 1e-8) else 0.0
    diff = p - g
    return {
        "n_cells": int(len(p)),
        "spearman_r": round(sp, 4),
        "pearson_r": round(pr, 4),
        "mae": round(float(np.mean(np.abs(diff))), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
    }
