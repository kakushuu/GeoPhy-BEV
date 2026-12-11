# -*- coding: utf-8 -*-
"""Phase 1 Full-Scale Extraction on SCI: Single-Pass Sequential HDD-Optimized Pipeline.

Runs on all valid 100 Hz non-test bags (strictly skipping sealed test split and
blocked/14Hz bags). Writes compact caches to:
  ./data/agri_trav_phase1/

Optimizations for spinning HDD MCAP storage:
  - Single monotonic byte-offset pass per bag combining 10 Hz /odom, 50 Hz /imu/data,
    1 Hz rectified front RGB, and 1 Hz causal front LiDAR (zero multi-pass seeking!).
  - 50 Hz IMU (Nyquist 25 Hz) cleanly resolves both 0.5-6.0 Hz terrain band and
    10-22 Hz tractor engine harmonic with 4x oversampling on terrain bandwidth.
  - Gentle worker count (--workers 3 default) to avoid HDD head-seek contention.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.source import IndexedReader, load_index
from src.geometry.pose_graph import fix_odom_quaternion_pitch
from src.geometry.transforms import rectify
from src.traversability.physics_supervision import (
    build_footprint_bev_targets,
    compute_imu_physics_timeseries,
    query_window_physics,
    rasterize_front_lidar_bev_and_negatives,
)

DEFAULT_OUT_ROOT = Path("./data/agri_trav_phase1")
SCENARIO_ROOT = Path("./data/raw_rosbags")
MOUNT_PITCH_DEG = -0.99
MOUNT_ROLL_DEG = -2.46


def discover_scene_tags() -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    if not SCENARIO_ROOT.exists():
        return mapping
    for d in sorted(SCENARIO_ROOT.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name.startswith("."):
            continue
        folder = d.name
        for f in d.glob("rosbag2_*.mp4"):
            mapping.setdefault(f.stem, []).append(folder)
    return mapping


def infer_lighting(bag: str, folder_tags: list[str]) -> str:
    if any("Night" in t or "night" in t for t in folder_tags):
        return "night"
    try:
        hhmm = bag.split("-")[1]
        hh, mm = int(hhmm.split("_")[0]), int(hhmm.split("_")[1])
        hr = hh + mm / 60.0
        if hr >= 17.65:
            return "night"
        if hr >= 16.90:
            return "dusk"
    except Exception:
        pass
    return "day"


def load_eligible_bags(src_cfg: dict) -> tuple[list[dict], list[dict]]:
    inv_rows = json.loads(Path(src_cfg["inventory"]).read_text())["rows"]
    cov = {}
    cov_path = ROOT / "outputs/reports/sensor_coverage.csv"
    if cov_path.exists():
        with cov_path.open() as f:
            for r in csv.DictReader(f):
                cov.setdefault(r["bag"], {})[r["topic"]] = r
    bag_inv = {}
    bi_path = ROOT / "outputs/reports/bag_inventory.csv"
    if bi_path.exists():
        with bi_path.open() as f:
            for r in csv.DictReader(f):
                bag_inv[r["bag"]] = r

    eligible, excluded = [], []
    for row in inv_rows:
        bag = row["bag"]
        if row.get("split") == "test":
            excluded.append({"bag": bag, "reason": "sealed_test_never_accessed"})
            continue
        bi = bag_inv.get(bag, {})
        if bi.get("status") == "BLOCKED":
            excluded.append({"bag": bag, "reason": bi.get("reason", "blocked_in_inventory")})
            continue
        c_imu = cov.get(bag, {}).get("/imu/data", {})
        imu_hz = float(c_imu.get("median_hz", 0.0)) if c_imu else 0.0
        if imu_hz < 80.0:
            excluded.append({"bag": bag, "reason": f"low_imu_rate_{imu_hz:.1f}hz"})
            continue
        eligible.append(row)
    return eligible, excluded


def _causal_or_nearest_lidar(rgb_ns: int, lidar_stamps: np.ndarray, max_past_ms: float = 100.0, max_future_ms: float = 40.0):
    j = int(np.searchsorted(lidar_stamps, rgb_ns, side="right")) - 1
    if j >= 0:
        dt_ms = (int(lidar_stamps[j]) - rgb_ns) / 1e6
        if abs(dt_ms) <= max_past_ms:
            return j, dt_ms, True
    if j + 1 < len(lidar_stamps):
        dt_ms = (int(lidar_stamps[j + 1]) - rgb_ns) / 1e6
        if abs(dt_ms) <= max_future_ms:
            return j + 1, dt_ms, False
    return None, None, False


def process_single_bag(args_tuple: tuple) -> dict:
    row, src_cfg, cal_params, folder_tags, out_root_str, keyframe_hz, force = args_tuple
    t0 = time.time()
    bag = row["bag"]
    assert row.get("split") != "test", f"SECURITY GUARD: refusing sealed test bag {bag}"

    out_dir = Path(out_root_str) / "bags" / bag
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not force:
        return json.loads(summary_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir = out_dir / "rgb"
    rgb_dir.mkdir(exist_ok=True)

    try:
        idx = load_index(src_cfg, row)
        odom_all = idx.get("/odom", [])
        imu_all = idx.get("/imu/data", [])
        rgb_entries = idx.get("/miivii_gmsl/image0", [])
        lid_entries = idx.get("/frontairy_points", [])

        if len(odom_all) < 200 or len(imu_all) < 200 or len(rgb_entries) < 20 or len(lid_entries) < 20:
            return {"bag": bag, "status": "SKIPPED", "reason": "insufficient_messages"}

        # Stride /odom to ~10 Hz (every 10th of 100 Hz) and /imu/data to ~50 Hz (every 2nd of 100 Hz)
        # Note: 50 Hz Nyquist = 25 Hz cleanly resolves 0.5-6 Hz terrain band & 10-22 Hz engine harmonic!
        odom_sub = odom_all[::10]
        imu_sub = imu_all[::2]

        # Pre-select 1 Hz RGB + causal front LiDAR pairs strictly from index timestamps (0 disk I/O!)
        odom_stamps = np.array([int(x[0]) for x in odom_sub], dtype=np.int64)
        imu_stamps = np.array([int(x[0]) for x in imu_sub], dtype=np.int64)
        rgb_stamps = np.array([int(x[0]) for x in rgb_entries], dtype=np.int64)
        lid_stamps = np.array([int(x[0]) for x in lid_entries], dtype=np.int64)

        t_start = max(int(odom_stamps[0]), int(imu_stamps[0]))
        t_end = min(int(odom_stamps[-1]), int(imu_stamps[-1]))
        step_ns = int(round(1e9 / keyframe_hz))
        kf_targets = np.arange(t_start + int(1e9), max(t_start + int(1e9), t_end - int(3e9)), step_ns, dtype=np.int64)

        selected_pairs = []  # (rgb_idx, lid_idx, dt_ms, causal, odom_sub_idx)
        used_rgb = set()
        for t_q in kf_targets:
            ri = int(np.searchsorted(rgb_stamps, t_q))
            if ri >= len(rgb_stamps):
                ri = len(rgb_stamps) - 1
            elif ri > 0 and abs(rgb_stamps[ri - 1] - t_q) < abs(rgb_stamps[ri] - t_q):
                ri -= 1
            if ri in used_rgb or abs(int(rgb_stamps[ri]) - int(t_q)) > int(2e8):
                continue
            r_ts = int(rgb_stamps[ri])
            oi = int(np.searchsorted(odom_stamps, r_ts))
            if oi >= len(odom_stamps):
                oi = len(odom_stamps) - 1
            elif oi > 0 and abs(odom_stamps[oi - 1] - r_ts) < abs(odom_stamps[oi] - r_ts):
                oi -= 1
            if abs(int(odom_stamps[oi]) - r_ts) > int(12e7):  # 120ms bracket for 10 Hz odom
                continue
            li, dt_ms, causal = _causal_or_nearest_lidar(r_ts, lid_stamps)
            if li is None:
                continue
            used_rgb.add(ri)
            selected_pairs.append((ri, li, float(dt_ms), bool(causal), oi))

        # Build ONE SINGLE MONOTONIC FILE-OFFSET READ SCHEDULE across all 4 topics!
        # Each item: (file_idx, byte_offset, kind, local_idx, entry)
        schedule = []
        for i, e in enumerate(odom_sub):
            schedule.append((e[6], e[2], 0, i, e))
        for i, e in enumerate(imu_sub):
            schedule.append((e[6], e[2], 1, i, e))
        for k, (ri, li, _, _, _) in enumerate(selected_pairs):
            er = rgb_entries[ri]
            el = lid_entries[li]
            schedule.append((er[6], er[2], 2, k, er))
            schedule.append((el[6], el[2], 3, k, el))
        schedule.sort(key=lambda x: (x[0], x[1]))

        T_rtk_lidar = np.array(cal_params["T_rtk_lidar"], dtype=float)
        cam2ego_raw = np.array(cal_params["cam2ego"], dtype=float)
        K_raw = np.array(cal_params["K"], dtype=float)
        D_raw = np.array(cal_params["D"], dtype=float)

        odom_ts = np.empty(len(odom_sub), dtype=np.int64)
        odom_pos = np.empty((len(odom_sub), 3), dtype=np.float64)
        odom_quat = np.empty((len(odom_sub), 4), dtype=np.float64)
        imu_ts = np.empty(len(imu_sub), dtype=np.int64)
        imu_acc = np.empty((len(imu_sub), 3), dtype=np.float64)
        imu_gyro = np.empty((len(imu_sub), 3), dtype=np.float64)
        lid_clouds: list[np.ndarray | None] = [None] * len(selected_pairs)

        rect_maps = None
        K_out = None

        with IndexedReader(src_cfg, row) as rd:
            for _, _, kind, idx_local, entry in schedule:
                msg, _ = rd.read(entry)
                if kind == 0:
                    p = msg.pose.pose.position
                    q = msg.pose.pose.orientation
                    odom_ts[idx_local] = int(entry[0])
                    odom_pos[idx_local] = (p.x, p.y, p.z)
                    odom_quat[idx_local] = (q.x, q.y, q.z, q.w)
                elif kind == 1:
                    a = msg.linear_acceleration
                    g = msg.angular_velocity
                    imu_ts[idx_local] = int(entry[0])
                    imu_acc[idx_local] = (a.x, a.y, a.z)
                    imu_gyro[idx_local] = (g.x, g.y, g.z)
                elif kind == 2:
                    raw = rd.image_bgr(msg)
                    if rect_maps is None:
                        _, K_rect, _, mx, my = rectify(raw, K_raw, D_raw, balance=0.0)
                        K_out = np.diag([960.0 / raw.shape[1], 768.0 / raw.shape[0], 1.0]) @ K_rect
                        rect_maps = (mx, my)
                    mx, my = rect_maps
                    rgb = cv2.resize(cv2.remap(raw, mx, my, cv2.INTER_LINEAR), (960, 768))
                    cv2.imwrite(str(rgb_dir / f"{int(entry[0])}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
                elif kind == 3:
                    cloud = rd.pc(msg)
                    lid_clouds[idx_local] = rd.xyz(cloud).astype(np.float32)

        # Compute 50 Hz unit-corrected, bandpass-filtered physics timeseries
        phys_ts = compute_imu_physics_timeseries(
            imu_ts,
            imu_acc,
            imu_gyro,
            odom_ts,
            odom_pos,
            odom_quat,
            acc_in_g=True,
            gyro_in_deg=True,
            flip_odom_pitch=True,
            bp_lo_hz=0.5,
            bp_hi_hz=6.0,
            engine_lo_hz=10.0,
            engine_hi_hz=22.0,
            target_fs_hz=50.0,
        )

        # Deduplicate 10 Hz odom and apply Exp-1 pitch sign fix
        _, uo = np.unique(odom_ts, return_index=True)
        traj10_ts = odom_ts[uo]
        traj10_pos = odom_pos[uo]
        traj10_quat = fix_odom_quaternion_pitch(odom_quat[uo], flip_pitch=True)
        traj10_yaw = Rotation.from_quat(traj10_quat).as_euler("ZYX", degrees=False)[:, 0]
        traj10_phys = query_window_physics(phys_ts, traj10_ts, half_window_s=0.5, min_speed_mps=0.8)

        np.savez_compressed(
            out_dir / "traj10_physics.npz",
            ts_ns=traj10_ts,
            pos=traj10_pos.astype(np.float64),
            quat_fixed=traj10_quat.astype(np.float32),
            yaw_rad=traj10_yaw.astype(np.float32),
            valid=traj10_phys["valid"],
            is_moving=traj10_phys["is_moving"],
            speed_mps=traj10_phys["speed_mps"],
            roughness_bp_mps2=traj10_phys["roughness_bp_mps2"],
            roughness_bp_norm=traj10_phys["roughness_bp_norm"],
            roughness_full_mps2=traj10_phys["roughness_full_mps2"],
            roughness_full_norm=traj10_phys["roughness_full_norm"],
            engine_rms_mps2=traj10_phys["engine_rms_mps2"],
            engine_energy_ratio=traj10_phys["engine_energy_ratio"],
            stability_gyro_rads=traj10_phys["stability_gyro_rads"],
            stability_gyro_norm=traj10_phys["stability_gyro_norm"],
            tilt_deg=traj10_phys["tilt_deg"],
            pitch_deg=traj10_phys["pitch_deg"],
            roll_deg=traj10_phys["roll_deg"],
        )

        # Filter stationary duplicates (keep moving v >= 0.6 m/s or moved >= 1.5 m)
        cand_ts = np.array([int(rgb_entries[p[0]][0]) for p in selected_pairs], dtype=np.int64)
        cand_phys = query_window_physics(phys_ts, cand_ts, half_window_s=0.5, min_speed_mps=0.8)
        kept_indices = []
        last_xy = None
        for k, (ri, li, dt_ms, causal, oi) in enumerate(selected_pairs):
            if lid_clouds[k] is None:
                continue
            r_ts = int(rgb_entries[ri][0])
            # Interpolate exact pose at r_ts from 10 Hz traj
            j_pose = int(np.clip(np.searchsorted(traj10_ts, r_ts), 0, len(traj10_ts) - 1))
            xy = traj10_pos[j_pose, :2]
            v = float(cand_phys["speed_mps"][k]) if cand_phys["valid"][k] else 0.0
            if last_xy is None or v >= 0.6 or float(np.linalg.norm(xy - last_xy)) >= 1.5:
                kept_indices.append(k)
                last_xy = xy
            else:
                # Remove skipped stationary JPEG to save space
                jpg = rgb_dir / f"{r_ts}.jpg"
                if jpg.exists():
                    jpg.unlink()

        n_kf = len(kept_indices)
        kf_ts = np.empty(n_kf, dtype=np.int64)
        kf_utm = np.empty((n_kf, 3), dtype=np.float64)
        kf_quat = np.empty((n_kf, 4), dtype=np.float32)
        kf_dt_ms = np.empty(n_kf, dtype=np.float32)
        kf_causal = np.empty(n_kf, dtype=bool)
        lidar_bev = np.empty((n_kf, 8, 128, 128), dtype=np.float16)
        pos_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
        wheel_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
        hard_neg_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
        unlabeled_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
        cam_fov_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
        phys_valid_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
        rough_bp_maps = np.empty((n_kf, 128, 128), dtype=np.float16)
        gyro_maps = np.empty((n_kf, 128, 128), dtype=np.float16)
        full_rms_maps = np.empty((n_kf, 128, 128), dtype=np.float16)
        tilt_maps = np.empty((n_kf, 128, 128), dtype=np.float16)

        for out_k, orig_k in enumerate(kept_indices):
            ri, li, dt_ms, causal, _ = selected_pairs[orig_k]
            r_ts = int(rgb_entries[ri][0])
            kf_ts[out_k] = r_ts
            j_pose = int(np.clip(np.searchsorted(traj10_ts, r_ts), 0, len(traj10_ts) - 1))
            if j_pose > 0 and abs(traj10_ts[j_pose - 1] - r_ts) < abs(traj10_ts[j_pose] - r_ts):
                j_pose -= 1
            ref_pos = traj10_pos[j_pose]
            ref_q = traj10_quat[j_pose]
            ref_R = Rotation.from_quat(ref_q).as_matrix()
            kf_utm[out_k] = ref_pos
            kf_quat[out_k] = ref_q
            kf_dt_ms[out_k] = dt_ms
            kf_causal[out_k] = causal

            j0 = int(np.searchsorted(traj10_ts, r_ts, side="left"))
            j1 = int(np.searchsorted(traj10_ts, r_ts + int(22e9), side="right"))
            if j1 - j0 >= 2:
                t_sl = traj10_ts[j0:j1]
                gaps = np.flatnonzero(np.diff(t_sl) > int(5e8))
                if len(gaps):
                    j1 = j0 + int(gaps[0]) + 1
            fp = build_footprint_bev_targets(
                ref_pos,
                ref_R,
                traj10_pos[j0:j1],
                traj10_yaw[j0:j1],
                traj10_phys["roughness_bp_norm"][j0:j1],
                traj10_phys["stability_gyro_norm"][j0:j1],
                traj10_phys["roughness_full_norm"][j0:j1],
                traj10_phys["tilt_deg"][j0:j1],
                traj10_phys["valid"][j0:j1] & traj10_phys["is_moving"][j0:j1],
            )
            lid = rasterize_front_lidar_bev_and_negatives(
                lid_clouds[orig_k],
                T_rtk_lidar,
                cam2ego_raw,
                K_out,
                fp["pos_mask"],
                mount_pitch_deg=MOUNT_PITCH_DEG,
                mount_roll_deg=MOUNT_ROLL_DEG,
            )
            lidar_bev[out_k] = lid["lidar_bev_feats"]
            pos_masks[out_k] = fp["pos_mask"]
            wheel_masks[out_k] = fp["wheel_mask"]
            hard_neg_masks[out_k] = lid["hard_neg_mask"]
            unlabeled_masks[out_k] = lid["unlabeled_mask"]
            cam_fov_masks[out_k] = lid["cam_fov_mask"]
            phys_valid_masks[out_k] = fp["phys_valid_mask"]
            rough_bp_maps[out_k] = fp["rough_bp_map"].astype(np.float16)
            gyro_maps[out_k] = fp["gyro_map"].astype(np.float16)
            full_rms_maps[out_k] = fp["full_rms_map"].astype(np.float16)
            tilt_maps[out_k] = fp["tilt_map"].astype(np.float16)

        kf_phys = query_window_physics(phys_ts, kf_ts, half_window_s=0.5, min_speed_mps=0.8)

        np.savez_compressed(
            out_dir / "keyframes_bev.npz",
            ts_ns=kf_ts,
            utm_xyz=kf_utm,
            quat_fixed=kf_quat,
            lidar_minus_rgb_ms=kf_dt_ms,
            lidar_causal_past=kf_causal,
            K_out=K_out.astype(np.float64),
            lidar_bev_feats=lidar_bev,
            pos_mask=pos_masks,
            wheel_mask=wheel_masks,
            hard_neg_mask=hard_neg_masks,
            unlabeled_mask=unlabeled_masks,
            cam_fov_mask=cam_fov_masks,
            phys_valid_mask=phys_valid_masks,
            rough_bp_map=rough_bp_maps,
            gyro_map=gyro_maps,
            full_rms_map=full_rms_maps,
            tilt_map=tilt_maps,
            ego_valid=kf_phys["valid"],
            ego_is_moving=kf_phys["is_moving"],
            ego_speed_mps=kf_phys["speed_mps"],
            ego_roughness_bp_mps2=kf_phys["roughness_bp_mps2"],
            ego_roughness_bp_norm=kf_phys["roughness_bp_norm"],
            ego_roughness_full_mps2=kf_phys["roughness_full_mps2"],
            ego_roughness_full_norm=kf_phys["roughness_full_norm"],
            ego_engine_energy_ratio=kf_phys["engine_energy_ratio"],
            ego_stability_gyro_norm=kf_phys["stability_gyro_norm"],
            ego_tilt_deg=kf_phys["tilt_deg"],
        )

        lighting = infer_lighting(bag, folder_tags)
        mv = traj10_phys["valid"] & traj10_phys["is_moving"]
        summary = {
            "bag": bag,
            "status": "OK",
            "old_split": row.get("split"),
            "lighting": lighting,
            "folder_tags": folder_tags,
            "elapsed_s": round(time.time() - t0, 2),
            "n_odom_sub": int(len(odom_sub)),
            "n_imu_sub": int(len(imu_sub)),
            "n_traj10": int(len(traj10_ts)),
            "n_traj10_moving": int(mv.sum()),
            "n_keyframes": int(n_kf),
            "causal_past_lidar_frac": round(float(kf_causal.mean()), 4) if n_kf else 0.0,
            "mean_pos_cells": round(float(pos_masks.sum(axis=(1, 2)).mean()), 1) if n_kf else 0.0,
            "mean_hard_neg_cells": round(float(hard_neg_masks.sum(axis=(1, 2)).mean()), 1) if n_kf else 0.0,
            "mean_unlabeled_cells": round(float(unlabeled_masks.sum(axis=(1, 2)).mean()), 1) if n_kf else 0.0,
            "utm_x_range": [float(traj10_pos[:, 0].min()), float(traj10_pos[:, 0].max())],
            "utm_y_range": [float(traj10_pos[:, 1].min()), float(traj10_pos[:, 1].max())],
            "utm_z_range": [float(traj10_pos[:, 2].min()), float(traj10_pos[:, 2].max())],
            "moving_speed_median_mps": float(np.nanmedian(traj10_phys["speed_mps"][mv])) if mv.any() else None,
            "moving_roughness_bp_norm_median": float(np.nanmedian(traj10_phys["roughness_bp_norm"][mv])) if mv.any() else None,
            "moving_roughness_bp_norm_p90": float(np.nanpercentile(traj10_phys["roughness_bp_norm"][mv], 90)) if mv.any() else None,
            "moving_roughness_full_norm_median": float(np.nanmedian(traj10_phys["roughness_full_norm"][mv])) if mv.any() else None,
            "moving_engine_ratio_median": float(np.nanmedian(traj10_phys["engine_energy_ratio"][mv])) if mv.any() else None,
            "moving_gyro_norm_median": float(np.nanmedian(traj10_phys["stability_gyro_norm"][mv])) if mv.any() else None,
            "moving_tilt_deg_median": float(np.nanmedian(traj10_phys["tilt_deg"][mv])) if mv.any() else None,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
    except Exception as exc:
        return {"bag": bag, "status": "ERROR", "error": repr(exc), "traceback": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keyframe-hz", type=float, default=1.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t_all = time.time()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    src_cfg = yaml.safe_load((ROOT / "configs/data_sources.example.yaml").read_text())
    audit_details = {x["bag"]: x for x in json.loads((ROOT / "outputs/reports/audit_details.json").read_text())}
    scene_tags = discover_scene_tags()
    eligible, excluded = load_eligible_bags(src_cfg)
    if args.limit > 0:
        eligible = eligible[: args.limit]

    print(f"Phase 1 single-pass extraction: {len(eligible)} eligible 100Hz bags ({len(excluded)} excluded), workers={args.workers} -> {out_root}", flush=True)

    tasks = []
    for row in eligible:
        bag = row["bag"]
        cal = audit_details[bag]["calibration"]["parameters"]
        tasks.append((row, src_cfg, cal, scene_tags.get(bag, []), str(out_root), args.keyframe_hz, args.force))

    results = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        futs = {pool.submit(process_single_bag, t): t[0]["bag"] for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if res.get("status") == "OK":
                print(
                    f"[OK] {res['bag']:28s} | {res['lighting']:5s} | tags={str(res['folder_tags']):18s} | "
                    f"kf={res['n_keyframes']:4d} | v={res['moving_speed_median_mps'] or 0:4.2f} | "
                    f"bp_norm={res['moving_roughness_bp_norm_median'] or 0:.3f} | eng={res['moving_engine_ratio_median'] or 0:.2f} | {res['elapsed_s']}s",
                    flush=True,
                )
            else:
                print(f"[!!] {res['bag']}: {res.get('status')} {res.get('error', res.get('reason'))}", flush=True)

    results.sort(key=lambda x: x["bag"])
    manifest = {
        "phase": "Phase1_Physics_SelfSupervised_Traversability_Extraction",
        "out_root": str(out_root),
        "elapsed_total_s": round(time.time() - t_all, 2),
        "keyframe_hz": args.keyframe_hz,
        "imu_effective_hz": 50.0,
        "mount_correction_deg": {"pitch": MOUNT_PITCH_DEG, "roll": MOUNT_ROLL_DEG},
        "pitch_sign_flipped": True,
        "imu_bandpass_hz": [0.5, 6.0],
        "bev_spec": {"x_m": [0.0, 32.0], "y_m": [-16.0, 16.0], "res_m": 0.25, "shape": [128, 128]},
        "n_eligible": len(eligible),
        "n_ok": sum(r.get("status") == "OK" for r in results),
        "n_errors": sum(r.get("status") == "ERROR" for r in results),
        "total_keyframes": sum(r.get("n_keyframes", 0) for r in results if r.get("status") == "OK"),
        "excluded_bags": excluded,
        "bags": results,
        "test_accessed": False,
        "CVAT_modified": False,
    }
    (out_root / "phase1_extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"\nDONE Phase 1 extraction in {manifest['elapsed_total_s']}s: "
        f"{manifest['n_ok']}/{manifest['n_eligible']} bags OK, {manifest['total_keyframes']} total keyframes.",
        flush=True,
    )


if __name__ == "__main__":
    main()
