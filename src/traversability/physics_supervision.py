# -*- coding: utf-8 -*-
"""Phase 1 Physics Self-Supervision Engine for Off-Road / Agricultural Traversability.

Key physically-verified design choices (from SCI 6-bag read-only audit):
  1. Explicit unit conversion: chassis /imu/data publishes linear_acceleration in g
     (convert via * 9.80665 -> m/s^2) and angular_velocity in deg/s (convert via
     deg2rad -> rad/s) at 100 Hz.
  2. Bandpass terrain-roughness isolation (0.5-6.0 Hz Butterworth zero-phase):
     isolates the 2.4-2.7 Hz tire/suspension terrain-excitation band while rejecting
     both DC gravity and the 14.36 Hz tractor engine harmonic observed on smooth roads.
  3. Velocity normalization (/ sqrt(v + 0.5)) so fast smooth village asphalt does not
     score rougher than slow bumpy dirt tracks.
  4. Exp-1-verified ENU pitch-sign fix and static LiDAR/camera mounting correction
     (-0.99 deg pitch, -2.46 deg roll) for accurate future-footprint & BEV alignment.
  5. Positive-Unlabeled (PU) + geometric hard-negative BEV label decomposition:
     - pos_mask: physically traversed tractor footprint + continuous IMU physics costs
     - hard_neg_mask: rigid non-overhanging 3D LiDAR obstacles or deep ditches (never traversed)
     - unlabeled_mask: in-FOV observed regions neither traversed nor rigid obstacles
       (captures coplanar farmland/verges for PU & Evidential Uncertainty training).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from src.geometry.pose_graph import fix_odom_quaternion_pitch, static_mounting_matrix

GRAVITY_MPS2 = 9.80665

# Default single-front-view BEV grid specification (128 x 128 at 0.25 m resolution)
BEV_X_MIN = 0.0
BEV_X_MAX = 32.0
BEV_Y_MIN = -16.0
BEV_Y_MAX = 16.0
BEV_RES_M = 0.25
BEV_H = int(round((BEV_X_MAX - BEV_X_MIN) / BEV_RES_M))  # 128 (forward x)
BEV_W = int(round((BEV_Y_MAX - BEV_Y_MIN) / BEV_RES_M))  # 128 (left +y .. right -y)


def _butter_bandpass_zero_phase(x: np.ndarray, fs: float, lo_hz: float, hi_hz: float, order: int = 4) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter cleanly; return zeros if segment too short."""
    if len(x) < max(30, order * 6) or fs <= 2.0 * hi_hz:
        return np.zeros_like(x, dtype=float)
    sos = butter(order, [lo_hz, hi_hz], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x - np.mean(x))


def compute_imu_physics_timeseries(
    imu_ts_ns: np.ndarray,
    imu_acc_raw: np.ndarray,
    imu_gyro_raw: np.ndarray,
    odom_ts_ns: np.ndarray,
    odom_pos: np.ndarray,
    odom_quat: np.ndarray,
    acc_in_g: bool = True,
    gyro_in_deg: bool = True,
    flip_odom_pitch: bool = True,
    bp_lo_hz: float = 0.5,
    bp_hi_hz: float = 6.0,
    engine_lo_hz: float = 10.0,
    engine_hi_hz: float = 25.0,
    max_gap_s: float = 0.15,
    target_fs_hz: float = 100.0,
) -> dict:
    """Compute unit-corrected, bandpass-filtered 100 Hz physical interaction channels.

    Resamples contiguous IMU segments (splitting at any gap > max_gap_s) onto a
    uniform target_fs_hz grid so Butterworth filtering is exact and never crosses
    sensor dropouts.

    Returns dict with aligned 100 Hz arrays:
      ts_ns, acc_z_full_mps2, acc_z_bp_mps2, acc_z_eng_mps2,
      gyro_rp_rads, speed_mps, pitch_deg, roll_deg, valid_segment_id
    """
    t_imu = np.asarray(imu_ts_ns, dtype=np.int64)
    acc = np.asarray(imu_acc_raw, dtype=float)
    gyro = np.asarray(imu_gyro_raw, dtype=float)
    t_odom = np.asarray(odom_ts_ns, dtype=np.int64)
    pos = np.asarray(odom_pos, dtype=float)
    quat = fix_odom_quaternion_pitch(np.asarray(odom_quat, dtype=float), flip_pitch=flip_odom_pitch)

    # Deduplicate and sort strictly increasing timestamps
    _, ui = np.unique(t_imu, return_index=True)
    t_imu, acc, gyro = t_imu[ui], acc[ui], gyro[ui]
    _, uo = np.unique(t_odom, return_index=True)
    t_odom, pos, quat = t_odom[uo], pos[uo], quat[uo]

    # Unit normalization
    if acc_in_g:
        acc_mps2 = acc * GRAVITY_MPS2
    else:
        acc_mps2 = acc.copy()
    if gyro_in_deg:
        gyro_rads = np.deg2rad(gyro)
    else:
        gyro_rads = gyro.copy()

    # Estimate vehicle horizontal speed from /odom positions (smoothed over 0.2s)
    t_odom_s = (t_odom - t_odom[0]) / 1e9
    if len(t_odom) >= 5:
        vx = np.gradient(pos[:, 0], t_odom_s)
        vy = np.gradient(pos[:, 1], t_odom_s)
        odom_speed = np.hypot(vx, vy)
        # Clip obvious gap spikes
        odom_dt = np.diff(t_odom_s, prepend=t_odom_s[0] - 0.01)
        odom_speed = np.where(odom_dt > max_gap_s, 0.0, np.clip(odom_speed, 0.0, 20.0))
    else:
        odom_speed = np.zeros(len(t_odom), dtype=float)

    # Corrected intrinsic ZYX Euler angles (yaw, pitch, roll) in degrees
    ypr_deg = Rotation.from_quat(quat).as_euler("ZYX", degrees=True)
    odom_pitch_deg = ypr_deg[:, 1]
    odom_roll_deg = ypr_deg[:, 2]

    # Split IMU into contiguous segments where dt <= max_gap_s
    dt_s = np.diff(t_imu) / 1e9
    splits = np.r_[0, np.flatnonzero(dt_s > max_gap_s) + 1, len(t_imu)]

    out_t, out_az_full, out_az_bp, out_az_eng, out_grp, out_spd, out_p, out_r, out_seg = (
        [], [], [], [], [], [], [], [], []
    )
    dt_ns = int(round(1e9 / target_fs_hz))
    t0_ref = int(t_imu[0])

    for seg_id, (s0, s1) in enumerate(zip(splits[:-1], splits[1:])):
        if s1 - s0 < 50:  # Need >= 0.5s for clean filtering
            continue
        ts_seg = t_imu[s0:s1]
        # Uniform 100 Hz grid inside [ts_seg[0], ts_seg[-1]]
        grid_t = np.arange(ts_seg[0], ts_seg[-1], dt_ns, dtype=np.int64)
        if len(grid_t) < 50:
            continue
        ts_rel = (ts_seg - t0_ref) / 1e9
        gr_rel = (grid_t - t0_ref) / 1e9

        az_u = np.interp(gr_rel, ts_rel, acc_mps2[s0:s1, 2])
        gx_u = np.interp(gr_rel, ts_rel, gyro_rads[s0:s1, 0])
        gy_u = np.interp(gr_rel, ts_rel, gyro_rads[s0:s1, 1])

        az_zero = az_u - np.mean(az_u)
        az_bp = _butter_bandpass_zero_phase(az_u, target_fs_hz, bp_lo_hz, bp_hi_hz, order=4)
        az_eng = _butter_bandpass_zero_phase(az_u, target_fs_hz, engine_lo_hz, engine_hi_hz, order=4)
        # High-pass/bandpass roll+pitch angular rate (0.3-6.0 Hz removes slow turn banking DC while keeping bumps/ruts)
        gx_bp = _butter_bandpass_zero_phase(gx_u, target_fs_hz, 0.3, bp_hi_hz, order=4)
        gy_bp = _butter_bandpass_zero_phase(gy_u, target_fs_hz, 0.3, bp_hi_hz, order=4)
        grp = np.hypot(gx_bp, gy_bp)

        # Interpolate odom speed, pitch, roll onto the same uniform grid
        odom_rel = (t_odom - t0_ref) / 1e9
        spd_u = np.interp(gr_rel, odom_rel, odom_speed, left=0.0, right=0.0)
        p_u = np.interp(gr_rel, odom_rel, odom_pitch_deg, left=0.0, right=0.0)
        r_u = np.interp(gr_rel, odom_rel, odom_roll_deg, left=0.0, right=0.0)

        out_t.append(grid_t)
        out_az_full.append(az_zero)
        out_az_bp.append(az_bp)
        out_az_eng.append(az_eng)
        out_grp.append(grp)
        out_spd.append(spd_u)
        out_p.append(p_u)
        out_r.append(r_u)
        out_seg.append(np.full(len(grid_t), seg_id, dtype=np.int32))

    if not out_t:
        empty = np.empty(0, dtype=float)
        return {
            "ts_ns": np.empty(0, dtype=np.int64),
            "acc_z_full_mps2": empty,
            "acc_z_bp_mps2": empty,
            "acc_z_eng_mps2": empty,
            "gyro_rp_rads": empty,
            "speed_mps": empty,
            "pitch_deg": empty,
            "roll_deg": empty,
            "segment_id": np.empty(0, dtype=np.int32),
            "fs_hz": target_fs_hz,
        }

    return {
        "ts_ns": np.concatenate(out_t),
        "acc_z_full_mps2": np.concatenate(out_az_full),
        "acc_z_bp_mps2": np.concatenate(out_az_bp),
        "acc_z_eng_mps2": np.concatenate(out_az_eng),
        "gyro_rp_rads": np.concatenate(out_grp),
        "speed_mps": np.concatenate(out_spd),
        "pitch_deg": np.concatenate(out_p),
        "roll_deg": np.concatenate(out_r),
        "segment_id": np.concatenate(out_seg),
        "fs_hz": target_fs_hz,
    }


def query_window_physics(
    phys_ts: dict,
    query_ts_ns: np.ndarray,
    half_window_s: float = 0.5,
    min_speed_mps: float = 0.8,
) -> dict:
    """Compute centered window physical interaction costs at arbitrary query timestamps."""
    ts = phys_ts["ts_ns"]
    n_q = len(query_ts_ns)
    out = {
        "valid": np.zeros(n_q, dtype=bool),
        "is_moving": np.zeros(n_q, dtype=bool),
        "speed_mps": np.full(n_q, np.nan, dtype=np.float32),
        "roughness_bp_mps2": np.full(n_q, np.nan, dtype=np.float32),
        "roughness_bp_norm": np.full(n_q, np.nan, dtype=np.float32),
        "roughness_full_mps2": np.full(n_q, np.nan, dtype=np.float32),
        "roughness_full_norm": np.full(n_q, np.nan, dtype=np.float32),
        "engine_rms_mps2": np.full(n_q, np.nan, dtype=np.float32),
        "engine_energy_ratio": np.full(n_q, np.nan, dtype=np.float32),
        "stability_gyro_rads": np.full(n_q, np.nan, dtype=np.float32),
        "stability_gyro_norm": np.full(n_q, np.nan, dtype=np.float32),
        "tilt_deg": np.full(n_q, np.nan, dtype=np.float32),
        "pitch_deg": np.full(n_q, np.nan, dtype=np.float32),
        "roll_deg": np.full(n_q, np.nan, dtype=np.float32),
    }
    if len(ts) < 20 or n_q == 0:
        return out

    hw_ns = int(round(half_window_s * 1e9))
    min_samples = max(25, int(0.6 * 2.0 * half_window_s * phys_ts["fs_hz"]))

    az_full = phys_ts["acc_z_full_mps2"]
    az_bp = phys_ts["acc_z_bp_mps2"]
    az_eng = phys_ts["acc_z_eng_mps2"]
    grp = phys_ts["gyro_rp_rads"]
    spd = phys_ts["speed_mps"]
    pitch = phys_ts["pitch_deg"]
    roll = phys_ts["roll_deg"]
    seg = phys_ts["segment_id"]

    lo_idx = np.searchsorted(ts, query_ts_ns - hw_ns, side="left")
    hi_idx = np.searchsorted(ts, query_ts_ns + hw_ns, side="right")

    for k in range(n_q):
        i0, i1 = int(lo_idx[k]), int(hi_idx[k])
        if i1 - i0 < min_samples:
            continue
        # Ensure window does not span across a dropout segment boundary
        if seg[i0] != seg[i1 - 1]:
            continue
        v = float(np.median(spd[i0:i1]))
        bp_rms = float(np.sqrt(np.mean(az_bp[i0:i1] ** 2)))
        full_rms = float(np.sqrt(np.mean(az_full[i0:i1] ** 2)))
        eng_rms = float(np.sqrt(np.mean(az_eng[i0:i1] ** 2)))
        g_rms = float(np.sqrt(np.mean(grp[i0:i1] ** 2)))
        p_med = float(np.median(pitch[i0:i1]))
        r_med = float(np.median(roll[i0:i1]))
        denom = float(np.sqrt(max(v, 0.0) + 0.5))

        out["valid"][k] = True
        out["is_moving"][k] = v >= min_speed_mps
        out["speed_mps"][k] = v
        out["roughness_bp_mps2"][k] = bp_rms
        out["roughness_bp_norm"][k] = bp_rms / denom
        out["roughness_full_mps2"][k] = full_rms
        out["roughness_full_norm"][k] = full_rms / denom
        out["engine_rms_mps2"][k] = eng_rms
        out["engine_energy_ratio"][k] = float((eng_rms ** 2) / (bp_rms ** 2 + eng_rms ** 2 + 1e-12))
        out["stability_gyro_rads"][k] = g_rms
        out["stability_gyro_norm"][k] = g_rms / denom
        out["pitch_deg"][k] = p_med
        out["roll_deg"][k] = r_med
        out["tilt_deg"][k] = float(np.hypot(p_med, r_med))

    return out


def bev_xy_to_rc(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map ego metric (x forward, y left) to BEV grid indices (row r, col c).

    Row 0 = x_min (near), Row H-1 = x_max (far).
    Col 0 = y_max (left +16m), Col W-1 = y_min (right -16m) so top-down visualization
    matches driver's left-to-right view naturally!
    """
    r = np.floor((x - BEV_X_MIN) / BEV_RES_M).astype(np.int32)
    c = np.floor((BEV_Y_MAX - y) / BEV_RES_M).astype(np.int32)
    ok = (r >= 0) & (r < BEV_H) & (c >= 0) & (c < BEV_W)
    return r, c, ok


def build_footprint_bev_targets(
    ref_pos: np.ndarray,
    ref_rot_mat: np.ndarray,
    future_pos: np.ndarray,
    future_yaw: np.ndarray,
    future_rough_bp: np.ndarray,
    future_gyro: np.ndarray,
    future_full_rms: np.ndarray,
    future_tilt: np.ndarray,
    future_valid: np.ndarray,
    track_half_width_m: float = 1.05,
    wheel_center_m: float = 0.82,
    wheel_half_width_m: float = 0.25,
) -> dict:
    """Rasterize tractor's future traversed footprint and continuous IMU physics costs in ego BEV.

    Args:
        ref_pos: (3,) keyframe RTK position in world UTM.
        ref_rot_mat: (3, 3) Exp-1-corrected keyframe R_world_ego.
        future_pos: (M, 3) future UTM trajectory points (sampled ~0.2m-0.5m).
        future_yaw: (M,) future heading in world frame (rad).
        future_*: (M,) physical cost values at each future waypoint.
    """
    pos_count = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    wheel_mask = np.zeros((BEV_H, BEV_W), dtype=np.uint8)
    sum_bp = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    sum_gyro = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    sum_full = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    sum_tilt = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    phys_count = np.zeros((BEV_H, BEV_W), dtype=np.float32)

    if len(future_pos) < 2:
        return {
            "pos_mask": np.zeros((BEV_H, BEV_W), dtype=np.uint8),
            "wheel_mask": wheel_mask,
            "phys_valid_mask": np.zeros((BEV_H, BEV_W), dtype=np.uint8),
            "rough_bp_map": np.full((BEV_H, BEV_W), np.nan, dtype=np.float32),
            "gyro_map": np.full((BEV_H, BEV_W), np.nan, dtype=np.float32),
            "full_rms_map": np.full((BEV_H, BEV_W), np.nan, dtype=np.float32),
            "tilt_map": np.full((BEV_H, BEV_W), np.nan, dtype=np.float32),
            "traj_ego_xy": np.empty((0, 2), dtype=np.float32),
        }

    # Transform future trajectory to ego frame
    ego_pts = (future_pos - ref_pos) @ ref_rot_mat
    # Compute local tangent in ego XY at original waypoints
    dxy = np.gradient(ego_pts[:, :2], axis=0)
    dn = np.linalg.norm(dxy, axis=1, keepdims=True)
    # Fallback to transformed world heading if stationary
    ref_yaw = float(np.arctan2(ref_rot_mat[1, 0], ref_rot_mat[0, 0]))
    rel_yaw = future_yaw - ref_yaw
    tang = np.where(dn > 1e-4, dxy / np.maximum(dn, 1e-6), np.c_[np.cos(rel_yaw), np.sin(rel_yaw)])

    # Densify longitudinally along consecutive segments (<= 0.12m step, < half BEV cell)
    # so high-speed 10 Hz trajectories (e.g., 4-8 m/s highway) NEVER produce striping gaps!
    max_step_m = 0.12
    seg_vecs = ego_pts[1:, :2] - ego_pts[:-1, :2]
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    need_sub = (seg_lens > max_step_m) & (seg_lens <= 3.0)

    if np.any(need_sub):
        xy_chunks = [ego_pts[:, :2]]
        tang_chunks = [tang]
        bp_chunks = [future_rough_bp]
        gy_chunks = [future_gyro]
        fl_chunks = [future_full_rms]
        tl_chunks = [future_tilt]
        val_chunks = [future_valid.astype(bool)]

        for idx_s in np.flatnonzero(need_sub):
            n_sub = int(np.ceil(seg_lens[idx_s] / max_step_m))
            alphas = np.arange(1, n_sub, dtype=np.float64) / float(n_sub)
            p0, p1 = ego_pts[idx_s, :2], ego_pts[idx_s + 1, :2]
            xy_sub = p0[None, :] + alphas[:, None] * (p1 - p0)[None, :]
            t_seg = seg_vecs[idx_s] / seg_lens[idx_s]
            tang_sub = np.broadcast_to(t_seg[None, :], (len(alphas), 2)).copy()

            v0 = bool(future_valid[idx_s]) and bool(np.isfinite(future_rough_bp[idx_s]))
            v1 = bool(future_valid[idx_s + 1]) and bool(np.isfinite(future_rough_bp[idx_s + 1]))
            if v0 and v1:
                w1 = alphas
                w0 = 1.0 - alphas
                val_sub = np.ones(len(alphas), dtype=bool)
                bp_sub = w0 * future_rough_bp[idx_s] + w1 * future_rough_bp[idx_s + 1]
                gy_sub = w0 * future_gyro[idx_s] + w1 * future_gyro[idx_s + 1]
                fl_sub = w0 * future_full_rms[idx_s] + w1 * future_full_rms[idx_s + 1]
                tl_sub = w0 * future_tilt[idx_s] + w1 * future_tilt[idx_s + 1]
            elif v0:
                val_sub = alphas < 0.5
                bp_sub = np.full(len(alphas), future_rough_bp[idx_s], dtype=np.float64)
                gy_sub = np.full(len(alphas), future_gyro[idx_s], dtype=np.float64)
                fl_sub = np.full(len(alphas), future_full_rms[idx_s], dtype=np.float64)
                tl_sub = np.full(len(alphas), future_tilt[idx_s], dtype=np.float64)
            elif v1:
                val_sub = alphas >= 0.5
                bp_sub = np.full(len(alphas), future_rough_bp[idx_s + 1], dtype=np.float64)
                gy_sub = np.full(len(alphas), future_gyro[idx_s + 1], dtype=np.float64)
                fl_sub = np.full(len(alphas), future_full_rms[idx_s + 1], dtype=np.float64)
                tl_sub = np.full(len(alphas), future_tilt[idx_s + 1], dtype=np.float64)
            else:
                val_sub = np.zeros(len(alphas), dtype=bool)
                bp_sub = np.full(len(alphas), np.nan, dtype=np.float64)
                gy_sub = np.full(len(alphas), np.nan, dtype=np.float64)
                fl_sub = np.full(len(alphas), np.nan, dtype=np.float64)
                tl_sub = np.full(len(alphas), np.nan, dtype=np.float64)

            xy_chunks.append(xy_sub)
            tang_chunks.append(tang_sub)
            bp_chunks.append(bp_sub)
            gy_chunks.append(gy_sub)
            fl_chunks.append(fl_sub)
            tl_chunks.append(tl_sub)
            val_chunks.append(val_sub)

        dense_xy = np.concatenate(xy_chunks, axis=0)
        dense_tang = np.concatenate(tang_chunks, axis=0)
        dense_bp = np.concatenate(bp_chunks, axis=0)
        dense_gy = np.concatenate(gy_chunks, axis=0)
        dense_fl = np.concatenate(fl_chunks, axis=0)
        dense_tl = np.concatenate(tl_chunks, axis=0)
        dense_val = np.concatenate(val_chunks, axis=0)
    else:
        dense_xy = ego_pts[:, :2]
        dense_tang = tang
        dense_bp = future_rough_bp
        dense_gy = future_gyro
        dense_fl = future_full_rms
        dense_tl = future_tilt
        dense_val = future_valid.astype(bool)

    # Left normal (-ty, tx)
    left_n = np.c_[-dense_tang[:, 1], dense_tang[:, 0]]

    # Lateral offsets across tractor swath at 0.12m spacing (denser than 0.25m BEV cell -> hole-free!)
    lat_offsets = np.arange(-track_half_width_m, track_half_width_m + 1e-6, 0.12)
    is_wheel_lat = (np.abs(np.abs(lat_offsets) - wheel_center_m) <= wheel_half_width_m)

    # Vectorized rasterization
    # Shape: (M_dense, L, 2)
    swath = dense_xy[:, None, :] + left_n[:, None, :] * lat_offsets[None, :, None]
    r, c, ok = bev_xy_to_rc(swath[:, :, 0], swath[:, :, 1])

    m_idx, l_idx = np.nonzero(ok)
    if len(m_idx) > 0:
        rr = r[m_idx, l_idx]
        cc = c[m_idx, l_idx]
        np.add.at(pos_count, (rr, cc), 1.0)
        w_hit = is_wheel_lat[l_idx]
        if w_hit.any():
            wheel_mask[rr[w_hit], cc[w_hit]] = 1

        pv = dense_val[m_idx] & np.isfinite(dense_bp[m_idx])
        if pv.any():
            rrp, ccp, mp = rr[pv], cc[pv], m_idx[pv]
            np.add.at(phys_count, (rrp, ccp), 1.0)
            np.add.at(sum_bp, (rrp, ccp), dense_bp[mp])
            np.add.at(sum_gyro, (rrp, ccp), dense_gy[mp])
            np.add.at(sum_full, (rrp, ccp), dense_fl[mp])
            np.add.at(sum_tilt, (rrp, ccp), dense_tl[mp])

    has_phys = phys_count > 0
    rough_bp_map = np.full((BEV_H, BEV_W), np.nan, dtype=np.float32)
    gyro_map = np.full((BEV_H, BEV_W), np.nan, dtype=np.float32)
    full_rms_map = np.full((BEV_H, BEV_W), np.nan, dtype=np.float32)
    tilt_map = np.full((BEV_H, BEV_W), np.nan, dtype=np.float32)
    rough_bp_map[has_phys] = sum_bp[has_phys] / phys_count[has_phys]
    gyro_map[has_phys] = sum_gyro[has_phys] / phys_count[has_phys]
    full_rms_map[has_phys] = sum_full[has_phys] / phys_count[has_phys]
    tilt_map[has_phys] = sum_tilt[has_phys] / phys_count[has_phys]

    in_roi = (ego_pts[:, 0] >= BEV_X_MIN) & (ego_pts[:, 0] <= BEV_X_MAX) & (ego_pts[:, 1] >= BEV_Y_MIN) & (ego_pts[:, 1] <= BEV_Y_MAX)
    return {
        "pos_mask": (pos_count > 0).astype(np.uint8),
        "wheel_mask": wheel_mask,
        "phys_valid_mask": has_phys.astype(np.uint8),
        "rough_bp_map": rough_bp_map,
        "gyro_map": gyro_map,
        "full_rms_map": full_rms_map,
        "tilt_map": tilt_map,
        "traj_ego_xy": ego_pts[in_roi, :2].astype(np.float32),
    }


def rasterize_front_lidar_bev_and_negatives(
    xyz_lidar: np.ndarray,
    T_rtk_lidar: np.ndarray,
    cam2ego_raw: np.ndarray,
    K_out: np.ndarray,
    pos_mask: np.ndarray,
    mount_pitch_deg: float = -0.99,
    mount_roll_deg: float = -2.46,
    img_w: int = 960,
    img_h: int = 768,
) -> dict:
    """Build 8-channel front-LiDAR BEV features, camera FOV mask, and PU/hard-negative masks.

    Channels (8 x 128 x 128, float16):
      0: hit_mask (0/1)
      1: log1p(point_count)
      2: z_min_rel (relative to fitted local ground plane, m)
      3: z_max_rel (clipped to [-2.0, 3.0] m)
      4: z_mean_rel
      5: z_std
      6: height_span (z_max - z_min)
      7: local_grad_z (finite-difference gradient magnitude of z_min_rel)

    Hard negatives (rigid non-overhanging obstacles or deep ditches, NEVER overlapping pos_mask):
      - Tall rigid obstacle: count >= 3, z_max_rel > 0.65m, height_span > 0.35m, z_min_rel < 1.6m (excludes high tree canopy!)
      - Negative obstacle (ditch / embankment drop): count >= 3, z_min_rel < -0.50m
    """
    D_mount = static_mounting_matrix(mount_pitch_deg, mount_roll_deg)
    T_eff = D_mount @ np.asarray(T_rtk_lidar, dtype=float)
    C_eff = D_mount @ np.asarray(cam2ego_raw, dtype=float)

    pts = np.asarray(xyz_lidar, dtype=float)
    ok_fin = np.isfinite(pts).all(1)
    rng = np.linalg.norm(pts, axis=1)
    pts = pts[ok_fin & (rng >= 2.0) & (rng <= 40.0)]
    ego = pts @ T_eff[:3, :3].T + T_eff[:3, 3]

    # Fit robust near-field ground plane in ego frame (adapts to hills/bridges automatically)
    near_g = ego[(ego[:, 0] > 3.5) & (ego[:, 0] < 16.0) & (np.abs(ego[:, 1]) < 3.0) & (ego[:, 2] > -4.6) & (ego[:, 2] < -2.0)]
    plane_n = np.array([0.0, 0.0, 1.0], dtype=float)
    plane_c = np.array([8.0, 0.0, -3.30], dtype=float)
    if len(near_g) >= 30:
        q = near_g
        for _ in range(2):
            c_m = np.median(q, axis=0)
            _, _, vh = np.linalg.svd(q - c_m, full_matrices=False)
            n = vh[-1]
            if n[2] < 0:
                n = -n
            res = np.abs((q - c_m) @ n)
            q_next = q[res <= max(0.06, min(0.18, 2.5 * float(np.median(res))))]
            if len(q_next) < 20:
                break
            q = q_next
        c_m = q.mean(axis=0)
        _, _, vh = np.linalg.svd(q - c_m, full_matrices=False)
        n = vh[-1]
        if n[2] < 0:
            n = -n
        if abs(n[2]) >= 0.85:
            plane_n, plane_c = n, c_m

    # Ground z function z_g(x, y) from plane (p - c) . n = 0
    def ground_z_xy(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        return plane_c[2] - (plane_n[0] * (x_arr - plane_c[0]) + plane_n[1] * (y_arr - plane_c[1])) / plane_n[2]

    z_rel = ego[:, 2] - ground_z_xy(ego[:, 0], ego[:, 1])
    # Exclude extreme overhead clutter > 3.5m above road or underground noise < -2.5m
    in_h = (z_rel >= -2.5) & (z_rel <= 3.5)
    ego = ego[in_h]
    z_rel = z_rel[in_h]

    r, c, ok = bev_xy_to_rc(ego[:, 0], ego[:, 1])
    r, c, zr = r[ok], c[ok], z_rel[ok]

    count = np.zeros((BEV_H, BEV_W), dtype=np.int32)
    z_min = np.full((BEV_H, BEV_W), np.inf, dtype=np.float32)
    z_max = np.full((BEV_H, BEV_W), -np.inf, dtype=np.float32)
    z_sum = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    z_sq = np.zeros((BEV_H, BEV_W), dtype=np.float32)

    if len(r) > 0:
        np.add.at(count, (r, c), 1)
        np.minimum.at(z_min, (r, c), zr.astype(np.float32))
        np.maximum.at(z_max, (r, c), zr.astype(np.float32))
        np.add.at(z_sum, (r, c), zr.astype(np.float32))
        np.add.at(z_sq, (r, c), (zr ** 2).astype(np.float32))

    hit = count > 0
    z_mean = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    z_std = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    h_span = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    z_min_out = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    z_max_out = np.zeros((BEV_H, BEV_W), dtype=np.float32)

    z_min_out[hit] = np.clip(z_min[hit], -2.0, 3.0)
    z_max_out[hit] = np.clip(z_max[hit], -2.0, 3.0)
    z_mean[hit] = z_sum[hit] / count[hit]
    var = np.maximum(0.0, (z_sq[hit] / count[hit]) - (z_mean[hit] ** 2))
    z_std[hit] = np.sqrt(var)
    h_span[hit] = np.clip(z_max[hit] - z_min[hit], 0.0, 4.0)

    # Local elevation gradient magnitude on observed cells
    gx = np.zeros_like(z_min_out)
    gy = np.zeros_like(z_min_out)
    vx = hit[1:, :] & hit[:-1, :]
    vy = hit[:, 1:] & hit[:, :-1]
    gx[1:, :][vx] = np.abs(z_min_out[1:, :][vx] - z_min_out[:-1, :][vx])
    gy[:, 1:][vy] = np.abs(z_min_out[:, 1:][vy] - z_min_out[:, :-1][vy])
    grad_z = np.hypot(gx, gy)

    feats = np.stack([
        hit.astype(np.float32),
        np.log1p(count.astype(np.float32)),
        z_min_out,
        z_max_out,
        z_mean,
        z_std,
        h_span,
        grad_z,
    ], axis=0).astype(np.float16)

    # Compute exact front-camera FOV mask on BEV grid (using fitted ground height)
    xs = BEV_X_MIN + (np.arange(BEV_H) + 0.5) * BEV_RES_M
    ys = BEV_Y_MAX - (np.arange(BEV_W) + 0.5) * BEV_RES_M
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = ground_z_xy(xx, yy)
    grid_ego = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    grid_cam = (grid_ego - C_eff[:3, 3]) @ C_eff[:3, :3]
    h_proj = grid_cam @ np.asarray(K_out, dtype=float).T
    depth_c = h_proj[:, 2]
    uv = h_proj[:, :2] / np.where(np.abs(depth_c[:, None]) > 1e-6, depth_c[:, None], np.nan)
    cam_fov = (
        (depth_c > 0.5)
        & np.isfinite(uv).all(1)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < img_w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < img_h)
    ).reshape(BEV_H, BEV_W)

    # Hard negative obstacle mining (rigid obstacles & ditches, strictly disjoint from pos_mask!)
    pos_bool = pos_mask.astype(bool)
    tall_rigid = (count >= 3) & (z_max_out > 0.65) & (h_span > 0.35) & (z_min_out < 1.60)
    deep_ditch = (count >= 3) & (z_min_out < -0.50)
    hard_neg = (tall_rigid | deep_ditch) & (~pos_bool)

    # Unlabeled region inside camera FOV (neither driven positive nor geometric hard negative)
    unlabeled = cam_fov & (~pos_bool) & (~hard_neg)

    return {
        "lidar_bev_feats": feats,
        "cam_fov_mask": cam_fov.astype(np.uint8),
        "hard_neg_mask": hard_neg.astype(np.uint8),
        "unlabeled_mask": unlabeled.astype(np.uint8),
        "ground_plane_normal": plane_n.astype(np.float32),
        "ground_plane_center": plane_c.astype(np.float32),
    }


def assign_spatial_split(
    utm_y: float,
    cut_utm_y: float = 4090552.0,
    buffer_m: float = 60.0,
) -> str:
    """Zero-leakage StreamMapNet-style geographic split from Experiment 4.

    - utm_y > cut_utm_y + buffer_m/2 -> 'train'
    - utm_y < cut_utm_y - buffer_m/2 -> 'val'
    - inside the 60m corridor -> 'buffer' (excluded from both train and val)
    """
    half = buffer_m / 2.0
    if utm_y > cut_utm_y + half:
        return "train"
    if utm_y < cut_utm_y - half:
        return "val"
    return "buffer"
