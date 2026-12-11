# -*- coding: utf-8 -*-
"""Attitude/mounting physical correction, scan-to-submap ICP, and SE(3) pose-graph optimization.

Replaces brittle open-loop pairwise ICP chains with:
1. Optional verified ENU pitch-sign correction and static mounting alignment.
2. Point-to-plane scan-to-submap ICP with Huber IRLS and adaptive turn gating.
3. Joint nonlinear SE(3) pose-graph optimization combining:
   - Scan-to-submap / consecutive LiDAR registration factors,
   - Non-consecutive spatial-overlap factors (loop/multi-stride constraints),
   - Weak RTK/odom anchoring factors (preventing long-window Z/XY drift).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map from se(3) [rotvec(3), trans(3)] to 4x4 SE(3)."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """Logarithm map from 4x4 SE(3) to [rotvec(3), trans(3)]."""
    rot = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    return np.concatenate([rot, T[:3, 3]])


def apply_se3(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.asarray(pts, float) @ T[:3, :3].T + T[:3, 3]


def voxel_downsample(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    if len(pts) == 0:
        return pts.copy()
    keys = np.floor(pts[:, :3] / voxel_size).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


def fix_odom_quaternion_pitch(quaternions: np.ndarray, flip_pitch: bool = True) -> np.ndarray:
    """Fix inverted intrinsic ZYX pitch in /odom quaternions (xyzw order).

    In right-handed ENU (x-fwd, y-left, z-up), nose-up climb corresponds to
    negative rotation around +y. Verified across 31 bags (79,129 windows, r=+0.80)
    that raw /odom encodes aviation +pitch = nose-up directly as +y rotation.
    """
    q = np.asarray(quaternions, float)
    single = q.ndim == 1
    if single:
        q = q[None, :]
    if not flip_pitch:
        return q[0] if single else q.copy()
    ypr = Rotation.from_quat(q).as_euler("ZYX", degrees=False)
    ypr[:, 1] = -ypr[:, 1]
    out = Rotation.from_euler("ZYX", ypr, degrees=False).as_quat()
    return out[0] if single else out


def fix_pose_matrix_pitch(E: np.ndarray, flip_pitch: bool = True) -> np.ndarray:
    """Flip intrinsic ZYX pitch of a 4x4 pose matrix while keeping position and yaw/roll."""
    E2 = np.asarray(E, float).copy()
    if not flip_pitch:
        return E2
    ypr = Rotation.from_matrix(E2[:3, :3]).as_euler("ZYX", degrees=False)
    ypr[1] = -ypr[1]
    E2[:3, :3] = Rotation.from_euler("ZYX", ypr, degrees=False).as_matrix()
    return E2


def static_mounting_matrix(d_pitch_deg: float = 0.0, d_roll_deg: float = 0.0, d_yaw_deg: float = 0.0) -> np.ndarray:
    """Return 4x4 rigid rotation D_mount in ego frame correcting static sensor-unit tilt."""
    D = np.eye(4, dtype=float)
    D[:3, :3] = Rotation.from_euler("ZYX", [d_yaw_deg, d_pitch_deg, d_roll_deg], degrees=True).as_matrix()
    return D


def estimate_normals(pts: np.ndarray, k: int = 16) -> np.ndarray:
    k_eff = min(k, len(pts))
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=k_eff)
    q = pts[idx]
    q = q - q.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", q, q)
    _, v = np.linalg.eigh(cov)
    return v[:, :, 0]


def icp_point_to_plane(
    src: np.ndarray,
    dst: np.ndarray,
    init_T: np.ndarray | None = None,
    dst_tree: cKDTree | None = None,
    dst_normals: np.ndarray | None = None,
    max_dist: float = 1.5,
    max_plane_res: float = 0.5,
    huber_delta: float = 0.08,
    max_iter: int = 35,
    max_step_rot: float = 0.12,
    max_step_trans: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Robust Huber-weighted point-to-plane ICP (transforms src into dst frame)."""
    T = np.eye(4, dtype=float) if init_T is None else np.asarray(init_T, float).copy()
    tree = cKDTree(dst) if dst_tree is None else dst_tree
    nb = estimate_normals(dst) if dst_normals is None else dst_normals

    inlier_count = 0
    final_med = np.nan
    for it in range(max_iter):
        q = apply_se3(src, T)
        dist, ids = tree.query(q)
        n = nb[ids]
        res = np.sum((q - dst[ids]) * n, axis=1)
        ok = (dist < max_dist) & (np.abs(res) < max_plane_res)
        if ok.sum() < 25:
            break
        trim = np.quantile(dist[ok], 0.85)
        ok &= dist <= max(trim, 0.25)
        inlier_count = int(ok.sum())
        if inlier_count < 20:
            break
        r_ok = res[ok]
        final_med = float(np.median(np.abs(r_ok)))
        w = np.sqrt(np.minimum(1.0, huber_delta / np.maximum(np.abs(r_ok), 1e-8)))
        A = np.c_[np.cross(q[ok], n[ok]), n[ok]]
        # Mild Tikhonov damping on Jacobian for ill-conditioned flat-road steps
        AtA = (A * w[:, None]).T @ (A * w[:, None]) + np.diag([1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4])
        Atb = -(A * w[:, None]).T @ (r_ok * w)
        step = np.linalg.solve(AtA, Atb)
        rn = float(np.linalg.norm(step[:3]))
        tn = float(np.linalg.norm(step[3:]))
        if rn > max_step_rot:
            step[:3] *= max_step_rot / rn
        if tn > max_step_trans:
            step[3:] *= max_step_trans / tn
        T = se3_exp(step) @ T
        if np.linalg.norm(step) < 1e-5:
            break
    return T, {"iterations": it + 1, "inliers": inlier_count, "median_plane_res_m": final_med}


def deskew_lidar_to_reference(
    xyz_lidar: np.ndarray,
    point_ns: np.ndarray,
    ref_pos: np.ndarray,
    ref_rot: Rotation,
    stamps_ns: np.ndarray,
    positions: np.ndarray,
    slerp: Slerp,
    ref_ns: int,
    T_rtk_lidar: np.ndarray,
    D_mount: np.ndarray | None = None,
) -> np.ndarray:
    """Motion-compensate raw LiDAR points into reference ego frame using corrected poses."""
    tt = (point_ns - ref_ns) / 1e9
    times = (stamps_ns - ref_ns) / 1e9
    p_interp = np.column_stack([np.interp(tt, times, positions[:, k]) for k in range(3)])
    r_interp = slerp(tt)
    T_eff = T_rtk_lidar if D_mount is None else (D_mount @ T_rtk_lidar)
    body = apply_se3(xyz_lidar, T_eff)
    world = r_interp.apply(body) + p_interp
    return (world - ref_pos) @ ref_rot.as_matrix()


def optimize_pose_graph_se3(
    init_poses: list[np.ndarray],
    relative_edges: list[dict],
    anchor_idx: int,
    odom_prior_sigma_xy: float = 0.35,
    odom_prior_sigma_z: float = 0.08,
    odom_prior_sigma_rot_deg: float = 1.2,
    smooth_sigma_trans: float = 0.08,
    smooth_sigma_rot_deg: float = 0.6,
) -> tuple[list[np.ndarray], dict]:
    """Joint SE(3) pose-graph optimization over keyframe poses T_ref_k.

    Each relative_edge has:
      {'i': int, 'j': int, 'T_ij': 4x4 (maps j into i, i.e., inv(T_i) @ T_j ≈ T_ij),
       'sigma_rot_deg': float, 'sigma_trans_m': float}

    Also includes:
      - Exact anchor lock at anchor_idx
      - Weak absolute RTK/odom priors (especially on Z to prevent pitch-induced vertical drift)
      - Consecutive relative-odom smoothness priors (so turning gaps stay smooth)
    """
    n = len(init_poses)
    free_indices = [k for k in range(n) if k != anchor_idx]
    idx_to_var = {k: v for v, k in enumerate(free_indices)}
    n_vars = 6 * len(free_indices)

    init_arr = [np.asarray(T, float).copy() for T in init_poses]
    # Precompute consecutive relative odom constraints
    odom_rels = [np.linalg.inv(init_arr[k]) @ init_arr[k + 1] for k in range(n - 1)]

    w_prior_rot = 1.0 / np.deg2rad(odom_prior_sigma_rot_deg)
    w_prior_trans = np.array([1.0 / odom_prior_sigma_xy, 1.0 / odom_prior_sigma_xy, 1.0 / odom_prior_sigma_z])
    w_smooth_rot = 1.0 / np.deg2rad(smooth_sigma_rot_deg)
    w_smooth_trans = 1.0 / smooth_sigma_trans

    # Count total residuals and build Jacobian sparsity pattern
    n_res = 6 * len(relative_edges) + 6 * len(free_indices) + 6 * (n - 1)
    sparsity = lil_matrix((n_res, n_vars), dtype=int)
    row = 0
    for e in relative_edges:
        for node in (e["i"], e["j"]):
            if node in idx_to_var:
                c = 6 * idx_to_var[node]
                sparsity[row : row + 6, c : c + 6] = 1
        row += 6
    for k in free_indices:
        c = 6 * idx_to_var[k]
        sparsity[row : row + 6, c : c + 6] = 1
        row += 6
    for k in range(n - 1):
        for node in (k, k + 1):
            if node in idx_to_var:
                c = 6 * idx_to_var[node]
                sparsity[row : row + 6, c : c + 6] = 1
        row += 6

    def unpack(x: np.ndarray) -> list[np.ndarray]:
        poses = [T.copy() for T in init_arr]
        for k, v in idx_to_var.items():
            xi = x[6 * v : 6 * (v + 1)]
            # Left perturbation in reference frame
            poses[k] = se3_exp(xi) @ init_arr[k]
        return poses

    def residuals(x: np.ndarray) -> np.ndarray:
        poses = unpack(x)
        out = np.empty(n_res, dtype=float)
        r = 0
        # 1. LiDAR registration relative edges: inv(T_ij) @ inv(T_i) @ T_j = I
        for e in relative_edges:
            Ti = poses[e["i"]]
            Tj = poses[e["j"]]
            err_T = np.linalg.inv(e["T_ij"]) @ np.linalg.inv(Ti) @ Tj
            log_e = se3_log(err_T)
            wr = 1.0 / np.deg2rad(e.get("sigma_rot_deg", 0.35))
            wt = 1.0 / e.get("sigma_trans_m", 0.05)
            out[r : r + 3] = log_e[:3] * wr
            out[r + 3 : r + 6] = log_e[3:] * wt
            r += 6
        # 2. Weak absolute RTK/odom priors: inv(T0_k) @ T_k = I
        for k in free_indices:
            # Position difference in reference frame + rotation difference
            Tk = poses[k]
            T0 = init_arr[k]
            d_rot = Rotation.from_matrix(T0[:3, :3].T @ Tk[:3, :3]).as_rotvec()
            d_pos = Tk[:3, 3] - T0[:3, 3]
            out[r : r + 3] = d_rot * w_prior_rot
            out[r + 3 : r + 6] = d_pos * w_prior_trans
            r += 6
        # 3. Consecutive odom relative smoothness
        for k in range(n - 1):
            err_T = np.linalg.inv(odom_rels[k]) @ np.linalg.inv(poses[k]) @ poses[k + 1]
            log_e = se3_log(err_T)
            out[r : r + 3] = log_e[:3] * w_smooth_rot
            out[r + 3 : r + 6] = log_e[3:] * w_smooth_trans
            r += 6
        return out

    x0 = np.zeros(n_vars, dtype=float)
    sol = least_squares(
        residuals,
        x0,
        jac_sparsity=sparsity,
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=250,
        ftol=1e-6,
        xtol=1e-6,
    )
    opt_poses = unpack(sol.x)

    # Diagnostics
    deltas_xy, deltas_z, deltas_rot = [], [], []
    for k in range(n):
        d = opt_poses[k][:3, 3] - init_arr[k][:3, 3]
        deltas_xy.append(float(np.linalg.norm(d[:2])))
        deltas_z.append(float(abs(d[2])))
        deltas_rot.append(float(np.rad2deg(Rotation.from_matrix(init_arr[k][:3, :3].T @ opt_poses[k][:3, :3]).magnitude())))

    info = {
        "success": bool(sol.success),
        "cost_init": float(0.5 * np.sum(residuals(x0) ** 2)),
        "cost_final": float(sol.cost),
        "nfev": int(sol.nfev),
        "n_nodes": n,
        "n_lidar_edges": len(relative_edges),
        "max_shift_xy_m": max(deltas_xy),
        "max_shift_z_m": max(deltas_z),
        "max_rot_deg": max(deltas_rot),
    }
    return opt_poses, info


def interpolate_pose_corrections(
    all_times: np.ndarray,
    key_times: np.ndarray,
    key_deltas: list[np.ndarray],
) -> list[np.ndarray]:
    """Smoothly interpolate SE(3) left-corrections D_k = T_opt_k @ inv(T_init_k) across all frames."""
    order = np.argsort(key_times)
    kt = np.asarray(key_times, float)[order]
    rots = Rotation.from_matrix([key_deltas[i][:3, :3] for i in order])
    trans = np.array([key_deltas[i][:3, 3] for i in order], float)
    slerp = Slerp(kt, rots)
    t_clamped = np.clip(all_times, kt[0], kt[-1])
    R_all = slerp(t_clamped).as_matrix()
    D_all = []
    for j, t in enumerate(t_clamped):
        D = np.eye(4, dtype=float)
        D[:3, :3] = R_all[j]
        D[:3, 3] = [np.interp(t, kt, trans[:, c]) for c in range(3)]
        D_all.append(D)
    return D_all
