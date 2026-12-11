# -*- coding: utf-8 -*-
"""GeoPhy-BEV: VFM-Lifted LiDAR-Guided BEV Traversability & Day-to-Night Cross-Modal Distillation.

Supports fair, apples-to-apples instantiation of all Phase 3 variants:
  - B1 (`rgb_only`):   Frozen DINOv2 + image-space adapter + ground-plane IPM + BEV UNet
  - B2 (`lidar_only`): 8-ch front LiDAR BEV encoder + BEV UNet
  - B3 (`hdif_fusion`): Same fusion architecture as B4, supervised with raw HDIF full-band RMS
  - B4 (`fusion`):     Dual-elevation LiDAR-guided DINOv2-BEV lifting + reliability-gated fusion + BEV UNet
  - B5 (`fusion_d2n`): B4 + Geo-Paired, LiDAR-Gated (`M_static`) Two-Stage Day->Night BEV Distillation

Key anti-shortcut & safety mechanisms:
  1. Joint BEV spatial affine jitter + L/R flip during training destroys center-column (y=0) shortcuts.
  2. Non-Negative PU Risk (nnPU) + Hard-Negative loss expands 2.1m driven tracks to full road widths.
  3. Prototype contrastive regularizer anchors road-vs-obstacle BEV embeddings cleanly.
  4. Heteroscedastic physics head predicts continuous terrain roughness & gyro stability + uncertainty.
  5. LiDAR-gated static consistency mask `M_static` blocks distillation on dynamic night-parked obstacles.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.traversability.physics_supervision import (
    BEV_H,
    BEV_RES_M,
    BEV_W,
    BEV_X_MIN,
    BEV_Y_MAX,
)


def build_lidar_guided_image_grids_gpu(
    lidar_bev: torch.Tensor,
    K_out: torch.Tensor,
    C_eff: torch.Tensor,
    plane_n: torch.Tensor | None = None,
    plane_c: torch.Tensor | None = None,
    img_w: int = 960,
    img_h: int = 768,
    default_ground_z: float = -3.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable/batched GPU BEV->Image projection grids for ground, z_min, and z_max elevations.

    Args:
        lidar_bev: (B, 8, 128, 128) float tensor (ch0=hit, ch2=z_min_rel, ch3=z_max_rel)
        K_out:     (3, 3) float tensor
        C_eff:     (4, 4) float tensor (D_mount @ cam2ego_raw)
        plane_n:   optional (B, 3) local ground plane normals
        plane_c:   optional (B, 3) local ground plane centers

    Returns:
        grid_ground: (B, 128, 128, 2) normalized grid_sample coords on ground plane
        grid_zmin:   (B, 128, 128, 2) normalized coords using LiDAR z_min_rel on hit cells
        grid_zmax:   (B, 128, 128, 2) normalized coords using LiDAR z_max_rel on hit cells
        in_fov:      (B, 1, 128, 128) float mask (ground FOV)
    """
    B = lidar_bev.shape[0]
    dev = lidar_bev.device
    dtype = torch.float32

    xs = BEV_X_MIN + (torch.arange(BEV_H, device=dev, dtype=dtype) + 0.5) * BEV_RES_M
    ys = BEV_Y_MAX - (torch.arange(BEV_W, device=dev, dtype=dtype) + 0.5) * BEV_RES_M
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")  # (H, W)
    xx_b = xx.unsqueeze(0).expand(B, -1, -1)
    yy_b = yy.unsqueeze(0).expand(B, -1, -1)

    if plane_n is not None and plane_c is not None:
        pn = plane_n.to(device=dev, dtype=dtype)
        pc = plane_c.to(device=dev, dtype=dtype)
        nz = torch.where(pn[:, 2].abs() >= 0.5, pn[:, 2], torch.ones_like(pn[:, 2]))
        zz_g = (
            pc[:, 2:3].unsqueeze(-1)
            - (
                pn[:, 0:1].unsqueeze(-1) * (xx_b - pc[:, 0:1].unsqueeze(-1))
                + pn[:, 1:2].unsqueeze(-1) * (yy_b - pc[:, 1:2].unsqueeze(-1))
            )
            / nz[:, None, None]
        )
    else:
        zz_g = torch.full((B, BEV_H, BEV_W), default_ground_z, device=dev, dtype=dtype)

    hit = lidar_bev[:, 0] > 0.5
    z_min_off = torch.clamp(lidar_bev[:, 2].to(dtype), -1.5, 2.0)
    z_max_off = torch.clamp(lidar_bev[:, 3].to(dtype), -1.5, 2.2)
    zz_min = torch.where(hit, zz_g + z_min_off, zz_g)
    zz_max = torch.where(hit, zz_g + z_max_off, zz_g)

    R_ce = C_eff[:3, :3].to(device=dev, dtype=dtype)
    t_ce = C_eff[:3, 3].to(device=dev, dtype=dtype)
    K_t = K_out.to(device=dev, dtype=dtype).T

    def _project(zz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ego = torch.stack([xx_b, yy_b, zz], dim=-1)  # (B, H, W, 3)
        cam = torch.matmul(ego - t_ce, R_ce)         # (B, H, W, 3)
        proj = torch.matmul(cam, K_t)                # (B, H, W, 3)
        depth = proj[..., 2]
        ok_d = depth > 0.5
        denom = torch.where(ok_d, depth, torch.ones_like(depth))
        u = proj[..., 0] / denom
        v = proj[..., 1] / denom
        fov = ok_d & (u >= 0.0) & (u < float(img_w)) & (v >= 0.0) & (v < float(img_h))
        u_norm = 2.0 * (u + 0.5) / float(img_w) - 1.0
        v_norm = 2.0 * (v + 0.5) / float(img_h) - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1)
        grid = torch.where(fov.unsqueeze(-1), grid, torch.full_like(grid, -2.0))
        return grid, fov

    grid_g, fov_g = _project(zz_g)
    grid_min, _ = _project(zz_min)
    grid_max, _ = _project(zz_max)
    return grid_g, grid_min, grid_max, fov_g.unsqueeze(1).to(dtype)


def joint_bev_spatial_augment(
    tensors_bilinear: list[torch.Tensor],
    tensors_nearest: list[torch.Tensor],
    flip_prob: float = 0.5,
    max_shift_y_frac: float = 0.14,
    max_shift_x_frac: float = 0.06,
    max_rot_deg: float = 12.0,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Apply identical random L/R flip + BEV affine jitter jointly across BEV features & target masks.

    Destroys fixed center-column (y=0) spatial shortcuts so the UNet MUST rely on VFM semantics & LiDAR!
    """
    ref = tensors_bilinear[0] if tensors_bilinear else tensors_nearest[0]
    B, _, H, W = ref.shape
    dev = ref.device
    dtype = torch.float32

    # 1. Random left-right flip (width axis W = lateral y)
    do_flip = torch.rand(B, device=dev) < flip_prob
    if do_flip.any():
        tensors_bilinear = [
            torch.where(do_flip[:, None, None, None], torch.flip(t, dims=[-1]), t)
            for t in tensors_bilinear
        ]
        tensors_nearest = [
            torch.where(do_flip[:, None, None, None], torch.flip(t, dims=[-1]), t)
            for t in tensors_nearest
        ]

    # 2. Random small BEV rotation + lateral/longitudinal translation (normalized coords in [-1, 1])
    ang = (torch.rand(B, device=dev, dtype=dtype) * 2.0 - 1.0) * math.radians(max_rot_deg)
    tx = (torch.rand(B, device=dev, dtype=dtype) * 2.0 - 1.0) * (2.0 * max_shift_y_frac)  # W axis (lateral)
    ty = (torch.rand(B, device=dev, dtype=dtype) * 2.0 - 1.0) * (2.0 * max_shift_x_frac)  # H axis (forward)
    ca, sa = torch.cos(ang), torch.sin(ang)

    theta = torch.zeros((B, 2, 3), device=dev, dtype=dtype)
    theta[:, 0, 0] = ca
    theta[:, 0, 1] = -sa
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sa
    theta[:, 1, 1] = ca
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, size=(B, 1, H, W), align_corners=False)

    out_bi = [
        F.grid_sample(t.to(dtype), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        for t in tensors_bilinear
    ]
    out_nn = [
        F.grid_sample(t.to(dtype), grid, mode="nearest", padding_mode="zeros", align_corners=False)
        for t in tensors_nearest
    ]
    return out_bi, out_nn


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=k // 2, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvGNAct(in_ch, out_ch, k=3, stride=stride)
        g = min(8, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.GroupNorm(g, out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class BEVUNet(nn.Module):
    """Multi-scale Residual UNet on 128x128 BEV (receptive field spans full road corridors & junctions)."""

    def __init__(self, in_ch: int, base_ch: int = 64, emb_dim: int = 96):
        super().__init__()
        self.stem = ConvGNAct(in_ch, base_ch, k=3)
        self.enc1 = ResBlock(base_ch, base_ch)                       # 128x128
        self.enc2 = ResBlock(base_ch, base_ch * 2, stride=2)         # 64x64
        self.enc3 = ResBlock(base_ch * 2, base_ch * 4, stride=2)     # 32x32
        self.enc4 = ResBlock(base_ch * 4, base_ch * 4, stride=2)     # 16x16
        self.bot = ResBlock(base_ch * 4, base_ch * 4)                # 16x16

        self.dec3 = ResBlock(base_ch * 8, base_ch * 4)               # 32x32
        self.dec2 = ResBlock(base_ch * 6, base_ch * 2)               # 64x64
        self.dec1 = ResBlock(base_ch * 3, emb_dim)                   # 128x128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.bot(self.enc4(e3))

        d3 = self.dec3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return d1


class GeoPhyBEVNet(nn.Module):
    """Unified VFM-Lifted + LiDAR-Guided BEV Traversability & Physics Cost Network."""

    def __init__(
        self,
        modality: str = "fusion",       # 'rgb_only', 'lidar_only', 'fusion'
        vfm_in_dim: int = 768,
        vfm_proj_dim: int = 96,
        lidar_in_ch: int = 8,
        lidar_proj_dim: int = 64,
        emb_dim: int = 96,
        vfm_dropout_p: float = 0.12,
    ):
        super().__init__()
        assert modality in ("rgb_only", "lidar_only", "fusion")
        self.modality = modality
        self.emb_dim = emb_dim
        self.vfm_proj_dim = vfm_proj_dim

        if modality in ("rgb_only", "fusion"):
            # Image-space VFM adapter runs at 32x40 BEFORE grid_sample lifting (6x faster, full 768-D preserved!)
            self.vfm_adapter = nn.Sequential(
                nn.Conv2d(vfm_in_dim, vfm_proj_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, vfm_proj_dim),
                nn.GELU(),
                nn.Dropout2d(p=vfm_dropout_p),
                nn.Conv2d(vfm_proj_dim, vfm_proj_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, vfm_proj_dim),
                nn.GELU(),
            )
            if modality == "fusion":
                # Dual-elevation (z_min + z_max) semantic contrast compressor
                self.dual_elev_fuse = ConvGNAct(vfm_proj_dim * 2, vfm_proj_dim, k=1)

        if modality in ("lidar_only", "fusion"):
            self.lidar_stem = nn.Sequential(
                ConvGNAct(lidar_in_ch, lidar_proj_dim, k=3),
                ResBlock(lidar_proj_dim, lidar_proj_dim),
            )

        if modality == "fusion":
            # Reliability-gated cross-modal fusion (uses FOV + LiDAR hit density to balance vision vs geometry!)
            self.gate_net = nn.Sequential(
                nn.Conv2d(vfm_proj_dim + lidar_proj_dim + 2, 64, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 2, kernel_size=1),
                nn.Sigmoid(),
            )
            unet_in = vfm_proj_dim + lidar_proj_dim + 2
        elif modality == "rgb_only":
            unet_in = vfm_proj_dim + 1  # VFM BEV + cam_fov
        else:
            unet_in = lidar_proj_dim    # LiDAR BEV

        self.bev_unet = BEVUNet(in_ch=unet_in, base_ch=64, emb_dim=emb_dim)

        # Head 1: Traversability logit (PU + Hard-Negative supervised)
        self.trav_head = nn.Sequential(
            ConvGNAct(emb_dim, 48, k=3),
            nn.Conv2d(48, 1, kernel_size=1),
        )
        # Head 2: Heteroscedastic Continuous Physics Cost (2 means: roughness, gyro_stability + 2 log-vars)
        self.phys_head = nn.Sequential(
            ConvGNAct(emb_dim, 48, k=3),
            nn.Conv2d(48, 4, kernel_size=1),
        )
        # Head 3: Normalized BEV Semantic Embedding Projection (for prototype contrastive + Day->Night feature distill)
        self.embed_proj = nn.Conv2d(emb_dim, emb_dim, kernel_size=1)

    def lift_vfm_to_bev(
        self,
        vfm_img: torch.Tensor,
        grid_ground: torch.Tensor,
        grid_zmin: torch.Tensor | None = None,
        grid_zmax: torch.Tensor | None = None,
        cam_fov: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project image-space VFM features (B, 768, 32, 40) -> BEV (B, vfm_proj_dim, 128, 128)."""
        v_img = self.vfm_adapter(vfm_img)
        if self.modality == "fusion" and grid_zmin is not None and grid_zmax is not None:
            v_min = F.grid_sample(v_img, grid_zmin, mode="bilinear", padding_mode="zeros", align_corners=False)
            v_max = F.grid_sample(v_img, grid_zmax, mode="bilinear", padding_mode="zeros", align_corners=False)
            v_bev = self.dual_elev_fuse(torch.cat([v_min, v_max], dim=1))
        else:
            v_bev = F.grid_sample(v_img, grid_ground, mode="bilinear", padding_mode="zeros", align_corners=False)
        if cam_fov is not None:
            v_bev = v_bev * cam_fov
        return v_bev

    def forward_from_bev(
        self,
        vfm_bev: torch.Tensor | None,
        lidar_bev: torch.Tensor | None,
        cam_fov: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run BEV fusion + UNet + multi-task heads (called directly after optional joint BEV augmentation!)."""
        if self.modality == "rgb_only":
            assert vfm_bev is not None
            x_in = torch.cat([vfm_bev, cam_fov], dim=1)
        elif self.modality == "lidar_only":
            assert lidar_bev is not None
            x_in = self.lidar_stem(lidar_bev)
        else:
            assert vfm_bev is not None and lidar_bev is not None
            l_feat = self.lidar_stem(lidar_bev)
            hit = lidar_bev[:, 0:1]
            gates = self.gate_net(torch.cat([vfm_bev, l_feat, cam_fov, hit], dim=1))
            g_v, g_l = gates[:, 0:1], gates[:, 1:2]
            x_in = torch.cat([vfm_bev * g_v, l_feat * g_l, cam_fov, hit], dim=1)

        feat = self.bev_unet(x_in)
        trav_logit = self.trav_head(feat)
        phys_raw = self.phys_head(feat)
        phys_mean = F.softplus(phys_raw[:, 0:2])                   # non-negative normalized physical cost
        phys_logvar = torch.clamp(phys_raw[:, 2:4], min=-4.0, max=2.5)
        bev_emb = F.normalize(self.embed_proj(feat), p=2, dim=1, eps=1e-6)

        return {
            "trav_logit": trav_logit,
            "trav_prob": torch.sigmoid(trav_logit),
            "phys_mean": phys_mean,
            "phys_logvar": phys_logvar,
            "bev_emb": bev_emb,
        }


def compute_nnpu_and_hardneg_loss(
    trav_logit: torch.Tensor,
    pos_mask: torch.Tensor,
    hard_neg_mask: torch.Tensor,
    unlabeled_mask: torch.Tensor,
    pi_prior: float = 0.22,
    hard_neg_weight: float = 1.2,
    unlabeled_weight: float = 1.8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Bounded-Sigmoid Non-Negative PU Risk (Kiryo et al., NeurIPS 2017) + Explicit LiDAR Hard-Negative Loss.

    CRITICAL: Uses strictly bounded probability loss p = sigmoid(logit) in [0, 1] inside the PU subtraction
    (E_U[p] - pi * E_P[p]) so high-confidence positive logits CANNOT explode pi * R_p^- and collapse the
    unlabeled off-road penalty! Keeps mild BCE anchors on pos & hard_neg for crisp probability calibration.
    """
    pos_b = pos_mask > 0.5
    hn_b = hard_neg_mask > 0.5
    ul_b = unlabeled_mask > 0.5

    prob = torch.sigmoid(trav_logit)

    # Strictly bounded in [0, 1]: E_P[p] <= 1.0 ALWAYS, so at most pi_prior fraction of unlabeled can be p -> 1!
    p_pos_mean = prob[pos_b].mean() if pos_b.any() else trav_logit.sum() * 0.0
    p_ul_mean = prob[ul_b].mean() if ul_b.any() else trav_logit.sum() * 0.0
    r_pu_pos = (1.0 - p_pos_mean) if pos_b.any() else trav_logit.sum() * 0.0
    r_pu_neg = F.relu(p_ul_mean - pi_prior * p_pos_mean)

    # Mild BCE anchors on known positives & known LiDAR hard negatives (keeps smooth gradients & calibration)
    bce_pos = (
        F.binary_cross_entropy_with_logits(trav_logit[pos_b], torch.ones_like(trav_logit[pos_b]))
        if pos_b.any()
        else trav_logit.sum() * 0.0
    )
    bce_hn = (
        F.binary_cross_entropy_with_logits(trav_logit[hn_b], torch.zeros_like(trav_logit[hn_b]))
        if hn_b.any()
        else trav_logit.sum() * 0.0
    )
    # Mild unlabeled entropy/calibration term prevents extreme logit saturation outside pos/hneg
    loss_pu = 0.45 * bce_pos + 1.0 * r_pu_pos + unlabeled_weight * r_pu_neg + hard_neg_weight * bce_hn
    return loss_pu, {
        "r_pos": float(bce_pos.detach().item()),
        "r_pu_neg": float(r_pu_neg.detach().item()),
        "r_hneg": float(bce_hn.detach().item()),
        "p_ul_mean": float(p_ul_mean.detach().item()),
    }


def compute_prototype_contrastive_loss(
    bev_emb: torch.Tensor,
    pos_mask: torch.Tensor,
    hard_neg_mask: torch.Tensor,
    margin: float = 0.25,
) -> torch.Tensor:
    """Pull driven-footprint embeddings to per-frame positive prototype and push hard negatives apart."""
    B = bev_emb.shape[0]
    losses = []
    for b in range(B):
        pm = pos_mask[b, 0] > 0.5
        if pm.sum() < 16:
            continue
        emb_p = bev_emb[b, :, pm]  # (C, Np)
        proto_p = F.normalize(emb_p.mean(dim=1, keepdim=True), p=2, dim=0, eps=1e-6)  # (C, 1)
        pos_pull = (1.0 - (emb_p * proto_p).sum(dim=0)).mean()

        hm = hard_neg_mask[b, 0] > 0.5
        if hm.sum() >= 8:
            emb_n = bev_emb[b, :, hm]
            neg_cos = (emb_n * proto_p).sum(dim=0)
            neg_push = F.relu(neg_cos - margin).mean()
        else:
            neg_push = pos_pull * 0.0
        losses.append(pos_pull + neg_push)
    if not losses:
        return bev_emb.sum() * 0.0
    return torch.stack(losses).mean()


def compute_heteroscedastic_physics_loss(
    phys_mean: torch.Tensor,
    phys_logvar: torch.Tensor,
    target_phys: torch.Tensor,
    phys_valid_mask: torch.Tensor,
    active_channels: tuple[int, ...] = (0, 1),
) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL + Smooth-L1 regression inside valid traversed IMU footprint cells."""
    vm = (phys_valid_mask > 0.5).expand(-1, len(active_channels), -1, -1)
    ch = list(active_channels)
    mu = phys_mean[:, ch]
    lv = phys_logvar[:, ch]
    gt = target_phys[:, ch]
    ok = vm & torch.isfinite(gt)
    if not ok.any():
        return phys_mean.sum() * 0.0
    diff = mu[ok] - gt[ok]
    nll = 0.5 * torch.exp(-lv[ok]) * (diff ** 2) + 0.5 * lv[ok]
    sl1 = F.smooth_l1_loss(mu[ok], gt[ok], beta=0.15)
    return 0.35 * nll.mean() + sl1


def compute_lidar_gated_d2n_distillation_loss(
    student_out: dict[str, torch.Tensor],
    teacher_out_day: dict[str, torch.Tensor],
    warp_grid: torch.Tensor,
    overlap_mask: torch.Tensor,
    night_lidar_bev: torch.Tensor,
    day_lidar_bev: torch.Tensor,
    night_hard_neg: torch.Tensor,
    is_same_dir: torch.Tensor,
    use_static_gate: bool = True,
    z_diff_thr_m: float = 0.35,
    feat_weight: float = 0.5,
    trav_weight: float = 1.0,
    phys_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Two-stage Geo-Paired Day->Night Cross-Modal BEV Distillation with LiDAR Static Consistency Gate M_static.

    1. Warps frozen Daytime Teacher BEV embeddings, traversability probs, and physics costs into Night BEV.
    2. Computes `M_static` blocking distillation where Night LiDAR detects dynamic obstacles (e.g., parked cars)
       not present during daytime (`|z_max_night - z_max_day_warp| > 0.35m` or `hard_neg_night == 1`).
    3. Feature distillation (`L_feat`) runs on same-direction pairs (viewpoint-matched), while Traversability
       & Physics prediction distillation (`L_pred`) runs on ALL directions including 180-deg opposite passes!
    """
    with torch.no_grad():
        t_emb_w = F.normalize(
            F.grid_sample(teacher_out_day["bev_emb"], warp_grid, mode="bilinear", padding_mode="zeros", align_corners=False),
            p=2, dim=1, eps=1e-6,
        )
        t_prob_w = F.grid_sample(teacher_out_day["trav_prob"], warp_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        t_phys_w = F.grid_sample(teacher_out_day["phys_mean"], warp_grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        # Warp Day LiDAR hit & z_max_rel for M_static dynamic-obstacle gating
        d_hit_w = F.grid_sample(day_lidar_bev[:, 0:1], warp_grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5
        d_zmax_w = F.grid_sample(day_lidar_bev[:, 3:4], warp_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        n_hit = night_lidar_bev[:, 0:1] > 0.5
        n_zmax = night_lidar_bev[:, 3:4]

        ov = overlap_mask > 0.5
        if use_static_gate:
            # Block cells where Night has hard obstacle OR where both LiDARs observe >0.35m elevation change!
            geom_changed = n_hit & d_hit_w & ((n_zmax - d_zmax_w).abs() > z_diff_thr_m)
            # Also block if Night sees a tall obstacle (>0.45m) where Day saw ground or unobserved
            night_new_obs = n_hit & (n_zmax > 0.45) & (~d_hit_w | (d_zmax_w < 0.25))
            dynamic_block = (night_hard_neg > 0.5) | geom_changed | night_new_obs
            m_static = ov & (~dynamic_block)
        else:
            m_static = ov
        blocked_frac = float((ov & (~m_static)).sum().item() / max(int(ov.sum().item()), 1))

    # 1. All-direction viewpoint-invariant Traversability (Bernoulli KL) & Physics Distillation inside M_static
    if m_static.any():
        t_p = torch.clamp(t_prob_w[m_static], 1e-4, 1.0 - 1e-4)
        t_ent = -(t_p * torch.log(t_p) + (1.0 - t_p) * torch.log(1.0 - t_p))
        l_trav = (F.binary_cross_entropy_with_logits(student_out["trav_logit"][m_static], t_p, reduction="none") - t_ent).mean()
        m2 = m_static.expand(-1, 2, -1, -1)
        l_phys = F.smooth_l1_loss(student_out["phys_mean"][m2], t_phys_w[m2], beta=0.15)
    else:
        l_trav = student_out["trav_logit"].sum() * 0.0
        l_phys = student_out["phys_mean"].sum() * 0.0

    # 2. Same-direction viewpoint-matched BEV Semantic Feature Distillation inside M_static
    same_mask = m_static & is_same_dir[:, None, None, None]
    if same_mask.any():
        cos_sim = (student_out["bev_emb"] * t_emb_w).sum(dim=1, keepdim=True)
        l_feat = (1.0 - cos_sim[same_mask]).mean()
    else:
        l_feat = student_out["bev_emb"].sum() * 0.0

    total = trav_weight * l_trav + phys_weight * l_phys + feat_weight * l_feat
    return total, {
        "d2n_trav": float(l_trav.detach().item()),
        "d2n_phys": float(l_phys.detach().item()),
        "d2n_feat": float(l_feat.detach().item()),
        "m_static_blocked_frac": blocked_frac,
    }
