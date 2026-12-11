<div align="center">

# GeoPhy-BEV

### *Reliability-Gated Multi-Sensor BEV Fusion and LiDAR-Gated Day-to-Night Distillation for Self-Supervised Off-Road Traversability*

[![Release](https://img.shields.io/badge/Release-v1.0.0-358296?style=flat-square)](https://github.com/kakushuu/GeoPhy-BEV/releases/tag/v1.0.0)
[![Journal](https://img.shields.io/badge/Target-Information%20Fusion-1D5563?style=flat-square)](#citation)
[![Supervision](https://img.shields.io/badge/Human%20Labels-0%20(Self--Supervised)-3E8A78?style=flat-square)](#overview)
[![Weights](https://img.shields.io/badge/Pretrained%20Weights-13%20SHA--256%20Verified-C08332?style=flat-square)](#pre-registered-pretrained-weights-v100)
[![Speed](https://img.shields.io/badge/Online%20Runtime-71.5%20Hz%20(RTX%204090)-CE644B?style=flat-square)](#benchmark-results)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-475569?style=flat-square)](LICENSE)

**English** | [简体中文](README_ZH.md) | [📦 Download v1.0.0 Release](https://github.com/kakushuu/GeoPhy-BEV/releases/tag/v1.0.0) | [⚡ 1-Command Repro Evaluator](scripts/eval_repro_subset.py) | [🚜 Quickstart Inference](examples/quickstart_inference.py)

<br>

<img src="assets/graphical_abstract.png" alt="GeoPhy-BEV Graphical Abstract: Multi-sensor inputs, fusion & day-to-night distillation core, and real predictions across blind-night agricultural fields, nuScenes wet-night, and GOOSE off-road" width="100%">

*End-to-end overview of **GeoPhy-BEV**: fusing front RGB, causal 3D LiDAR, 100 Hz speed-decoupled IMU physics, and driven footprints with **zero human annotations**, achieving calibrated blind-night agricultural traversability (**0.698 Best-IoU**, **54/54** paired AUROC wins) and zero-label transfer to **nuScenes** wet-night (**0.971 AUROC**) and **GOOSE** off-road scenes.*

</div>

---

## Overview

Unstructured off-road and agricultural navigation exposes asymmetric, multi-sensor degradation: camera semantics vanish beyond the 12–18 m headlight cone at night, raw onboard vertical IMU acceleration is confounded by vehicle speed and engine harmonics, sparse positive wheel footprints trigger negative-risk underflow under unbounded positive-unlabeled (PU) losses, and asynchronous daytime/nighttime corridor revisits contain transient dynamic obstacles.

**GeoPhy-BEV** resolves all four bottlenecks in a unified **6.92 M-parameter** self-supervised bird's-eye-view (BEV) fusion architecture executing online at **71.5 Hz** (`13.99 ms/frame` on RTX 4090) with **zero offline teacher or RTK overhead**:

1. **LiDAR-Anchored Dual-Elevation VFM Lifting & Per-Cell Reliability Gating**: Lifts frozen DINOv2 ViT-B/14 descriptors across causal LiDAR elevation bounds $(z_{\min}, z_{\max})$ without monocular depth estimation and fuses them with an 8-channel causal LiDAR BEV stream via learned spatial reliability gates $(g_v, g_l)$ conditioned on $(M_{\text{fov}}, M_{\text{hit}})$.
2. **Speed-Decoupled Proprioceptive Physics & Bounded-Sigmoid nnPU**: Normalizes 0.5–6 Hz suspension-band vertical vibration and roll/pitch rates by damped velocity $v + v_0$ under heteroscedastic Gaussian NLL uncertainty modeling, paired with a bounded-sigmoid non-negative PU (nnPU) risk and positive prototype margin for calibrated fixed-threshold road probabilities.
3. **Warm-Start LiDAR-Gated Day-to-Night Distillation**: Transfers daytime teacher knowledge into revisited nighttime corridors via $\mathrm{SE}(2)$ warping and a causal 3D static-consistency gate ($M_{\text{static}} = \Omega_{\text{ov}} \land \neg \mathcal{B}_{\text{dyn}}$), rejecting 5.2%–8.6% dynamically altered cells while preserving sparse trackside inertial physics.

<div align="center">
<img src="assets/fig1_architecture.png" alt="GeoPhy-BEV end-to-end architecture with trainable/frozen modules, dual-elevation lifting, and LiDAR M_static filter" width="96%">
</div>

<details>
<summary><b>Click to view detailed architecture diagrams (Fig. 2: Paradigm Comparison · Fig. 3: Dual-Elevation Fusion · Fig. 4: LiDAR-Gated D2N & Physics-nnPU)</b></summary>
<br>
<div align="center">
<img src="assets/fig2_paradigm_comparison.png" alt="Fig. 2: Comparative architectural analysis of self-supervised off-road BEV fusion and distillation paradigms (WVN, WayFAST/BEVFusion-SS, BEVDistill/UniDistill, and GeoPhy-BEV)" width="94%">
<br><br>
<img src="assets/fig3_module1_fusion.png" alt="Fig. 3: LiDAR-anchored dual-elevation VFM lifting and spatial reliability-gated BEV fusion" width="94%">
<br><br>
<img src="assets/fig4_module2_d2n_nnpu.png" alt="Fig. 4: LiDAR-gated day-to-night distillation and speed-decoupled IMU physics with bounded-sigmoid nnPU" width="94%">
</div>
</details>

---

## Release Scope & Open-Source Policy (`v1.0.0`)

To balance **full scientific reproducibility** with **operational farm privacy**, this repository and [**Release `v1.0.0`**](https://github.com/kakushuu/GeoPhy-BEV/releases/tag/v1.0.0) provide:

| Component | Availability | Contents & Notes |
| :--- | :---: | :--- |
| **Complete Training & Evaluation Code** | **Open-Source (MIT)** | Full PyTorch implementation of `GeoPhyBEVNet`, dual-elevation lifting, reliability gating, speed-decoupled IMU physics, bounded-sigmoid nnPU, LiDAR-gated D2N distillation, sealed-test audit, and public nuScenes/GOOSE evaluators (`src/`, `scripts/`, `examples/`). |
| **Pretrained Model Weights** | **Public (CC BY 4.0)** | All **13 pre-registered SHA-256 verified `.pt` checkpoints** (`geophy-bev-checkpoints-v1.0.0.tar.gz`, **313.46 MiB**): 3-seed GeoPhy-BEV (Stage-2 Full), 3-seed Stage-1 Undistilled Fusion, 3-seed RGB-Only WVN-Style BEV, LiDAR-Only PU, HDIF Raw Baseline, and both D2N ablations. |
| **Curated Reproducibility Dataset Subset** | **Public (CC BY 4.0)** | **Anonymized geographically blind evaluation subset** (`geophy-bev-repro-eval-v1.0.0.tar.gz`, **157.67 MiB**): all **81 geographically blind frames** (`27` Val-Day + `54` Val-Night under 60 m spatial buffer, 0.0% spatial leakage) with LiDAR BEV tensors, ground-plane calibration, evaluation masks, RGB images, and fp16 DINOv2 ViT-B/14 descriptors. **Sufficient to reproduce every reported blind-route metric, far-dark stratification, and 54/54 Wilcoxon test.** Absolute GPS/UTM coordinates, recording dates, and full raw private estate fleet recordings are omitted for operational privacy. |
| **Public Benchmarks (nuScenes & GOOSE)** | **External Public** | Evaluated directly on public [nuScenes v1.0-mini](https://www.nuscenes.org/) and [GOOSE](https://goose-dataset.de/) datasets via `scripts/run_public_nuscenes_optionA.py` and `scripts/run_public_goose_optionA.py`. |

---

## Benchmark Results

### Geographically Blind Agricultural Benchmark (60 m Buffer · 0.0% Spatial Leakage · 3-Seed Mean ± Std)

| Method | Modality | Blind Val-Day Best-IoU | Blind Val-Night Best-IoU | Blind Val-Night AUROC | Far-Dark (22–32 m) Best-IoU | Online Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B2: LiDAR-Only (Bounded nnPU) | LiDAR | 0.546 | 0.514 | 0.882 | 0.600 | 132.1 Hz |
| B3: Raw HDIF ($\mathrm{m/s^2}$, Fusion) | RGB + LiDAR | 0.510 | 0.562 | 0.868 | 0.609 | 71.5 Hz |
| B1: RGB-BEV (UNet+nnPU, 3-seed) | RGB | 0.670 ± 0.026 | 0.592 ± 0.028 | 0.856 ± 0.024 | 0.622 ± 0.034 | 97.4 Hz |
| B4: Stage-1 Fusion (w/o D2N, 3-seed) | RGB + LiDAR | 0.555 ± 0.056 | 0.634 ± 0.047 | 0.917 ± 0.017 | 0.657 ± 0.059 | 71.5 Hz |
| B5: Scratch D2N (Cold-Start ablation) | RGB + LiDAR | 0.632 | 0.699 | 0.942 | 0.681 | 71.5 Hz |
| B5: Stage-2 w/o $M_{\text{static}}$ (ablation) | RGB + LiDAR | 0.672 | 0.713 | 0.952 | 0.715 | 71.5 Hz |
| **B5: GeoPhy-BEV (Ours, Full, 3-seed)** | **RGB + LiDAR** | **0.698 ± 0.023** | **0.698 ± 0.015** | **0.950 ± 0.003** | **0.706 ± 0.005** | **71.5 Hz** |

- **Paired Blind-Night Gain (GeoPhy-BEV vs. Stage-1 B4)**: Wins on **54/54 (100%)** blind nighttime frames, mean $\Delta\text{AUROC} = +0.0531$, 95% bootstrap CI $[+0.040, +0.066]$, Wilcoxon signed-rank $p = 8.13 \times 10^{-11}$.
- **Far-Dark Stability (22–32 m)**: Reduces 3-seed Best-IoU standard deviation by **~11×** (`0.059 → 0.005`).
- **Pre-Registered SHA-256 Sealed 5-Bag Test**: **0.963** AUROC (`FTT` vs. `NH` terrain-cost separation).
- **Cross-Platform Zero-Label Generalization**: **0.971 AUROC** on **nuScenes** Singapore wet-night (with **>2×** the fixed-threshold road coverage of BCE baselines), and zero-shot roughness ranking transfer to **GOOSE** off-road scenes with zero target LiDAR.

---

## Pre-Registered Pretrained Weights (`v1.0.0`)

All 13 checkpoints are distributed byte-for-byte unmodified inside [`geophy-bev-checkpoints-v1.0.0.tar.gz`](https://github.com/kakushuu/GeoPhy-BEV/releases/download/v1.0.0/geophy-bev-checkpoints-v1.0.0.tar.gz) and match the pre-registered cryptographic digests locked prior to sealed-test evaluation:

| Checkpoint ID | Role / Variant | Size | Pre-Registered SHA-256 (prefix 16) |
| :--- | :--- | ---: | :--- |
| `b5_stage2_full_s2026.pt` | **GeoPhy-BEV Full (Stage-2, seed 2026)** | 26.4 MiB | `2769c4e4dcfaa0fd` |
| `b5_stage2_full_s2027.pt` | **GeoPhy-BEV Full (Stage-2, seed 2027)** | 26.4 MiB | `befcb0db23e01ee1` |
| `b5_stage2_full_s2028.pt` | **GeoPhy-BEV Full (Stage-2, seed 2028)** | 26.4 MiB | `522b0cc485dfe7cb` |
| `b4_nodistill_s2026.pt` | Stage-1 Undistilled Fusion (seed 2026) | 26.4 MiB | `ab68fcae9aee4af2` |
| `b4_nodistill_s2027.pt` | Stage-1 Undistilled Fusion (seed 2027) | 26.4 MiB | `7c8064f702aaddf4` |
| `b4_nodistill_s2028.pt` | Stage-1 Undistilled Fusion (seed 2028) | 26.4 MiB | `66095af6199ba5cd` |
| `b1_rgb_wvn_s2026.pt` | RGB-Only WVN-Style BEV (seed 2026) | 25.6 MiB | `f58db6ea49e8cc79` |
| `b1_rgb_wvn_s2027.pt` | RGB-Only WVN-Style BEV (seed 2027) | 25.6 MiB | `ea3ae0245b296fa2` |
| `b1_rgb_wvn_s2028.pt` | RGB-Only WVN-Style BEV (seed 2028) | 25.6 MiB | `8d8dc0d9dbec96d3` |
| `b2_lidar_pu_s2026.pt` | LiDAR-Only PU Baseline (seed 2026) | 25.5 MiB | `f74bd227a6fc38a5` |
| `b3_hdif_raw_s2026.pt` | HDIF Raw Full-Band Baseline (seed 2026) | 26.4 MiB | `46545fab9ec7889f` |
| `b5_stage2_no_mstatic_s2026.pt` | Ablation: Stage-2 w/o $M_{\text{static}}$ (seed 2026) | 26.4 MiB | `03ac7d361da4ba8b` |
| `b5_scratch_full_s2026.pt` | Ablation: Cold-Start Distillation (seed 2026) | 26.4 MiB | `8caea5890c15b705` |

Full 64-character SHA-256 digests are tracked in [`release-index.json`](release-index.json).

---

## Quickstart: Download, Verify & Reproduce (`< 15 s`)

### 1. Clone & Install

```bash
git clone https://github.com/kakushuu/GeoPhy-BEV.git
cd GeoPhy-BEV
pip install -r requirements.txt
```

### 2. Download & Verify Release `v1.0.0` Archives

| Archive | Contents | Size | SHA-256 (prefix) |
| :--- | :--- | ---: | :--- |
| [`geophy-bev-checkpoints-v1.0.0.tar.gz`](https://github.com/kakushuu/GeoPhy-BEV/releases/download/v1.0.0/geophy-bev-checkpoints-v1.0.0.tar.gz) | 13 pre-registered `.pt` checkpoints + SHA-256 registry | 313.46 MiB | `0f23525b3a858d4c...` |
| [`geophy-bev-repro-eval-v1.0.0.tar.gz`](https://github.com/kakushuu/GeoPhy-BEV/releases/download/v1.0.0/geophy-bev-repro-eval-v1.0.0.tar.gz) | 81 anonymized geographically blind eval frames (RGB + LiDAR BEV + GT + fp16 DINOv2) | 157.67 MiB | `a71556f7f150cf1c...` |

```bash
# Download both Release v1.0.0 archives
mkdir -p shards
gh release download v1.0.0 -R kakushuu/GeoPhy-BEV -D shards

# Extract into ./checkpoints and ./repro_eval
tar -xzf shards/geophy-bev-checkpoints-v1.0.0.tar.gz
tar -xzf shards/geophy-bev-repro-eval-v1.0.0.tar.gz

# Run zero-dependency SHA-256 & manifest verifier (checks all 13 checkpoints + 81 eval frames)
python3 verify_release.py
```

### 3. One-Command Reproduction of Paper Metrics (CPU or GPU)

```bash
# Reproduces Blind Val-Day, Blind Val-Night (0.698 Best-IoU), Far-Dark (0.706 ± 0.005),
# 3-seed mean ± std, and 54/54 paired Wilcoxon significance test!
python3 scripts/eval_repro_subset.py \
    --repro-dir ./repro_eval \
    --checkpoints-dir ./checkpoints \
    --out-json outputs/repro_metrics.json
```

### 4. Minimal Visual Inference Example

```bash
python3 examples/quickstart_inference.py \
    --sample-idx 35 \
    --ckpt ./checkpoints/b5_stage2_full_s2026.pt \
    --out outputs/demo_blind_night.png
```

---

## Repository Layout

```text
GeoPhy-BEV/
├── assets/                          # Graphical Abstract & Figs. 1–4 architecture visuals
├── src/
│   ├── geometry/pose_graph.py       # Rigid mounting transforms & quaternion utilities
│   └── traversability/
│       ├── geophy_bev.py            # GeoPhyBEVNet, dual-elevation lifting, reliability gating, nnPU/NLL/D2N losses
│       ├── physics_supervision.py   # 0.5–6 Hz speed-decoupled IMU physics & 8-ch causal LiDAR rasterizer
│       └── vfm_bev_utils.py         # SE(2) RTK warping, LiDAR static gate M_static, evaluation metrics
├── scripts/
│   ├── eval_repro_subset.py         # Standalone 1-command reproducibility evaluator for Release v1.0.0
│   ├── train_phase3_traversability.py  # Full Stage-1 & Stage-2 training pipeline
│   ├── run_phase4_sealed_test_eval.py  # Cryptographic SHA-256 locked sealed-test evaluator
│   ├── run_public_nuscenes_optionA.py  # Zero-label nuScenes Singapore wet-night benchmark
│   ├── run_public_goose_optionA.py     # Zero-label GOOSE off-road transfer benchmark
│   └── extract_phase1_traversability.py # Multimodal keyframe extraction & footprint densification
├── examples/quickstart_inference.py # Minimal single-frame inference & BEV visualization demo
├── manifest.csv                     # Anonymized index of the 81 geographically blind eval frames
├── release-index.json               # Full SHA-256 registry for Release v1.0.0 archives & 13 checkpoints
├── verify_release.py                # Zero-dependency SHA-256 & integrity checker
├── CITATION.cff                     # Machine-readable citation metadata
└── LICENSE                          # Dual license (MIT for code, CC BY 4.0 for eval subset & weights)
```

---

## Citation

If you find **GeoPhy-BEV** useful in your research, please cite:

```bibtex
@article{Guo_GeoPhyBEV_InfFus2026,
  title   = {GeoPhy-BEV: Reliability-Gated Multi-Sensor BEV Fusion and LiDAR-Gated Day-to-Night Distillation for Self-Supervised Off-Road Traversability},
  author  = {Guo, Zhou and Zhai, Weixin},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Under review; code, pretrained weights, and curated reproducibility subset: https://github.com/kakushuu/GeoPhy-BEV}
}
```

## Acknowledgments

This work was supported by the National Natural Science Foundation of China (Grant No. 32301691) and the National Key Research and Development Program of China (Grant No. 2025YFE0103600).
