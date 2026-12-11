<div align="center">

# GeoPhy-BEV

### *面向自监督越野可通行性感知的可靠性门控多传感器 BEV 融合与激光雷达门控昼夜蒸馏框架*

[![Release](https://img.shields.io/badge/Release-v1.0.0-358296?style=flat-square)](https://github.com/kakushuu/GeoPhy-BEV/releases/tag/v1.0.0)
[![Journal](https://img.shields.io/badge/Target-Information%20Fusion-1D5563?style=flat-square)](#引用)
[![Supervision](https://img.shields.io/badge/人工标注-0%20(全自监督)-3E8A78?style=flat-square)](#项目简介)
[![Weights](https://img.shields.io/badge/公开权重-13%20份%20SHA--256%20锁定权重-C08332?style=flat-square)](#开源范围与隐私说明)
[![Speed](https://img.shields.io/badge/在线速度-71.5%20Hz%20(RTX%204090)-CE644B?style=flat-square)](#快速复现)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-475569?style=flat-square)](LICENSE)

[English](README.md) | **简体中文** | [📦 下载 v1.0.0 资源包](https://github.com/kakushuu/GeoPhy-BEV/releases/tag/v1.0.0) | [⚡ 一键复现评估](scripts/eval_repro_subset.py) | [🚜 快速推理示例](examples/quickstart_inference.py)

<br>

<img src="assets/graphical_abstract.png" alt="GeoPhy-BEV Graphical Abstract" width="100%">

</div>

---

## 项目简介

非结构化农田与越野导航面临四类耦合的多传感器信息融合瓶颈：夜间车灯范围（12–18 m）之外视觉语义急剧衰减、原始车载垂直加速度与车速和发动机谐波严重混杂、稀疏车轮足迹在无界正-未标注（PU）损失下引发负风险坍塌，以及跨时段日/夜重访中存在临时静态或动态障碍物冲突。

**GeoPhy-BEV** 仅依赖**车轮行驶足迹、100 Hz 惯性测量（IMU）与因果前向 3D LiDAR**，在**全程零人工标注**（包括训练与模型选择）条件下联合预测 BEV 几何可通行性、速度解耦物理粗糙度与异方差不确定性（6.92 M 可训练参数，RTX 4090 在线推理 **71.5 Hz**，部署阶段零教师/零 RTK 开销）：

1. **激光雷达锚定双高程 VFM 提升与细胞级可靠性门控**：利用因果 LiDAR 双高程边界 $(z_{\min}, z_{\max})$ 将冻结 DINOv2 ViT-B/14 语义直接提升至 BEV，并与 8 通道 LiDAR 几何流通过 $(M_{\text{fov}}, M_{\text{hit}})$ 条件化的空间可靠性门控 $(g_v, g_l)$ 自适应融合。
2. **速度解耦本体物理目标与有界 Sigmoid nnPU 风险估计**：采用 0.5–6 Hz 悬架频带滤波与阻尼速度归一化消除车速混杂，结合异方差高斯 NLL 建模不确定性，并以有界 Sigmoid nnPU 彻底消除负风险下溢。
3. **热启动激光雷达门控昼夜跨时段蒸馏**：通过 $\mathrm{SE}(2)$ 变换与因果 3D 静态一致性门控 $M_{\text{static}}$ 阻断 5.2%–8.6% 跨时段动态变化区域，安全迁移日间远场语义而不破坏稀疏物理粗糙度。

<div align="center">
<img src="assets/fig1_architecture.png" alt="GeoPhy-BEV 整体模型架构（含可训练🔥与冻结❄️模块标注）" width="96%">
</div>

<details>
<summary><b>点击展开详细模型结构图（Fig. 2 范式对比 · Fig. 3 双高程可靠性融合 · Fig. 4 激光雷达门控昼夜蒸馏与物理 nnPU）</b></summary>
<br>
<div align="center">
<img src="assets/fig2_paradigm_comparison.png" alt="Fig. 2：自监督越野 BEV 融合与蒸馏范式对比（WVN、WayFAST/BEVFusion-SS、BEVDistill/UniDistill 与 GeoPhy-BEV）" width="94%">
<br><br>
<img src="assets/fig3_module1_fusion.png" alt="Fig. 3：激光雷达锚定双高程 VFM 提升与空间可靠性门控融合模块" width="94%">
<br><br>
<img src="assets/fig4_module2_d2n_nnpu.png" alt="Fig. 4：激光雷达静态门控昼夜蒸馏与速度解耦 IMU 物理 / 有界 Sigmoid nnPU 模块" width="94%">
</div>
</details>

---

## 开源范围与隐私说明

为兼顾**论文结果的完全可复现性**与**农场实际作业数据隐私保护**，本仓库与 [**Release `v1.0.0`**](https://github.com/kakushuu/GeoPhy-BEV/releases/tag/v1.0.0) 提供以下内容：

- **代码全量开源（MIT 协议）**：完整发布 `GeoPhyBEVNet` 核心模型、双高程提升、可靠性门控、速度解耦 IMU 物理监督、有界 Sigmoid nnPU、激光雷达门控昼夜蒸馏、训练/加密封存测试及 nuScenes/GOOSE 公共基准评估脚本。
- **预训练模型权重公开（CC BY 4.0 协议）**：发布全部 **13 份预注册 SHA-256 锁定权重**（`geophy-bev-checkpoints-v1.0.0.tar.gz`，**313.46 MiB**），涵盖 3 种子 GeoPhy-BEV 完整模型、3 种子 Stage-1 无蒸馏融合、3 种子 RGB-Only WVN 风格基线、LiDAR-Only、HDIF 原始频带基线及两项蒸馏消融权重，哈希值与论文封存测试记录逐字节一致。
- **精简可复现评估数据子集开源（CC BY 4.0 协议）**：发布脱敏后的**地理盲测可复现子集**（`geophy-bev-repro-eval-v1.0.0.tar.gz`，**157.67 MiB**），包含 60 m 空间隔离下的全部 **81 帧地理盲测样本**（27 帧日间盲测 + 54 帧夜间盲测）的 LiDAR BEV 张量、地平面标定、评估掩码、脱敏前视 RGB 图像与 fp16 DINOv2 ViT-B/14 特征，**足以一键完整复现论文报告的全部盲测精度（夜间 Best-IoU `0.698`、远场暗区 `0.706 ± 0.005` 及 `54/54` 配对 Wilcoxon 显著性检验）**；绝对 GPS/UTM 坐标、采集日期及完整原始农场车队录制数据因作业隐私不予公开。
- **公开基准**：nuScenes v1.0-mini 与 GOOSE 均为外部公开数据集，可配合 `scripts/run_public_nuscenes_optionA.py` 与 `scripts/run_public_goose_optionA.py` 直接运行。

---

## 快速复现

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/kakushuu/GeoPhy-BEV.git
cd GeoPhy-BEV
pip install -r requirements.txt

# 2. 下载并解压 Release v1.0.0（公开权重 + 81 帧脱敏地理盲测复现子集）
mkdir -p shards
gh release download v1.0.0 -R kakushuu/GeoPhy-BEV -D shards
tar -xzf shards/geophy-bev-checkpoints-v1.0.0.tar.gz
tar -xzf shards/geophy-bev-repro-eval-v1.0.0.tar.gz

# 3. 零依赖 SHA-256 完整性校验（校验全部 13 份权重与 81 帧复现子集）
python3 verify_release.py

# 4. 一键复现论文地理盲测表、3 种子均值±标准差及 54/54 配对 Wilcoxon 检验（支持 CPU/GPU，<15 秒）
python3 scripts/eval_repro_subset.py \
    --repro-dir ./repro_eval \
    --checkpoints-dir ./checkpoints \
    --out-json outputs/repro_metrics.json

# 5. 单帧夜间盲测推理可视化示例
python3 examples/quickstart_inference.py \
    --sample-idx 35 \
    --ckpt ./checkpoints/b5_stage2_full_s2026.pt \
    --out outputs/demo_blind_night.png
```

---

## 引用

```bibtex
@article{Guo_GeoPhyBEV_InfFus2026,
  title   = {GeoPhy-BEV: Reliability-Gated Multi-Sensor BEV Fusion and LiDAR-Gated Day-to-Night Distillation for Self-Supervised Off-Road Traversability},
  author  = {Guo, Zhou and Zhai, Weixin},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Under review; code, pretrained weights, and curated reproducibility subset: https://github.com/kakushuu/GeoPhy-BEV}
}
```
