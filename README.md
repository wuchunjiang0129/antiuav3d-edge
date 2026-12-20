<div align="center">

# AntiUAV3D-Edge

**面向 RK3588 机载端的轻量化单目 3D 反无感知与动力学姿态跟踪框架**

*2,394× 算力压缩 · `ROI-LightRAD` 轻量化前端 + `Dynamic-RAD ESKF` 物理动力学闭环 · RK3588 真机实测 63.5–71.5 FPS*

[![Platform](https://img.shields.io/badge/Edge-RK3588%20NPU-00b894?style=flat-square)](#3-rk3588-真机端侧实测)
[![Throughput](https://img.shields.io/badge/Speed-63.5~71.5%20FPS-0984e3?style=flat-square)](#3-rk3588-真机端侧实测)
[![Compute](https://img.shields.io/badge/Compute-0.033%20GMAC%20(-2394%C3%97)-6c5ce7?style=flat-square)](#模型压缩与算子审计)
[![RKNN](https://img.shields.io/badge/RKNN%202.3.2-0%20Blocked%20Ops-00cec9?style=flat-square)](#模型压缩与算子审计)
[![ESKF](https://img.shields.io/badge/Backend-13--DoF%20SE(3)%20ESKF-fdcb6e?style=flat-square)](#核心架构与亮点)
[![Python](https://img.shields.io/badge/Python-3.8%20%7C%203.12-3776ab?style=flat-square)](#快速开始)

[架构总览](#-架构总览) · [核心亮点](#-核心亮点) · [实测结果](#-实测结果) · [项目结构](#-项目结构与分支规划) · [快速开始](#-快速开始) · [接口契约](#-冻结-onnx-接口契约) · [路线图](#-当前边界与路线图)

</div>

---

## 🔭 架构总览

**AntiUAV3D-Edge** 针对空对空/反无人机场景下单目 3D 检测**算力过重（无法上板）**与**单帧姿态翻转/深度剧烈抖动**两大痛点，对 AAAI 2027 基准方法 [MonoUAV3D](https://github.com/stanginch/AntiUAV3D) 进行深度解构与端侧重构：

- **前端极轻量化（`ROI-LightRAD`）**：砍掉 99.95% 的全图重算力（`ResNet-50` + 含 36 个 `GridSample` 的 Deformable Transformer），由板端 `YOLO + LightFC` 提供高帧率 2D 框，仅摘取 `MonoUAV3D` 最核心的 **0.5% 零件**（浓缩前景门控 + 三轴 12-bin 角度分布头 + `RAD` 残差与 Laplace 不确定度），实现 **0 个 RKNN 禁用算子**、RK3588 NPU 单帧 **1.94 ms**。
- **后端物理动力学闭环（`Dynamic-RAD ESKF`）**：纯 NumPy/SciPy 实现的 13 维流形误差状态卡尔曼滤波（零 PyTorch 依赖，RK3588 ARM CPU 仅 **1.84 ms**），将多旋翼平动—推力耦合动力学方程反馈回 12-bin 角度解码与不确定度门控，输出连续平滑的 3D 位置与显式 **Body Frame 三轴**。

<p align="center">
  <img src="docs/assets/architecture.jpg" alt="MonoUAV3D 内部架构解构与端侧多阶段演进全景图" width="100%" />
</p>

---

## ✨ 核心亮点

- **物理动力学 × 12-bin 概率闭环（`dynamic_rad/`）**
  - 状态定义在 $\mathbb{R}^3 \times \mathbb{R}^3 \times SO(3) \times \mathbb{R}^3 \times \mathbb{R}$，显式建模四旋翼动力学 $\dot{\mathbf{v}} = \mathbf{g} + a_T P_{L2C}(R\mathbf{e}_3) - c_d\mathbf{v}$ 及其解析推力—姿态耦合雅可比。
  - **Logit 空间 von Mises 先验引导解码**：有效抑制四旋翼 4 重对称引起的 90°/180° Yaw 翻转。
  - **纯视觉 $C_4$ 谐波合矢量方差**：观测噪声严格仅由视觉似然计算，杜绝先验重复计数导致的协方差塌缩；先做 $SO(3)$ 卡方门控再做同口径深度更新，并支持目标短暂遮挡期动力学推演。
- **2,394× 算力压缩与 RKNN 零障碍（`roi_pose_exp/` · `roi_pose_v3/`）**
  - 参数量由 `41.83M` 压至 **`0.56M`（75×）**，计算量由 `78.84 GMAC` 压至 **`0.033 GMAC`（2,394×）**，清除全部 56 个 RKNN Toolkit2 2.3.2 不支持算子。
  - 实证保留 161 参数 ROI 前景空间门控、相机射线条件 `(u_n, v_n)` 与离线 `MonoUAV3D` 教师蒸馏链路。
- **RK3588 真机 63.5–71.5 FPS 端侧串联 + 交互式 3D 遥测前端（`deploy_rk3588/`）**
  - 零侵入串联 `YOLO (anchor_free)` + `LightFC (3核 NPU)` + **27.8× 加速的直接切片 & 5 点稀疏去畸变** + `C_v2_fp16.rknn` + `Dynamic-RAD ESKF`。
  - 内置零外部依赖 HTML5 Canvas 暗色航空遥测 Web 前端（`deploy_rk3588/web_viewer/`），支持 **150 帧实测回放**与 **RK3588 实时相机直连**，同步展示 2D 框、3D 视线向量、显式 Body Frame 三轴、可拖拽 3D 单位球及逐阶段耗时瀑布条。
- **严格解耦与冻结契约（`deploy_rk3588/contract.json`）**
  - 核心后端与 PyTorch / 上游代码零耦合；算法训练线与板端部署线共享冻结静态 ONNX I/O 契约，后续训练的新权重（`.onnx → .rknn`）即插即用，无需改动端侧代码。

---

## 📊 实测结果

### 1. `AntiUAV3D-real` 真实 9-DoF RTK 真值验证（180 帧，37 m / 92 m / 149 m）

在 `AntiUAV3D-real` 公开验证集 3 段连续实拍航拍序列（各 60 帧，冻结官方 `MonoUAV3D` 前端，180/180 全检出）上直接与 RTK 9-DoF 真值对比：

<p align="center">
  <img src="docs/assets/antiuav3d_val_overlay.jpg" alt="AntiUAV3D 真实航拍 3D Body Frame 三轴真值对比" width="100%" />
</p>

| 方法（180 帧真实 RTK 真值汇总） | 3D ATE<br>MAE / RMSE ↓ | 深度<br>MAE / RMSE ↓ | Hit@1/2/4/8m<br>均值 (Hit@8m) ↑ | Body 测地误差 ↓ | 推力轴 $\hat{\mathbf{z}}_b$ ↓ | AOE ↓ | 帧间抖动<br>(姿态 / 深度) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw MonoUAV3D** | 2.93 / 4.04 m | 2.93 / 4.04 m | 60.7% (92.2%) | 80.3° | 19.2° | 33.0° | 31.91°/f · 2.10 m/f |
| **+ Dynamic-RAD (`direct_depth`)** | **2.59 / 3.27 m** | **2.57 / 3.25 m** | **62.8% (100.0%)** | **71.3°** | **14.0°** | **29.7°** | **2.81°/f · 0.28 m/f** |
| **改善幅度** | **-11.6% / -19.1%** | **-12.3% / -19.6%** | **+2.1% (+7.8%)** | **-11.2%** | **-27.1%** | **-10.0%** | **-91.2% / -86.7%** |

<details>
<summary><strong>展开查看分距离段（37 m / 92 m / 149 m）详细指标与 4 联对比图</strong></summary>

<br />

| 序列（真实距离） | 方法 | 深度 MAE ↓ | Hit@1/2/4/8m ↑ | 测地误差 ↓ | 推力轴 ↓ | Yaw 翻转 >60° ↓ | 姿态抖动 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clip 1** (`train_seq_0016`, ~37 m) | Raw → **Dynamic-RAD** | 2.34 → **2.20 m** | 63.8% → 62.9% | 24.1° → **17.5° (-27%)** | 16.7° → **15.8°** | 5.0% → **0.0%** | 18.7° → **2.16°/f** |
| **Clip 2** (`train_seq_0018`, ~92 m) | Raw → **Dynamic-RAD** | 1.45 → **0.73 m (-50%)** | 78.3% → **93.3%** | 152.7° → 177.5°* | 11.4° → **9.9°** | 83.3% → 100%* | 35.7° → **1.96°/f** |
| **Clip 3** (`train_seq_0019`, ~149 m) | Raw → **Dynamic-RAD** | 4.99 → **4.79 m** | 40.0% → 32.1% | 64.2° → **19.0° (-70%)** | 29.6° → **16.3° (-45%)** | 35.0% → **0.0%** | 41.4° → **4.31°/f** |

> \* Clip 2 为 92 m 处侧面逆光剪影，单帧检测器在第 0 帧即已反转 175°（83.3% 帧反转），单假设滤波器稳定锁在反分支（`mod 180°` 误差仅 **2.80°**，优于 Raw 的 3.86°），这也明确了下一步引入**多假设 Yaw 滤波**的必要性。

<p align="center">
  <img src="docs/assets/antiuav3d_val_metrics.png" alt="AntiUAV3D val 4 联指标对比" width="95%" />
</p>

</details>

---

### 2. 6-DoF 四旋翼动力学仿真 4 组公平消融（5 随机种子）

所有方法共享完全相同的噪声观测（294 公共检测帧 + 6 帧全遮挡，含 20% 随机 90°/180° Yaw 翻转与 5% 模糊野值）：

| 方法（Seed 42 / 5 种子均值） | Body 测地误差 ↓ | 推力轴 $\hat{\mathbf{z}}_b$ ↓ | Yaw 翻转 >60° ↓ | 深度 RMSE ↓ | 3D ATE RMSE ↓ | 6 帧全遮挡可用率 | ESKF 耗时 (PC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw MonoUAV3D | 29.06° (25.58°) | 9.53° | 63 (54.0) | 2.103 m (2.254 m) | 2.148 m (2.306 m) | 0 / 6 | 0.12 ms |
| Single-Frame Dual-Axis | 29.06° | 9.53° | 63 | 1.718 m | 1.761 m | 0 / 6 | 0.12 ms |
| Prior-Guided Only | 4.68° | 3.81° | **0** | 1.622 m | 1.663 m | 0 / 6 | 0.20 ms |
| **Full Dynamic-RAD ESKF** | **3.06° (2.83°)** | **2.45°** | **0 (0.0)** | **0.258 m (0.279 m)** | **0.263 m (0.284 m)** | **6 / 6 (ATE 0.26 m)** | **0.90 ms** |

---

### 3. RK3588 真机端侧实测

#### 模型压缩与算子审计

| 模型 | 参数量 | 计算量 (GMAC) | 算力压缩比 | RKNN 2.3.2 禁用算子 | RKNN FP16 vs ORT 最大误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 官方全量 `MonoUAV3D` | `41,832,426` | `78.840` | `1×` | **56** (`GridSample×36` 等) | 无法直接编译 |
| **`ROI-LightRAD v2` (`C_v2`)** | **`557,803`** | **`0.03293`** | **`2,394×`** | **`0`** | **`≤ 0.0028`**（实拍 CSI 裁剪） |
| `ROI-LightRAD v3` (`C_v3`) | `698,251` | `0.03315` | `2,378×` | **`0`** | ORT 校验 `1.91×10⁻⁶` |

#### RK3588 真机全链路延迟与帧率（150 帧实拍 CSI IMX415 录像，`taskset -c 4-7` 大核绑定）

| RK3588 真机阶段 | 优化前（逐像素 remap） | **优化后（切片 + 5 点去畸变 + A76 大核）** | 提升 |
| :--- | :---: | :---: | :---: |
| `LightFC` 2D 跟踪（3 核 NPU） | `9.88 ms` | **`10.47 ms`** (P50) | — |
| `ROI 预处理 (roi_prep_ms)` | `22.91 ms` | **`0.82 ms`** (P50) | **提速 27.8×** |
| `C_v2_fp16.rknn` 3D 头（NPU） | `2.06 ms` | **`1.94 ms`** (P50) | — |
| `Dynamic-RAD ESKF`（ARM CPU） | `1.88 ms` | **`1.84 ms`** (P50) | — |
| **单帧总耗时 P50 / P95** | `36.96 / 69.50 ms` | **`15.18 / 22.73 ms`** | **耗时降 58.9%** |
| **综合帧率 / 纯跟踪+3D 帧率** | `23.7 / 25.5 FPS` | **`56.6 / 63.5 FPS`**（实时 CSI 流达 **`63.4 / 71.5 FPS`**） | **2.49×** |

---

## 📁 项目结构与分支规划

```text
antiuav3d-edge/
├── dynamic_rad/                 # 核心后端（零 Torch 依赖）：SE(3) ESKF、先验 12-bin 解码、适配器与 22 项单测
│   ├── so3_math.py              # SO(3) Exp/Log、Euler↔右扰动雅可比、P_L2C 坐标映射
│   ├── prior_decoder.py         # Logit 空间 von Mises 先验解码 + 纯视觉 C4 谐波方差
│   ├── eskf.py                  # 13 维四旋翼动力学 ESKF（Joseph 更新 + 卡方门控 + 遮挡推演）
│   ├── monouav3d_adapter.py     # 非侵入式 MonoUAV3D 读取适配器（可选）
│   ├── eval_benchmark.py        # 6-DoF 仿真 4 组消融与真实序列对比评估 CLI
│   └── tests/test_dynamic_rad.py
├── deploy_rk3588/               # RK3588 端侧部署包（Python 3.8 兼容）+ 交互式 Web 3D 前端
│   ├── contract.json            # 冻结静态 ONNX I/O 契约（线 1 / 线 2 唯一接口）
│   ├── dynamic_rad_core/        # 纯 NumPy/SciPy Python 3.8 兼容核
│   ├── roi_preprocess.py        # 0.82 ms 直接切片 + 5 点稀疏去畸变预处理
│   ├── convert_rknn.py          # RKNN Toolkit2 2.3.2 编译、精度对拍与多核测速
│   ├── rk3588_e2e_pipeline.py   # 离线录像端到端串联测速与前端数据导出
│   ├── rk3588_live_server.py    # 实时 CSI 相机 + NPU 推理 HTTP 服务（端口 8770）
│   └── web_viewer/              # 零外部依赖 HTML5 航空遥测前端（回放 + 实时双模）
├── roi_pose_exp/                # 轻量化前端 v1 / v2 对照实验（Direct6D vs PnP vs ROI-LightRAD）
├── roi_pose_v3/                 # v3 空间展平（CoordConv）+ 真实航拍 MonoUAV3D 教师蒸馏原型
├── configs/camera_calib.yaml    # 实机 CSI IMX415 1280×720 标定内参
├── scripts/                     # 基线剖析、标定单帧检验与批量画廊脚本
├── docs/assets/                 # README 展示图
└── LIGHTWEIGHT_PLAN.md          # MonoUAV3D 逐模块算力解剖与轻量化工程计划
```

**并行开发分支策略**：
- `main`：稳定主干，维护 `dynamic_rad/` 核心与 `deploy_rk3588/contract.json` 冻结契约；
- `feat/rk3588-deploy`：端侧部署、板载 NPU/大核调优、动平台飞控 IMU 接入与 Web 可视化；
- `feat/rtx5080-train`：RTX 5080 预训练轻量主干（`MobileNetV3-Small` 等）与 `AntiUAV3D` 全量真值/教师蒸馏训练。

---

## 🚀 快速开始

### 1. 运行核心单元测试（零 GPU / 零数据集，约 1 秒）

```bash
# 核心 SO(3) 雅可比、先验解耦方差、卡方门控与遮挡推演（22 项测试）
python -B -m unittest dynamic_rad/tests/test_dynamic_rad.py

# RK3588 部署契约、Python 3.8 语法与快速裁剪验证（10 项测试）
python -B -m unittest deploy_rk3588/test_deploy_local.py
```

### 2. 运行 6-DoF 动力学仿真 4 组公平消融

```bash
python -B -m dynamic_rad.eval_benchmark --mode sim --seed 42
```

### 3. RK3588 板端编译 RKNN、实机测速与 Web 3D 交互前端

```bash
# [RK3588 板端] 1. 编译静态 ONNX -> FP16 RKNN 并完成精度对拍
cd /home/cat/rfly_det3d/deploy_rk3588
PY=/home/cat/bvr-tools/rknn-env/bin/python
$PY -B convert_rknn.py --onnx models/C_v2.onnx --out models/C_v2_fp16.rknn

# [RK3588 板端] 2. 绑定 A76 大核跑 150 帧真机串联测速（63.5 FPS）并导出前端数据
taskset -c 4-7 $PY -B rk3588_e2e_pipeline.py \
  --frames 150 --start 1275 --verify-interval 30 --pose-core 012 \
  --out e2e_core012_a76.json --export-viewer-dir viewer_export

# [RK3588 板端] 3. 可选：启动实时 CSI 相机推理服务（端口 8770）
taskset -c 4-7 $PY -B rk3588_live_server.py --port 8770 --pose-core 012
```

```powershell
# [本地 PC] 启动零依赖 3D 遥测 Web 前端（默认 http://127.0.0.1:8769）
cd deploy_rk3588\web_viewer
python -B server.py --host 127.0.0.1 --port 8769 --data-dir data --rk-live-url http://192.168.1.131:8770
```

<details>
<summary><strong>4. 展开查看官方 MonoUAV3D 教师基线校验与 AntiUAV3D 数据集准备</strong></summary>

1. 将官方源码克隆至 `upstream/AntiUAV3D/`（只读引用，不在原处修改）：
   ```bash
   git clone https://github.com/stanginch/AntiUAV3D.git upstream/AntiUAV3D
   ```
2. 将官方 `val` 权重放至 `checkpoints/monouav3d/val/checkpoint_best.pth`（501,300,040 bytes，SHA-256：`6cc727565f5ae4739f61292ef8b4cbb203604a04c9e99e7467337e0ec17d5ff9`）。
3. 从 [Hugging Face · stanginch/AntiUAV3D](https://huggingface.co/datasets/stanginch/AntiUAV3D) 下载 `AntiUAV3D.zip`（24.9 GB）并解压至 `data/antiuav3d-real/{train,val,trainval,test}`。
4. 运行基线算子与精度剖析：
   ```powershell
   python -B scripts\verify_baseline.py --checkpoint checkpoints\monouav3d\val\checkpoint_best.pth
   ```

</details>

---

## 🔌 冻结 ONNX 接口契约

为保证算法训练与板端部署彻底解耦，所有轻量前端导出的静态 ONNX（Opset 17，Batch 1，0 个 RKNN 禁用算子）统一遵循 [deploy_rk3588/contract.json](deploy_rk3588/contract.json)：

| 方向 | 张量名 | 形状与类型 | 语义说明 |
| :--- | :--- | :--- | :--- |
| **Input 0** | `roi` | `float32 [1, 3, 128, 128]` | NCHW，**BGR** 通道顺序，`(uint8 - 120.0) / 64.0` 归一化方框裁剪 |
| **Input 1** | `metadata` | `float32 [1, 5]` | `[(u-cx)/fx, (v-cy)/fy, ln(w/40), ln(h/40), z_nom]`（基于 5 点去畸变结果） |
| **Output 0–2** | `roll_24` / `pitch_24` / `yaw_24` | `float32 [1, 24]` | 前 12 维分箱 logits（中心 $k\cdot\pi/6$），后 12 维弧度残差（局部外旋 `xyz`） |
| **Output 3** | `delta_logsigma` | `float32 [1, 2]` | `[delta_z_m, log_sigma_depth]`，校准深度 $Z = z_{\text{nom}} + \Delta Z$ |

---

## 🧭 当前边界与路线图

> **诚实边界说明**：
> 1. 端侧测速所用的 `C_v2_fp16.rknn` 为 **1,600 张合成四旋翼图**训出的结构与算力验证权重，**尚不具备实拍泛化精度**；真实 9-DoF 精度验证目前基于官方冻结 `MonoUAV3D` 前端 + `Dynamic-RAD ESKF` 后端完成。
> 2. 当前 `Dynamic-RAD ESKF` 假设静止相机坐标系；机载大机动实飞需升级至世界惯性系并接入飞控 IMU/位姿。
> 3. 单假设 ESKF 在侧面剪影首帧 180° 判反时会锁定反分支，需引入多假设 Yaw 滤波进一步消歧。

- [x] 解构 `MonoUAV3D` 全模块参数/GMAC 与 RKNN 2.3.2 算子兼容性（[LIGHTWEIGHT_PLAN.md](LIGHTWEIGHT_PLAN.md)）
- [x] 实现纯 NumPy/SciPy 13 维四旋翼动力学 `Dynamic-RAD ESKF`（22 项单测 + 两轮独立代码复审通过）
- [x] 完成 `AntiUAV3D-real` 真实 9-DoF RTK 真值验证（姿态抖动 -91.2%，推力轴 -27.1%，深度三段全胜）
- [x] 完成 `ROI-LightRAD` 2,394× 压缩、静态 ONNX 导出及 RK3588 真机 **63.5–71.5 FPS** 串联与 Web 3D 交互可视化
- [ ] 在 RTX 5080（`cu128`）上基于 `AntiUAV3D` 8.1 万帧真值训练 **ImageNet 预训练轻量主干（`MobileNetV3-Small` 等）+ 教师蒸馏 + 强框抖动增强**，替换端侧 `.rknn` 权重
- [ ] 升级 `Dynamic-RAD ESKF` 至**动平台世界系（接入飞控 IMU/位姿）**并加入**多假设 Yaw 滤波**破解首帧 180° 锁死

---

## 🙏 致谢与参考

本项目受以下开源工作与基准启发，在此致谢：
- **AntiUAV3D / MonoUAV3D** (*AAAI 2027*): Tang et al., *AntiUAV3D: A Large-Scale Benchmark for Monocular 3D UAV Detection in the Wild* — [GitHub](https://github.com/stanginch/AntiUAV3D) · [arXiv:2612.18553](https://arxiv.org/abs/2612.18553) · [Dataset](https://huggingface.co/datasets/stanginch/AntiUAV3D)
- **LightFC / NanoTrack**: 面向边缘端的轻量化 2D 目标跟踪框架
- **Rockchip RKNN-Toolkit2**: RK3588 NPU 编译与推理运行库
