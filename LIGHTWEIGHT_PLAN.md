# MonoUAV3D 轻量化工程计划（第一轮）

## 1. 实测结论与统计口径

建议保留旋转高度和深度残差的几何约束，先替换主干、多尺度注意力和高分辨率区域卷积。单独压缩 RAD 的收益很小。第一轮已验证教师模型的 CPU 前向和静态 ONNX，学生模型、训练及板端指标均为后续目标。

证据来自 `upstream/AntiUAV3D/configs/monouav3d_real_val.yaml`、同仓库 `lib/models/monouav3d/` 下列源码和 [本次输出](outputs/baseline_smoke/profile.json)。输入为 1×3×512×1024，FP32，eval。官方 val 权重通过长度、SHA-256 和严格键名与形状检查。4 线程预热 1 次后，3 次前向为 998.49、1007.02、991.85 ms。演示 GIF 首帧带标注和放大窗，没有对应内参，仅验证执行链路。最终置信度约 1.33×10⁻²⁷，不能据此评价检测或测距精度。

上游 README 表 4(b) 给出 41.59 M 和 78.58 GFLOPs。按参数对象去重，**可训练 41,590,546**，恰好舍入为 41.59 M。另有主干冻结的 241,504 个参数和深度分箱的 376 个固定参数，共 41,832,426。FrozenBatchNorm 的缓冲区不算参数。两个解码器与检测器共享的 bbox_embed 只记一次。表中各行互斥，投影层与区域融合层合计 8,307,780 个参数。

| 模块及代码属性 | 全部参数 | 前向 GMAC |
|---|---:|---:|
| ResNet-50-vd 主干 backbone | 23,474,016 | 45.210403 |
| 多尺度投影 input_proj | 5,639,168 | 2.483028 |
| 区域融合与门控 region_head | 2,668,612 | 7.155417 |
| depth_predictor（除编码器） | 2,078,448 | 4.089446 |
| depth_predictor.depth_encoder | 395,776 | 2.952790 |
| det2d_transformer.encoder | 1,088,640 | 11.765023 |
| det2d_transformer.decoder | 1,879,680 | 2.155960 |
| det2d_transformer 层嵌入及参考点 | 1,538 | 0.000005 |
| det3d_transformer.decoder | 2,670,720 | 2.996656 |
| query_embed | 56,320 | 0 |
| 共享 bbox_embed | 532,504 | 0.015913 |
| class_embed | 3,084 | 0.000046 |
| dim_embed_3d | 266,252 | 0.001989 |
| roll_embed、pitch_embed、yaw_embed 各一份 | 3 × 287,840 | 3 × 0.0021504 |
| depth_head（RAD） | 214,148 | 0.006405 |
| **合计** | **41,832,426** | **78.839533056** |

脚本用前向钩子按实际调用次数统计。卷积和线性层按输出元素数乘每个输出的权重数计算。标准多头注意力计入 Q/K/V、输出投影和两次注意力矩阵乘法，公式为 B[(2Q+2K)D²+2QKD]。可变形注意力只计线性层。未计插值采样、逐点运算、归一化、激活、池化、RoIAlign、三角函数和后处理。一次乘加计一次时比论文数值高 0.259533056 G，约 0.33%。乘和加分开计为 157.679066112 GFLOPs。仓库未提供表中逐算子统计脚本，不能把差额归给某一层，也不能把本表当作论文精确分项。注册但未执行的权重仍计参数，例如深度位置嵌入。GMAC 不能直接换算为 NPU 时延。

## 2. 从代码定位成本与转换障碍

- `backbone.py` 的 Backbone 使用三层卷积起始块和 [3,4,6,3] 个 BottleNeck，Joiner 返回步幅 8/16/32 的特征与位置编码。主干占约 57.3% 的已计乘加。`detector.py` 的 MonoUAV3D 把 512/1024/2048 通道投影到 256，额外的 2048→256、3×3、步幅 2 卷积仅权重就有 4,718,592 个。
- `region_segmentation.py` 的 RegionSegmentationHead 自顶向下双线性融合，经 SEBlock 和逐层 3×3 卷积生成前景概率。最高分辨率的 128×64×256→256 单个 3×3 卷积约 4.832 GMAC。`depth_predictor/depth_predictor.py` 的 DepthPredictor 对齐前三层，在 32×64 网格输出 375+1 通道，另经 `depth_predictor/transformer.py` 的 TransformerEncoderLayer 对 2048 个位置做全局注意力。
- `det2d_transformer.py` 的 Det2DTransformer 用三层 VisualEncoderLayer 编码 8192+2048+512+128=10880 个位置，再用三层 TransformerDecoderLayer 迭代更新参考框。`det3d_transformer.py` 的 Det3DTransformer 使用三层 DepthAwareDecoderLayer，依次进行深度交叉注意力、自注意力和视觉交叉注意力。配置为 8 头、4 个尺度、每尺度 4 个采样点。训练 11 组共 110 个查询，推理固定取前 10 个。固定推理查询数仍会保留随内容变化的采样位置。
- `ops/modules/ms_deform_attn.py` 的 MSDeformAttn 调用 `ops/functions/ms_deform_attn_func.py` 的 MSDeformAttnFunction，原生路径依赖 MultiScaleDeformableAttention 扩展。脚本仿照 `tools/train.py` 在内存切换到 ms_deform_attn_core_pytorch，按层 split 后执行双线性 grid_sample 和加权汇聚。三组各三层、每层四尺度，共 36 个 GridSample。
- `rotation_aware_depth.py` 中 RotationAwareDepthHead 将原图框缩放到前景加权特征图，执行 7×7 对齐 RoIAlign 和平均池化。RotationAwareDepthNet 对每轴 12 个角度分箱及残差计算绝对正余弦期望。令 S、C 表示这些期望，米制高度为 H=L·S_pitch+W·C_pitch·S_roll+H_body·C_pitch·C_roll。yaw 用于姿态和绘框，不进入该高度式。模型内部 H_rot 用厘米，几何深度 Zg=fy·(H_rot/100)/max(h_px,1)，最终 Z=max(Zg+ΔZ,0.001) 米。残差网络输入包括查询、局部特征、Zg 和几何不确定度，logsumexp 合并不确定度。参数虽少，动态取样和几何运算仍影响部署。

**ONNX 实测**。静态 opset 17 仅导出七个最终预测张量，未导出 NMS 和可视化。checker 通过，ORT CPU 与 PyTorch 在该帧满足 atol=1e-4、rtol=1e-3，深度张量最大绝对差 0.000309。追踪捕获 24 条警告，固定尺寸结果不能外推到任意形状。按 [Rockchip 2.3.2 算子表](https://github.com/airockchip/rknn-toolkit2/blob/v2.3.2/doc/RKNNToolKit2_OP_Support-2.3.2.md) 核对如下。

| 实际导出节点 | 约束及处置 |
|---|---|
| GridSample ×36、CumSum ×8、Einsum ×6、ReduceLogSumExp ×6 | 表中明确不支持。分别替换为卷积融合、移除位置累加、把逆仿射及不确定度计算移至 CPU。 |
| RoiAlign ×3、If ×3 | 前者限平均池化、batch 1，后者要求常量条件。学生取消 ROI 路径和数据依赖分支。 |
| ScatterND ×31、Sin/Cos 各 14、LayerNormalization ×29 | 不笼统判为不支持。结合形状、布局和量化检查转换日志，学生使用固定卷积输出，CPU 计算角度。 |

本机没有 rknn 包，尚未执行转换。Toolkit2 2.3.2 与板端 librknnrt 1.6.0 的组合须先实测。记录模型版本、运行库、驱动和内核版本，先用最小卷积模型做加载与数值回读。失败时在隔离测试镜像匹配厂商运行库和驱动，不直接覆盖板端系统库。

## 3. 数据和损失契约

按 `docs/antiuav3d-real/README.md` 和 `lib/datasets/antiuav3d_real/real.py` 的 AntiUAV3DRealDataset，公开集共 127,650 帧，train 81,831，val 21,918，test 23,901。trainval 为前两者并集。每个 split 有 data_info.json 和可信来源的 data_info.pkl，训练与验证图片在 trainval/images/<seq_id>/<frame_id>，测试图片位于 test/images。以序列和帧名联合索引。训练、验证有同序列不同片段，禁止随机重分帧，测试集仅作最终评估。

annos.box 是 [X,Y,Z,L,W,H,roll,pitch,yaw]，位置和尺寸用米，标注角度为度，训练与解码统一弧度。annos.box2d 为原图 xyxy，保留 track、diff、coarse_class 和 fine_class。公开评估只计 MAV，教师保留三个类别通道。每帧读取 image_info.intrinsic，变焦时不能复用固定 K。按宽度等比仿射到 1024×512 并保存逆变换，原图 1920×1080 时上下各裁去等效 60 原图像素。RGB 使用 ImageNet 均值方差。将投影中心与框中心分开监督，先逆变换再用原图 K 反投影。角点按 xyz 旋转，偏移 (a,b,c) 转为 (b,−c,a) 后加相机中心坐标并投影。

`matcher.py` 的 HungarianMatcher 使用分类、框、GIoU、投影中心代价，配置权重 2/5/2/10。`detector.py` 的 SetCriterion 包含 sigmoid focal、边距 L1、GIoU、中心 L1、尺寸 L1、三轴分箱 CE 和真值箱残差 L1。深度、Zg、H_rot 使用含 log σ 的 Laplace 损失，注意高度目标乘 100。`depth_predictor/ddn_loss/ddn_loss.py` 的 DDNLoss 做深度图分箱监督，区域分支前两级用 Dice 和 focal。2D 中间层与 3D 辅助层也有监督。学生用稠密中心分配替代集合匹配，保留几何监督，先移除深度图与区域辅助分支，再按消融结果决定是否仅训练时恢复。

## 4. light_mono3d 候选实现

1. 在 `light_mono3d/` 分离数据变换、网络、损失和独立 CPU 解码器。首版固定 NCHW 1×3×512×1024。RepVGG 风格的 3×3、1×1 和可选恒等分支在推理前折叠为 Conv+ReLU。步幅 2/4/8/16/32 通道 24/48/96/160/256，各级块数 1/2/3/3/1。无自定义 CUDA 算子。
2. P2–P5 用 1×1 统一至 64 通道，最近邻两倍上采样后逐级相加，3×3 深度卷积和 1×1 混合。P2/P3/P4 输出，分别为 128×256、64×128、32×64。对照去掉 P2 的时延和按目标像素高度分组的召回。板上对比普通卷积与深度卷积，不凭 MAC 单独选型。
3. 每级分离中心热图 1、投影中心偏移 2、左右上下边距 4、对数 LWH 3、三轴 sin/cos 6、ΔZ 和 log σ 各 1，共 18 通道。输出固定形状原始张量，几何与分类分开量化。训练按框尺度分层，在投影中心附近分配正样本，热图用 focal，框用 L1+GIoU，角度向量归一化后用余弦损失。小尺寸框单列误差，避免像素分母放大噪声。
4. CPU 做局部峰筛选、Top-K、正值解码、atan2、逆仿射、米制 H 与 Zg、残差相加、去重和投影。学生直接使用归一化角度向量的绝对分量，和教师的分箱期望存在近似差异。ΔZ 由局部卷积预测，先比较直接回归 Z、仅 Zg、Zg+ΔZ 三组。若变焦分组偏差明显，再测试 CPU 小型校准层。所有分支共用一套标定、裁剪和坐标单元测试。

## 5. 实施顺序与验收门槛

以下均为建议门槛。所有命令从本项目根目录执行，当前轮未安装软件。现有 Python 3.12.10、torch 2.7.1+cpu、torchvision 0.22.1+cpu 可执行验证。nvidia-smi 识别 RTX 5080、16,303 MiB、驱动 616.92。当前 PATH 未找到 nvcc，也未发现 MSDA 扩展。上游 requirements.txt 所列包在现有解释器和只读依赖路径中可发现。

### A. 单卡隔离环境

参考 [PyTorch 官方版本配对](https://pytorch.org/get-started/previous-versions/) 和 [Blackwell 支持说明](https://pytorch.org/blog/pytorch-2-7/)，先验证同版本 cu128 wheel。以下为后续环境命令，不修改共享解释器。

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PIP_CACHE_DIR="$PWD\outputs\pip-cache"
$env:TORCH_HOME="$PWD\outputs\torch"
$env:TEMP="$PWD\outputs\tmp"
$env:TMP=$env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
& 'D:\rfly\RflySim\Python38\python.exe' -m venv .venv-cu128
$p='.\.venv-cu128\Scripts\python.exe'
& $p -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $p -m pip install -r upstream\AntiUAV3D\requirements.txt
& $p -m pip check
& $p -c "import torch as t; assert t.cuda.is_available(); print(t.cuda.get_device_name(),t.cuda.get_device_capability(),t.cuda.get_arch_list()); x=t.randn(512,512,device='cuda',requires_grad=True); (x@x).mean().backward(); t.cuda.synchronize()"
```

教师的官方入口只在 CPU 自动回退。GPU 先在本地包装器显式启用同一 PyTorch 实现并验证反传，或在本项目构建目录复制 ops 后用匹配的 CUDA Toolkit、MSVC 和 GPU 架构编译扩展。不要在上游原地编译。验收要求 GPU 前后向、torchvision ROI 和注意力梯度均有限，固定样本与 CPU FP32 对齐，连续 100 步无 OOM。先用微批 1–2、梯度累积至有效批 16，记录峰值显存，几何损失保持 FP32。

### B. 复现教师

准备本地公开集，复制配置到本项目并设 pretrained=false，使用已校验的 val 权重。先检查 100 帧元数据、角点投影与逆仿射，往返误差小于 0.5 px。全量 val 按间隔 1 运行官方 `lib/helpers/tester_helper.py` 的 Evaluator，记录 1/2/4/8 m 的 AP 平均值、UDS、AOE、ATE、ASE、召回和分组样本数。重复评估 AP/UDS 差异不超过 0.1 个百分点。论文 47.75/56.18 属原始列表，仅作背景。当前 data 为空，未完成此门槛。

### C. 学生与蒸馏

先在 64 帧上过拟合检查，中心召回达到 95%（原图中心误差 ≤5 px），再固定划分训练。首轮目标 ≤5 M 参数、≤15 GMAC，同口径检查。先仅训练中心与框，再逐步加入尺寸、姿态、几何和残差。记录无蒸馏基线和三个随机种子结果。

冻结教师，仅缓存 train 的输出、原始 K、逆仿射、序列帧号和权重哈希。按 GT 匹配教师查询并对齐到学生网格，对未匹配目标保留真值监督。分类用温度 2 的软目标，框和尺寸用 L1，角度转单位向量，深度按不确定度降权。起始总损失为监督损失加 0.5 倍分类蒸馏和 0.25 倍几何蒸馏。空间增强同步变换标签和缓存，无法对齐时关闭该样本蒸馏。逐项比较标签、输出蒸馏和仅训练时的特征适配。建议门槛为相对无蒸馏模型 AP 或 UDS 提高 ≥1 点且另一项下降 ≤0.5 点，最终两项均达到同划分教师的 90% 以上。

### D. 静态导出及板测

折叠卷积和 BN，导出固定 batch 1 的 ONNX，先用 opset 17，禁止动态轴和自定义域。100 帧核对折叠前后及 ORT 输出，要求 atol=1e-4、rtol=1e-3，检查无上述禁用节点。记录 RGB 顺序、归一化位置和各输出步幅，防止二次归一化。

在独立 Linux 转换环境用 Toolkit2 2.3.2 先做非量化 FP16，再从 train 分层抽取 512–1024 帧覆盖亮度、焦距和目标尺寸做 INT8 校准。逐层检查偏差，必要时将深度、角度、尺寸末层保留 FP16，仍不达标再做量化感知训练。要求 FP16 相对学生 FP32 的 AP/UDS 各下降 ≤0.5 点，混合 INT8 各下降 ≤1.5 点，深度 MAE 增幅 ≤5%。

在 RK3588 实测单核和三核配置，预热 50 帧后连续 1000 帧，分别记录预处理、拷贝、NPU、CPU 解码及端到端 P50/P95、内存、温度和回退节点。暂定持续 ≥20 FPS、端到端 P95 ≤60 ms、连续 30 分钟无崩溃或明显降频。若失败，先定位耗时阶段，再比较 P2 通道缩减和 768×384 静态输入，重新评估小目标召回。6 TOPS 为硬件峰值，不能作为验收结果。

