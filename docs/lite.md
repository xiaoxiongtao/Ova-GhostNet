# 轻量化与边缘部署（Lite 路线）

本文档定义 Route 2：**只保留 CSLF 的轻量模型**，用宽度缩放、192 输入、均匀融合和低成本对齐把模型压到 40–50k 参数，面向边缘部署。AR-Ghost 与动态加权保留在仓库中用于消融复现，但不再是部署模型的组成部分。

> 注意：以下“目标”是根据现有消融和参数量推算的**待验证目标**，不是已经跑出的结果。当前已验证的结果只有 A2（完整宽度、224 输入）：五分类 Macro-F1 **97.80**、PCOS **97.21**。

---

## 1. 为什么是 CSLF-only

现有消融（3 seeds，测试集 Macro-F1）：

| 变体 | 结构 | 五分类 | PCOS |
| --- | --- | ---: | ---: |
| A0 | GhostNet 基线 | 95.68 | 97.10 |
| A1 | 仅 AR-Ghost | 97.31 | 95.82 |
| A2 | 仅 CSLF | **97.80** | **97.21** |
| A3 | 完整＋动态权重 | 96.91 | 91.72 ± 6.42 |
| A4 | 完整＋均匀权重 | 98.61 | 96.42 |
| A5 | 完整＋静态权重 | 98.30 | 95.02 |

结论：

- CSLF 是唯一在两个数据集上方向都为正、且在五分类 3/3 seeds 为正的模块；
- AR-Ghost 五分类 +1.63、PCOS −1.28，方向不一致；
- 动态加权在两个数据集都低于 A4/A5，不被支持；
- A2 比完整动态模型更准（五分类 97.80 vs 96.91；PCOS 97.21 vs 91.72），同时参数更少、算子更简单。

因此部署模型采用 **GhostNet + CSLF，关闭 AR**。

## 2. 模型定义

```
Ova-GhostNet-Lite = GhostNet(width_mult) + CSLF(dim, weighting, align)
```

关键开关（均在 `configs/defaults.yaml` 中）：

| 配置 | 值 | 作用 |
| --- | --- | --- |
| `model.use_ar` | `false` | 关闭 AR-Ghost（部署模型） |
| `model.use_cslf` | `true` | 保留跨阶段融合 |
| `model.width_mult` | `0.875` / `0.75` | 全网络通道缩放（8 的倍数对齐） |
| `model.cslf_dim` | `24` / `16` | 融合维度 |
| `model.cslf_weighting` | `dynamic` / `uniform` | 动态 beta 或固定 0.5/0.5 |
| `model.cslf_align` | `upsample` / `downsample` | 深特征上采样，或浅特征池化到 14×14 |
| `data.input_size` | `224` / `192` | 精度点 / 边缘点（224→192 计算量 ×0.735） |

边缘版（`lite_edge_*.yaml`）使用 `uniform + downsample`：去掉 beta MLP 和 bilinear interpolate，融合只在 14×14 上做，算子更标准、延迟更低。

## 3. 参数量

以下计数按当前代码逐层计算；A0/A2/A4 的参数量与实际训练记录一致（GhostNet 五分类 57,957，完整模型 69,929）。

| 变体 | 五分类参数 | 相对 GhostNet | 说明 |
| --- | ---: | ---: | --- |
| A0 GhostNet | 57,957 | — | 基线 |
| A2 完整（224） | 62,155 | +7.2% | 已验证 97.80 |
| A4 完整（224） | 65,395 | +12.8% | 已验证 98.61 |
| A2 + stage4/5 瘦身 | ~47,955 | −17.3% | 备选 |
| A2 w=0.875（`lite_*.yaml`） | ~49,955 | −13.8% | 第一步验证 |
| A4 w=0.875 | ~52,747 | −9.0% | 保 AR 的备选 |
| A2 w=0.75（`lite_edge_*.yaml`） | ~40,781 | −29.6% | 目标模型（uniform beta，dim=16） |
| A4 w=0.75 | ~43,471 | −25.0% | 保 AR 的备选 |

宽度缩放后的实际通道数由 `make_divisible(..., 8)` 决定，和上表可能有几百个参数的偏差。

> 注意：`make_divisible` 会把 `16×0.75=12` 舍入回 16，因此 w=0.75 时 stem/Stage1 的通道几乎不变，Stage2 仍为 24。参数和计算量的收益主要来自 Stage3–5 的通道缩减和 192 输入；如果还需要更激进的早期降采样，可以另做 stride-4 stem，但那会改变精度/延迟的权衡。

计算量（按工作簿的 fvcore 口径估算）：

| 配置 | 五分类计算量 | 相对 GhostNet 224 |
| --- | ---: | ---: |
| GhostNet 224 | ~0.057 G | 1.00× |
| A2 224 | ~0.060 G | 1.05× |
| A2 w=0.875 224 | ~0.051 G | 0.89× |
| A2 w=0.75 224 | ~0.046 G | 0.81× |
| A2 w=0.75 192 | ~0.034 G | 0.60× |

> fvcore 的 `flops` 实际按 MAC 计数（1 MAC = 1 flop）；`macs_g` 已按此修正。论文中要么写 GMACs，要么注明 FLOPs 是 MAC 的 2 倍口径，不要混用。

## 4. 实验顺序

### 第 1 步：精度验证（w=0.875，224，100 epochs）

```bash
python -m scripts.train --config configs/experiments/lite_ovarian5.yaml --seed 42
python -m scripts.train --config configs/experiments/lite_ovarian5.yaml --seed 43
python -m scripts.train --config configs/experiments/lite_ovarian5.yaml --seed 44

python -m scripts.train --config configs/experiments/lite_pcos.yaml --seed 42
python -m scripts.train --config configs/experiments/lite_pcos.yaml --seed 43
python -m scripts.train --config configs/experiments/lite_pcos.yaml --seed 44
```

决策门（五分类为主，PCOS 为 sanity check）：

- 当前 224/100 为 **96.70**：优先试 w=0.9375（55,519）或蒸馏，目标 97.0–97.5；
- 若仍 <97.0 但 ≥96.5，可作为 50k 预算下的 Pareto 点保留；
- 若 <96.5，再考虑 A4-w0.875（≈52.7k）或 stage3 保持、只瘦 stage4/5（≈48k）；
- 不建议用 192 追求精度（实测只有 95.50），也不建议为了 PCOS 的小数点差异调整模型：PCOS 已饱和，受近重复/标签问题限制。

#### 已跑通的第一个点（seed42，w=0.875，192，50 epochs）

| 指标 | val | test |
| --- | ---: | ---: |
| Accuracy | 95.03 | 95.65 |
| Macro-F1 | **94.95** | **95.50** |
| Macro-AUROC | 99.15 | 99.76 |
| 最佳 epoch | 46 / 50 | — |

- 训练集 accuracy 已到 99.2%，val 在 epoch 34 后基本平台化：**不是欠拟合，单纯加 epoch 收益有限**。
- 错误几乎全部集中在 `complex_cyst ↔ simple_cyst`：test 混淆矩阵为 4 + 11 个错，其余三类全对；两类 F1 分别为 0.895 / 0.880。
- 这个点与 GhostNet 基线（五分类 95.58）基本持平，低于完整 A2（97.80）。下一步优先把输入恢复到 **224**，而不是先压到 w=0.75；如果 224 仍不够，再试“保留 stage3 宽度、只瘦 stage4/5”的变体。

#### 第二个点（seed42，w=0.875，224，100 epochs）

| 指标 | val | test |
| --- | ---: | ---: |
| Accuracy | 97.08 | 96.81 |
| Macro-F1 | **97.04** | **96.70** |
| Macro-AUROC | 99.61 | 99.85 |
| 最佳 epoch | 31（早停于 46） | — |

- 相比 192/50：test +1.20；相比 GhostNet seed42（95.48）：+1.22；相比完整 A2 seed42（97.30）：−0.60，但参数量少 12k（49,955 vs 62,155）。
- 细粒度两类恢复：complex_cyst 0.930、simple_cyst 0.912；其余三类接近满分。
- **仍然不是“没训练够”**：最佳 epoch 31，之后 train acc 从 97.8% 升到 99.5%，val 在 96.4–97.0 徘徊；patience=15 自动早停。继续加大 epochs 不会补上剩余差距，除非同时加正则/增强。
- 下一步：w=0.9375（55,519 参数，仍小于 GhostNet，stage3 保持 40）或蒸馏；w=0.75/192 的边缘点留到精度点确定后再验证。

### 第 2 步（可选）：stage4/5 瘦身

保留 stage3（细节）和 CSLF，只缩 stage4/5：

- stage4: 80→64，hidden 240→192
- stage5: 80→64，hidden 200→160
- CSLF dim 24→16

约 48k 参数，精度风险比全网络宽度缩放更低。当前仓库未内置 stage-specific 瘦身开关；需要临时修改 `BASE_STAGE_CHANNELS` / `BASE_HIDDEN`，或新增一个专用 builder。

### 第 3 步：边缘目标（w=0.75，192，uniform/downsample，蒸馏）

```bash
python -m scripts.train \
  --config configs/experiments/lite_edge_ovarian5.yaml \
  --set train.distill.enabled=true \
  --set train.distill.teacher_checkpoint=outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt \
  --set train.distill.temperature=4.0 \
  --set train.distill.alpha=0.5 \
  --seed 42
```

- 教师可以直接用完整模型（A3）或 A4（五分类更好）的 `best.pt`；教师的模型结构从 checkpoint 里保存的 `config` 自动读取；
- 若 A4 教师不够，可换 GoogLeNet/EfficientNet-B0 的 checkpoint（需要先用相同的训练脚本训好）；
- 蒸馏默认关闭（`train.distill.enabled=false`），不影响现有实验。

## 5. 效率与部署测量

```bash
# PyTorch eager：params / MACs / 延迟 / 体积
python -m scripts.benchmark_efficiency \
  --dataset ovarian5 \
  --config configs/experiments/lite_edge_ovarian5.yaml \
  --batch-sizes 1 32 --device cpu cuda

# ONNX Runtime：部署口径延迟 + 可选 weights-only INT8
python -m scripts.benchmark_deployment \
  --config configs/experiments/lite_edge_ovarian5.yaml \
  --checkpoint outputs/runs/ovarian5/lite_edge_ovarian5/seed42/checkpoints/best.pt \
  --provider cpu --int8 --runs 100

# 逐层结构表
python -m scripts.architecture_table \
  --config configs/experiments/lite_edge_ovarian5.yaml
```

部署脚本需要额外依赖：

```bash
pip install -r requirements-deploy.txt
# 或
pip install -e ".[deploy]"
```

注意：

- ONNX Runtime 的 `quantize_dynamic` 只量化权重，主要加速 MatMul/Gemm；Conv 的 INT8 加速要用静态 QDQ 或 QAT，需在目标设备上另做。
- 论文里至少报告：params、GMACs、模型体积、FP32/FP16/INT8 延迟（p50/p95）、峰值内存、端到端延迟（含 resize/CLAHE）。
- 所有对比模型必须在**同一设备、同一 runtime、同一精度、同一输入尺寸**下重测；不要拿本模型的 INT8 对比别人的 FP32。

## 6. 边缘部署检查清单

- [ ] 目标设备明确（Jetson / 树莓派 / 手机 NPU / MCU），并记录 CPU/GPU/NPU 型号、内存、功耗模式。
- [ ] 算子兼容性：`split`、`cat`、`interpolate`、`adaptive_avg_pool` 在目标 runtime 上是否原生支持；不支持就换 `downsample` 融合或去掉分支。
- [ ] FP32/FP16/INT8 三档精度都测；INT8 优先静态 QDQ，掉点超过 1 个点再上 QAT。
- [ ] 批次 1 和批次 32 都测；边缘通常 batch=1，延迟用 p50/p95，不用单次最好值。
- [ ] 端到端延迟：预处理（resize、CLAHE、归一化）可能比模型还慢，必须单独计时。
- [ ] 峰值内存/模型体积：FP32 ~0.16 MB，INT8 ~0.04 MB（w=0.75）。
- [ ] 同一 runtime 下跑所有对比模型（ResNet18、MobileNetV3、GhostNet 等），否则“最快”不成立。

## 7. 目标指标（待实测）

| 指标 | 目标 |
| --- | --- |
| 参数量（五分类） | 49.9k（精度点）/ 40.8k（边缘点），均 < GhostNet 57,957 |
| 计算量 | 0.051 GMACs（224，约 GhostNet 的 0.89×）/ 0.034（192，0.60×） |
| 五分类 Macro-F1 | 当前 96.70（w=0.875/224）；目标 97.0–97.5（w=0.9375 或蒸馏） |
| PCOS Macro-F1 | 96.5–97.2（待测） |
| 模型体积 | 49.9k FP32 ~0.20 MB / INT8 ~0.05 MB |
| 延迟 | 224 只比 GhostNet 少约 11% MACs，不一定更快；192 少 40%，但精度降到 ~95.5 |

目标是“**≤50k 参数下 Pareto 最优、与 20–100 倍大的模型统计上不可区分**”，不是“所有指标都第一”。

## 8. 论文 claim 边界

可以写：

- 在 ≤50k 参数（小于所有对比模型）的预算下，本模型在五分类上与大 20–100 倍的模型统计上不可区分，并优于 GhostNet 基线；
- 在 [设备] + [runtime] + [精度] 下，它是 ≤60k 参数模型中延迟最低的；
- 消融表明动态/自适应加权并不优于均匀融合，简化后的模型更稳定、更适合部署。

不要写：

- “比所有对比模型都准/都快/都小”——五分类 GoogLeNet 99.20，PCOS 差异在噪声内，同 runtime 下 ResNet18/MobileNetV3 的延迟也很强；
- “跨数据集泛化”——两个数据集独立训练、独立测试；
- “患者级独立”——没有患者/检查 ID，不能声称患者级划分；
- “临床诊断可靠”——Grad-CAM 只是定性分析，没有专家 ROI。

## 9. 已知风险

- **宽度缩放的精度未知**：w=0.875/0.75 还没有完整 3-seed 结果；seed42 的 192/50 实测只有 test 95.50，说明 192 分辨率会明显伤到 `complex_cyst/simple_cyst`。Lite 配置已把默认 epoch 调到 100（cosine）；下一步先验证 224 输入，再决定是否继续压宽度。
- **PCOS 数据问题**：跨类别近重复/反标签样本会限制精度上限；不清理数据，PCOS 很难做出可信的改进。
- **蒸馏依赖教师**：教师 checkpoint 必须与当前类别数一致；路径和结构从 checkpoint 自动读取，但如果教师配置缺少新字段，会走默认值。
- **INT8 静态量化未实现**：`benchmark_deployment.py` 目前只做 weights-only 动态量化；Conv 的 INT8 需要目标设备上的静态 QDQ/QAT。
