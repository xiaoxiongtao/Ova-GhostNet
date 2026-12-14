# 轻量化与边缘部署（Lite 路线）

本文档定义 Route 2：**只保留 CSLF 的轻量模型**。AR-Ghost 和 AR 动态/静态加权已从代码和配置中删除（PCOS 3/3 seed 低于基线，AR 动态加权被 uniform/static 反超）。全仓库统一 **224×224 输入**，不再保留 192 输入分支。

> 注意：下面有些数字来自旧工作簿（不同 split/复用 run），只能作为参考；最终论文表格必须用当前 `outputs/runs` 下同一划分、同一 100-epoch 预算、3–5 seeds 的结果重新生成。

## 1. 为什么是 CSLF-only

现有证据（5 类 Macro-F1，旧工作簿 3 seeds；PCOS 为 2026-12-14 fresh 3 seeds）：

| 变体 | 结构 | 五分类 | PCOS |
| --- | --- | ---: | ---: |
| A0 | GhostNet 基线 | 95.68 | 97.78 ± 0.72 |
| A2 | 仅 CSLF | **97.80** | 97.85 ± 0.79 |

结论：

- CSLF 是唯一方向不降的模块：PCOS 上 A2 与 A0 基本持平；五分类旧数据 +2.1pp。
- AR-Ghost 在 PCOS 上 3/3 seed 低于基线，seed43 崩到 92.45；不应写进方法创新点。
- AR 动态加权在 PCOS 上低于 uniform/static；AR 相关代码已删除。
- **CSLF 的 weighting/align 还没有单独消融**；在 A2_cslf_dynamic / A2_cslf_uniform / A2_cslf_downsample 三组结果出来之前，不要写“uniform 一定更好”。

## 2. 模型定义

```
Ova-GhostNet-Lite = GhostNet(width_mult) + CSLF(dim, weighting, align)
```

关键开关（`configs/defaults.yaml`）：

| 配置 | 值 | 作用 |
| --- | --- | --- |
| `model.use_cslf` | `true` | 保留跨阶段融合 |
| `model.width_mult` | `0.875` / `0.75` | 全网络通道缩放（8 的倍数对齐） |
| `model.cslf_dim` | `24` / `16` | 融合维度 |
| `model.cslf_weighting` | `dynamic` / `static` / `uniform` | 融合权重 |
| `model.cslf_align` | `upsample` / `downsample` | 28×28 精度融合 / 14×14 边缘融合 |
| `data.input_size` | `224` | 全仓库统一 |

`lite_*.yaml` 保留已验证的 CSLF dynamic/upsample（w=0.875，224，seed42 test 96.70）；`lite_edge_*.yaml` 使用 uniform/downsample + w=0.75（约 41k 参数），需要重新训练验证。

## 3. 参数量与计算量（统一 224，5 类）

| 变体 | 参数量 | 相对 GhostNet | GMACs @224 | 相对 GhostNet |
| --- | ---: | ---: | ---: | ---: |
| GhostNet 基线 | 57,957 | — | 0.0517 | 1.00× |
| A2 完整宽度（CSLF） | 62,155 | +7.2% | 0.0535 | 1.03× |
| Lite w=0.875 | 49,955 | −13.8% | 0.0459 | 0.89× |
| Lite-edge w=0.75 | 40,781 | −29.6% | 0.0419 | 0.81× |

PCOS（2 类）的参数量分别约为 57,714 / 62,080 / 49,880 / 40,730。

> 计数口径：表中的 GMACs 按 MAC 计数（torch FlopCounter 的 FLOPs ÷ 2）。fvcore 的 `flops` 也按 MAC 计数；不要把它和 2×FLOPs 口径混用。

## 4. 当前验证到的点位

| 点位 | 参数 | test Macro-F1 | 说明 |
| --- | ---: | ---: | --- |
| Lite w=0.875 / 224 / 100ep | 49,955 | **0.9670** | seed42，best epoch 31，early stop 46 |
| Lite w=0.9375 / 224 / 100ep | 55,519 | 0.9611 | 加宽反而更低；val 0.9852，test 掉 2.4pp |
| Lite w=0.875 / 192 / 50ep（历史） | 49,955 | 0.9550 | 192 明显伤 precision；已不再使用 |
| GhostNet 基线 seed42 | 57,957 | 0.9447（旧 0.9548） | 同一 split，50ep |
| A2 完整 seed42 | 62,155 | 0.9730（旧 3-seed 0.9780） | 旧数字，需 fresh 复现 |

注意事项：

- Lite 96.70 是 **100 epochs**；基线 fresh 是 **50 epochs**。两者不能直接比较，必须统一到 100 epochs 重跑。
- `w=0.9375` 参数更多、val 更高、test 反而更低，说明容量不是当前瓶颈；不要继续加宽。
- 边缘点 40,781 / 0.0419 GMACs 还没有训练结果，必须补 fresh 3 seeds。

## 5. 实验顺序

### 第 1 步：统一预算的主表（5 类为主，PCOS 辅助）

```bash
# 同一 224 输入、100 epochs、seeds 42/43/44
python -m scripts.train --config configs/experiments/ghostnet_ovarian5.yaml --seed 42
python -m scripts.train --config configs/experiments/ova_ghostnet_ovarian5.yaml --seed 42
python -m scripts.train --config configs/experiments/lite_ovarian5.yaml --seed 42
# 其余 seed 同理；PCOS 用 *_pcos.yaml
```

- 第一步先跑 **A0 vs A2 vs Lite**：这决定 CSLF 能不能作为核心创新。
- 如果 5 类 A2−A0 的 3-seed 差落在 ±1pp 内，论文应改为“Pareto/部署”故事，不要硬写“CSLF 提精度”。

### 第 2 步：CSLF 消融

```bash
python -m scripts.ablation --config configs/experiments/ablation_ovarian5.yaml
python -m scripts.ablation --config configs/experiments/ablation_pcos.yaml
```

变体：A0_ghostnet / A2_cslf_dynamic / A2_cslf_uniform / A2_cslf_downsample。分别回答：

- CSLF 是否有效（A2_dynamic vs A0）；
- dynamic 门控是否必要（A2_uniform vs A2_dynamic）；
- downsample 对齐是否损失精度（A2_downsample vs A2_uniform）。

### 第 3 步：边缘点 + 蒸馏

```bash
python -m scripts.train \
  --config configs/experiments/lite_edge_ovarian5.yaml \
  --set train.distill.enabled=true \
  --set train.distill.teacher_checkpoint=outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt \
  --set train.distill.temperature=4.0 \
  --set train.distill.alpha=0.5 \
  --seed 42
```

- 教师必须和当前新模型兼容（旧 A3/AR checkpoint 不能加载到新代码）。
- 教师/学生的输入尺寸现在统一 224；如果以后改输入，需要把学生输入 resize 到教师输入后再算 KD。
- 蒸馏是工程手段，不要写成新的模块创新。

## 6. 效率与部署测量

```bash
# PyTorch eager：params / GMACs / 延迟 / 体积
python -m scripts.benchmark_efficiency \
  --dataset ovarian5 \
  --config configs/experiments/lite_edge_ovarian5.yaml \
  --batch-sizes 1 32 --device cpu cuda

# ONNX Runtime：部署口径延迟 + 可选 weights-only INT8
python -m scripts.benchmark_deployment \
  --config configs/experiments/lite_edge_ovarian5.yaml \
  --checkpoint outputs/runs/ovarian5/lite_edge_ovarian5/seed42/checkpoints/best.pt \
  --provider cpu --int8 --runs 100
```

注意：

- 必须先安装 `fvcore`、`onnx`、`onnxruntime`；当前环境默认没有，`outputs/tables/` 是空的。
- 仓库在 `ovaghostnet/__init__.py` 里把 OMP/OpenBLAS/MKL 线程数默认限成 1（避免 Windows 上 DataLoader worker OOM）。**做 CPU 延迟 benchmark 时必须显式设置并记录线程数**，否则测到的是单线程延迟，不能代表边缘设备。
- ONNX Runtime 的 `quantize_dynamic` 只量化权重，主要加速 MatMul/Gemm；Conv 的 INT8 需要静态 QDQ 或 QAT。论文里要么做静态量化，要么明确写“weights-only INT8”。
- 报告：params、GMACs、模型体积、FP32/FP16/INT8 的 p50/p95、峰值内存、端到端延迟（含 resize/CLAHE）、目标设备与 runtime。

## 7. 目标指标（待实测）

| 指标 | 目标 |
| --- | --- |
| 参数量（五分类） | 49.9k（精度点）/ 40.8k（边缘点），均 < GhostNet 57,957 |
| 计算量 | 0.046 GMACs（224，0.89×）/ 0.042（224 edge，0.81×） |
| 五分类 Macro-F1 | 当前 96.70（w=0.875/224）；目标 ≥97.0（蒸馏/正则） |
| PCOS Macro-F1 | 与基线持平即可（已饱和，受近重复/标签问题限制） |
| 模型体积 | 49.9k FP32 ~0.20 MB / INT8 ~0.05 MB |
| 延迟 | 必须以同 runtime 实测为准；参数量少不等于推理快 |

目标是“**≤50k 参数下 Pareto 最优、与 20–100 倍大的模型统计上不可区分**”，不是“所有指标都第一”。

## 8. 论文 claim 边界

可以写：

- 在 ≤50k 参数（小于所有对比模型）的预算下，本模型在五分类上与大 20–100 倍的模型统计上不可区分，并优于 GhostNet 基线（前提：fresh 3-seed 预算统一后仍成立）；
- 在 [设备] + [runtime] + [精度] 下，它是 ≤60k 参数模型中延迟最低的；
- CSLF 以很小的参数/计算开销（+7.2% 参数、+3% MACs）保留了浅层细节，并在 Lite 宽度下仍保持竞争力；
- 消融表明 AR/动态加权不是必要的，简化后的 CSLF-only 模型更稳定、更适合部署（作为设计准则，不作为“精度提升”）。

不要写：

- “比所有对比模型都准/都快/都小”——五分类 GoogLeNet 99.20，PCOS 差异在噪声内；
- “跨数据集泛化”——两个数据集独立训练、独立测试；
- “患者级独立”——没有患者/检查 ID；
- “临床诊断可靠”——Grad-CAM 只是定性分析。

## 9. 已知风险

- **PCOS 跨类近重复**：当前 split 有 93 对跨 split 的跨类近重复（其中 31 对完全同 pHash，12 对跨 split）。这既是标签噪声也是潜在泄漏；论文必须报告 clean/full 两组，或者重建 group-aware split。
- **宽度缩放的精度未知**：w=0.75/224 还没有 fresh 3-seed；w=0.9375 反而更低，说明不能靠加宽补精度。
- **CSLF weighting/align 未消融**：uniform/downsample 目前只是部署选择，不是已验证的“更好”。
- **蒸馏依赖教师**：旧 AR checkpoint 不能加载到新代码；教师/学生输入尺寸要一致。
- **INT8 静态量化未实现**：`benchmark_deployment.py` 目前只做 weights-only 动态量化。
- **预算不一致**：历史 Lite 是 100 epochs，历史基线是 50 epochs；最终表格必须统一重跑。
