# 实验方案与运行命令

## 1. 实验矩阵

### 1.1 CSLF 消融（两个数据集分别执行）

| 编号 | CSLF | 融合权重 | 对齐 | 目的 |
| --- | --- | --- | --- | --- |
| A0_ghostnet | × | — | — | GhostNet 基线 |
| A2_cslf_dynamic | ✓ | dynamic | upsample | CSLF 默认（精度点） |
| A2_cslf_uniform | ✓ | uniform | upsample | 去掉自适应门控，隔离 weighting |
| A2_cslf_downsample | ✓ | uniform | downsample | 边缘对齐，隔离 align |

配置：`configs/experiments/ablation_pcos.yaml`、`configs/experiments/ablation_ovarian5.yaml`。默认 seeds `[42, 43, 44]`，统一 224 输入、100 epochs。

### 1.2 轻量化基线对比

| 网络 | 注册名 | 说明 |
| --- | --- | --- |
| GhostNet | `ghostnet` | 原始基线 |
| Ova-GhostNet | `ova_ghostnet` | 改进模型 |
| ResNet18 | `resnet18` | 经典 CNN |
| MobileNetV2 | `mobilenet_v2` | 轻量 CNN |
| MobileNetV3-Small | `mobilenet_v3_small` | 移动端 |
| ShuffleNetV2 | `shufflenet_v2_x1_0` | 高效通道结构 |
| EfficientNet-B0 | `efficientnet_b0` | 效率/精度平衡 |
| GoogLeNet | `googlenet` | 可选 |
| DenseNet121 | `densenet121` | 可选 |
| ViT-B/16 | `vit_base_patch16_224` | 可选（需 timm） |
| GhostNetV2 | `ghostnetv2_100` | 可选（需 timm） |

所有模型使用同一数据划分、同一优化器/epoch/输入尺寸，只替换模型主体；预训练默认关闭（`model.pretrained: false`），以保证从零训练的可比性。

### 1.3 Lite 部署模型（Route 2）

现有证据中 CSLF 是唯一方向不降的模块；AR-Ghost 和 AR 动态加权已从代码/配置中删除。部署模型采用：

```
Lite = GhostNet(width_mult) + CSLF(dim, weighting, align)
```

- `configs/experiments/lite_*.yaml`：w=0.875、224 输入，精度点（≈50k 参数）；
- `configs/experiments/lite_edge_*.yaml`：w=0.75、224 输入、uniform/downsample，边缘点（≈41k 参数）；
- 可选蒸馏：`train.distill.enabled=true`，教师从 checkpoint 自动读取。

完整依据、目标指标和部署检查清单见 [lite.md](lite.md)。

## 2. 推荐执行顺序

### 第一步：数据

```bash
python -m scripts.prepare_dataset --dataset all
python -m scripts.analyze_dataset --dataset all
```

### 第二步：主实验（每个数据集 × 每个模型 × 3 seeds）

```bash
# Dataset A
python -m scripts.train --config configs/experiments/ghostnet_pcos.yaml --seed 42
python -m scripts.train --config configs/experiments/ova_ghostnet_pcos.yaml --seed 42

# Dataset B
python -m scripts.train --config configs/experiments/ghostnet_ovarian5.yaml --seed 42
python -m scripts.train --config configs/experiments/ova_ghostnet_ovarian5.yaml --seed 42
```

多 seed（bash）：

```bash
for s in 42 43 44; do
  python -m scripts.train --config configs/experiments/ova_ghostnet_pcos.yaml --seed $s
  python -m scripts.train --config configs/experiments/ova_ghostnet_ovarian5.yaml --seed $s
done
```

### 第三步：消融

```bash
python -m scripts.ablation --config configs/experiments/ablation_pcos.yaml
python -m scripts.ablation --config configs/experiments/ablation_ovarian5.yaml
```

已完成的 run 默认跳过；需要重跑时加 `--overwrite`，断点续训加 `--resume`。

### 第四步：基线对比模型

以 Dataset B、seed 42 为例：

```bash
for m in resnet18 mobilenet_v2 mobilenet_v3_small shufflenet_v2_x1_0 efficientnet_b0; do
  python -m scripts.train \
    --config configs/experiments/ghostnet_ovarian5.yaml \
    --set model.name=$m \
    --run-name baselines/$m/seed42 \
    --seed 42
done
```

Dataset A 将配置替换为 `ghostnet_pcos.yaml` 即可。注意：如果使用预训练权重，需在论文中明确说明，并对所有对比模型统一设置。

### 第五步：汇总与可视化

```bash
python -m scripts.aggregate_results --dataset pcos
python -m scripts.aggregate_results --dataset ovarian5
```

生成 `outputs/tables/aggregate_*.{csv,md,tex}` 和均值±标准差图。

### 第六步：效率与性能—复杂度权衡

```bash
python -m scripts.benchmark_efficiency --dataset ovarian5 --batch-sizes 1 32 --device cpu cuda
python -m scripts.plot_tradeoff \
  --efficiency outputs/tables/efficiency_ovarian5.csv \
  --metrics outputs/tables/aggregate_ovarian5.csv \
  --x parameters_m --y macro_f1_mean
```

若无 GPU，去掉 `cuda`；CPU 延迟测量受线程数影响，论文中需注明硬件与线程设置。

`aggregate_results` 会输出 `input_size_max / width_mult_max / use_cslf_max / cslf_*_max` 等架构字段；`plot_tradeoff` 按“参数 + 输入尺寸 + 宽度 + CSLF 配置”匹配 efficiency 和 metrics，而不是只按 `model` 名，避免多个 Lite 变体产生笛卡尔积。

### 第七步：可解释性与鲁棒性

Grad-CAM（同时对比原始 GhostNet）。旧的 AR checkpoint 不能加载到新代码，需先用当前配置重新训练：

```bash
python -m scripts.gradcam \
  --checkpoint outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt \
  --baseline-checkpoint outputs/runs/ovarian5/ghostnet_ovarian5/seed42/checkpoints/best.pt \
  --num-per-class 3
```

鲁棒性：

```bash
python -m scripts.evaluate_robustness \
  --checkpoint outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt
```

### 第八步：Lite 与部署

```bash
# 精度点：w=0.875、224 输入（≈50k 参数）
python -m scripts.train --config configs/experiments/lite_ovarian5.yaml --seed 42

# 边缘点：w=0.75、224、uniform/downsample（≈41k 参数），可加蒸馏
python -m scripts.train \
  --config configs/experiments/lite_edge_ovarian5.yaml \
  --set train.distill.enabled=true \
  --set train.distill.teacher_checkpoint=outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt \
  --seed 42

# 效率与部署
python -m scripts.benchmark_efficiency \
  --dataset ovarian5 --config configs/experiments/lite_edge_ovarian5.yaml \
  --batch-sizes 1 32 --device cpu cuda
python -m scripts.benchmark_deployment \
  --config configs/experiments/lite_edge_ovarian5.yaml \
  --checkpoint outputs/runs/ovarian5/lite_edge_ovarian5/seed42/checkpoints/best.pt \
  --provider cpu --int8
```

详见 [lite.md](lite.md)。

## 3. 统计与报告规范

- 每个配置至少 3 个 seed；报告 **mean ± std**，不要只报最好 seed。
- 模型选择只看验证集；测试集最后评估一次。
- 五分类报告：macro-F1、balanced accuracy、每类 P/R/F1、混淆矩阵、macro-AUROC；不要只报 accuracy。
- 消融结论必须分别由 A2_cslf_dynamic vs A0（CSLF 贡献）、A2_cslf_uniform vs A2_cslf_dynamic（weighting）、A2_cslf_downsample vs A2_cslf_uniform（align）支撑。
- 效率结论必须绑定硬件、runtime、精度、batch size、输入尺寸、计时方法；fvcore 的 `flops` 按 MAC 计数，`macs_g` 已按此修正，不要和 2×FLOPs 口径混用。
- 部署结论必须在同一设备、同一 runtime、同一精度下对比所有模型，并报告端到端延迟（含预处理）。
- 两个数据集是独立任务，不能表述为跨数据集泛化或多任务联合学习。
- 若做 Grad-CAM 定量评价，需要专家 ROI；没有 ROI 时只做定性分析，不要编造定位精度。

## 4. 论文工作路线（对应说明.txt）

1. 复现原始 GhostNet 基线（A0）。
2. 实现 CSLF，验证 Stage3+Stage5 融合。
3. 完整 CSLF 消融（A0 / dynamic / uniform / downsample），两个数据集 × 多 seed。
4. 轻量对比、鲁棒性、Grad-CAM、实际推理速度。
5. 论文撰写：医学动机 → 模块机制 → 性能/复杂度权衡 → 可复现性。

可选的 ECA 对照属于额外消融，不是本项目的核心创新模块；当前代码未内置 ECA，以免与两个主模块混淆。若需要，可在 Stage5 后接入 ECA 并作为独立配置实现。

## 5. 可复现性清单

- [ ] 固定数据划分：`manifest.csv` + `summary.json` 随实验保存。
- [ ] 固定 seeds：配置或 `--seed`。
- [ ] 记录实际配置：每个 run 的 `config.yaml`。
- [ ] 记录环境：Python/PyTorch/CUDA 版本、GPU 型号。
- [ ] 需要严格确定性时：`--set train.deterministic=true --set train.amp=false`。
- [ ] 论文中说明近重复去重与划分方式，以及是否存在患者级划分。
