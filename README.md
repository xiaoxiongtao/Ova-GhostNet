# Ova-GhostNet

**An Adaptive Multi-scale Ghost Network for Lightweight Ovarian Ultrasound Classification**

基于 GhostNet 的轻量化卵巢超声分类项目：在保留 Ghost 特征生成与整体轻量化结构的前提下，引入两个有明确分工的结构模块，并在两个独立数据集上进行可复现实验。

> **重要**：Dataset A（PCOS 二分类）与 Dataset B（五分类）分别训练、分别测试。本项目**不**做跨数据集迁移、联合训练或多任务学习；两套标签不能合并。

---

## 1. 方法概览

| 模块 | 解决的问题 | 核心机制 |
| --- | --- | --- |
| **AR-Ghost** | 单阶段内固定感受野难以覆盖卵泡边缘、局部纹理与较大组织结构 | Ghost 扩展 → 通道三分 → 3×3 / 5×5 / 空洞 3×3 并行深度卷积 → 输入自适应分支权重 → 通道重排 → Ghost 投影 |
| **CSLF** | 只依赖 Stage5 导致浅层细节利用不足 | Stage3/Stage5 1×1 投影到 24 维 → 尺度对齐 → 输入自适应加权融合 → 深度可分离卷积整合 |

- AR-Ghost 替换 Stage3 的第二个 bottleneck 与 Stage4 的 bottleneck，Stage5 保持原结构。
- CSLF 融合 Stage3（细节）与 Stage5（语义），融合特征经 GAP + FC 分类。
- 两个模块可独立开关，直接对应消融 A0–A5。
- 全部关闭时与原始紧凑 GhostNet 参数结构一致，保证公平基线。

详细结构与公式见 [docs/architecture.md](docs/architecture.md)。

---

## 2. 项目结构

```text
Ova-GhostNet/
├── configs/
│   ├── defaults.yaml                  # 默认超参数与数据管线
│   ├── datasets/
│   │   ├── pcos.yaml                  # Dataset A（2 类）
│   │   └── ovarian5.yaml              # Dataset B（5 类）
│   └── experiments/
│       ├── ghostnet_pcos.yaml
│       ├── ghostnet_ovarian5.yaml
│       ├── ova_ghostnet_pcos.yaml
│       ├── ova_ghostnet_ovarian5.yaml
│       ├── ablation_pcos.yaml
│       └── ablation_ovarian5.yaml
├── ovaghostnet/
│   ├── models/
│   │   ├── ghostnet.py                # GhostModule / GhostBottleneck / 基线
│   │   ├── ar_ghost.py                # AR-Ghost 模块
│   │   ├── cslf.py                    # CSLF 模块
│   │   ├── ova_ghostnet.py            # 完整模型与开关
│   │   └── registry.py                # 模型工厂（含 ResNet/MobileNet/...）
│   ├── data/
│   │   ├── dedup.py                   # MD5 + pHash 近重复检测
│   │   ├── prepare.py                 # 防泄漏分层划分与物理落盘
│   │   ├── preprocessing.py           # CLAHE + Gaussian + 数据增强
│   │   ├── datasets.py                # DataLoader / 类别权重
│   │   └── corruptions.py             # 鲁棒性扰动
│   ├── engine/
│   │   ├── metrics.py                 # 完整分类指标
│   │   ├── losses.py                  # 加权 CE / label smoothing
│   │   ├── trainer.py                 # AMP、warmup+cosine、早停、断点续训
│   │   ├── evaluator.py               # 评估、混淆矩阵、ROC/PR、逐样本预测
│   │   ├── efficiency.py              # Params / FLOPs / Latency / Memory
│   │   ├── runner.py                  # 训练→评估→汇总
│   │   └── aggregation.py             # 多 seed 均值±标准差
│   ├── viz/
│   │   ├── plots.py                   # 论文风格图表
│   │   └── gradcam.py                 # Grad-CAM 与多面板对比
│   └── utils/                         # config / logging / seed / reporting
├── scripts/                           # 命令行入口（见下表）
├── tests/
├── docs/
│   ├── data.md
│   ├── architecture.md
│   ├── metrics.md
│   └── experiments.md
├── datasets/                          # 原始与处理后数据（不纳入版本控制）
└── outputs/                           # 训练产物（不纳入版本控制）
```

### 脚本一览

| 脚本 | 用途 |
| --- | --- |
| `scripts.prepare_dataset` | 去重、防泄漏划分、生成 `train/val/test` 与 manifest |
| `scripts.analyze_dataset` | 类别分布、分辨率、清晰度、重复统计与图 |
| `scripts.train` | 训练单个配置并自动评估 val/test |
| `scripts.evaluate` | 从 checkpoint 重新评估 |
| `scripts.ablation` | 批量运行 A0–A5 × 多 seed 并汇总 |
| `scripts.aggregate_results` | 多 seed 结果聚合为 CSV/Markdown/LaTeX |
| `scripts.benchmark_efficiency` | 参数量、FLOPs、延迟、显存、模型大小 |
| `scripts.plot_tradeoff` | 性能—复杂度权衡图 |
| `scripts.gradcam` | Grad-CAM，可同时对比 GhostNet 与 Ova-GhostNet |
| `scripts.evaluate_robustness` | 噪声/模糊/亮度/对比度/JPEG 鲁棒性 |
| `scripts.architecture_table` | 逐层输出尺寸与参数量表 |
| `scripts.plot_preprocessing` | 原始 → CLAHE → 平滑 三联图 |

---

## 3. 安装

推荐 Python 3.10+。

```bash
conda create -n ovaghost python=3.10 -y
conda activate ovaghost
pip install -r requirements.txt
```

或使用 venv：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install -r requirements.txt
```

可选：`pip install -e .` 安装为本包；不安装也可以从项目根目录用 `python -m scripts.*` 运行。

---

## 4. 数据准备

原始布局：

```text
datasets/PCOS/{infected,noninfected}/*.jpg
datasets/Ovarian_US/{complex_cyst,dominant_follicle,healthy,poly_cyst,simple_cyst}/*.jpg
```

一条命令完成去重、划分与落盘：

```bash
python -m scripts.prepare_dataset --dataset all
```

- 默认 70/15/15（train/val/test），seed=42。
- MD5 精确去重 + pHash 近重复聚类；同一近重复簇只进入一个 split。
- 生成 `datasets/processed/<dataset>/{train,val,test}`、`manifest.csv`、`summary.json`。
- 已存在的 processed 目录会跳过（`--overwrite` 重建）。
- 先看统计而不写文件：`--dry-run`。
- 想节省磁盘：`--copy-mode hardlink`。

本仓库数据实测（seed=42）：

| 数据集 | 原始数量 | MD5 去重后 | train / val / test |
| --- | ---: | ---: | --- |
| PCOS（2 类） | 11,784 | 3,996 | 2,796 / 600 / 600 |
| Ovarian_US（5 类） | 6,876 | 2,284 | 1,597 / 342 / 345 |

> PCOS 去重后恰好 3,996 张，与原始研究的清洗结果一致。类别不平衡（infected 多于 noninfected）由默认的 balanced class weights 处理。

数据统计与质量图：

```bash
python -m scripts.analyze_dataset --dataset all
```

详见 [docs/data.md](docs/data.md)。

---

## 5. 快速开始

### 5.1 训练主模型

```bash
# Dataset A：原始基线 / 完整模型
python -m scripts.train --config configs/experiments/ghostnet_pcos.yaml
python -m scripts.train --config configs/experiments/ova_ghostnet_pcos.yaml

# Dataset B：原始基线 / 完整模型
python -m scripts.train --config configs/experiments/ghostnet_ovarian5.yaml
python -m scripts.train --config configs/experiments/ova_ghostnet_ovarian5.yaml
```

输出目录：`outputs/runs/<dataset>/<experiment>/seed<seed>/`。

### 5.2 多 seed（论文报告建议 ≥3）

Bash：

```bash
for s in 42 43 44; do
  python -m scripts.train --config configs/experiments/ova_ghostnet_pcos.yaml --seed $s
  python -m scripts.train --config configs/experiments/ova_ghostnet_ovarian5.yaml --seed $s
done
```

PowerShell：

```powershell
foreach ($s in 42,43,44) {
  python -m scripts.train --config configs/experiments/ova_ghostnet_pcos.yaml --seed $s
  python -m scripts.train --config configs/experiments/ova_ghostnet_ovarian5.yaml --seed $s
}
```

### 5.3 消融 A0–A5

```bash
python -m scripts.ablation --config configs/experiments/ablation_pcos.yaml
python -m scripts.ablation --config configs/experiments/ablation_ovarian5.yaml
```

默认读取配置中的 seeds（42/43/44）；已完成 run 会跳过。重跑加 `--overwrite`，断点续训加 `--resume`，只跑部分变体用 `--variants A0_ghostnet A3_full`。

### 5.4 轻量化基线对比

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

Dataset A 把配置换成 `ghostnet_pcos.yaml`。可选模型：`googlenet`、`densenet121`、`vit_base_patch16_224`（需 timm）、`ghostnetv2_100`（需 timm）。

预训练默认关闭。若开启 `--set model.pretrained=true`，需对所有对比模型统一处理并在论文中说明。

### 5.5 结果聚合

```bash
python -m scripts.aggregate_results --dataset pcos
python -m scripts.aggregate_results --dataset ovarian5
```

生成 `outputs/tables/aggregate_<dataset>.{csv,md,tex}` 与均值±标准差图。

### 5.6 效率与权衡图

```bash
python -m scripts.benchmark_efficiency \
  --dataset ovarian5 --batch-sizes 1 32 --device cpu cuda

python -m scripts.plot_tradeoff \
  --efficiency outputs/tables/efficiency_ovarian5.csv \
  --metrics outputs/tables/aggregate_ovarian5.csv \
  --x parameters_m --y macro_f1_mean
```

`--device` 可只写 `cpu`。FLOPs 默认用 fvcore；`macs_g` 为近似换算，论文中不要混用工具口径。

### 5.7 可解释性

```bash
python -m scripts.gradcam \
  --checkpoint outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt \
  --baseline-checkpoint outputs/runs/ovarian5/ghostnet_ovarian5/seed42/checkpoints/best.pt \
  --num-per-class 3
```

生成 `Input / GhostNet CAM / Ova-GhostNet CAM / Contour` 多面板对比图与 `manifest.csv`。没有专家 ROI 时只做定性分析。

### 5.8 鲁棒性

```bash
python -m scripts.evaluate_robustness \
  --checkpoint outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt
```

输出 5 类扰动 × 3 个 severity 的指标 CSV 与曲线图。

### 5.9 其他

```bash
# 重新评估某个 checkpoint
python -m scripts.evaluate \
  --checkpoint outputs/runs/pcos/ova_ghostnet_pcos/seed42/checkpoints/best.pt \
  --split test

# 结构表（逐层输出尺寸与参数量）
python -m scripts.architecture_table --model ova_ghostnet --dataset ovarian5

# 预处理三联图
python -m scripts.plot_preprocessing --dataset ovarian5
```

---

## 6. 配置与覆盖

配置优先级：`configs/defaults.yaml` < `configs/datasets/*.yaml` < `configs/experiments/*.yaml` < 命令行 `--set`。

```bash
# 快速试跑
python -m scripts.train \
  --config configs/experiments/ova_ghostnet_ovarian5.yaml \
  --set train.epochs=5 --set data.num_workers=0

# 只保留 CSLF
python -m scripts.train \
  --config configs/experiments/ova_ghostnet_ovarian5.yaml \
  --set model.use_ar=false \
  --run-name ablations/only_cslf/seed42

# 修改 AR 插入位置
python -m scripts.train \
  --config configs/experiments/ova_ghostnet_ovarian5.yaml \
  --set model.ar_blocks=[[3,0],[3,1],[4,0]]
```

关键开关：

| 配置 | 可选值 | 含义 |
| --- | --- | --- |
| `model.name` | `ova_ghostnet` / `ghostnet` / 基线名 | 模型 |
| `model.use_ar` | true / false | 是否启用 AR-Ghost |
| `model.ar_weighting` | dynamic / static / uniform | 分支权重机制 |
| `model.ar_blocks` | `[[stage, block], ...]` | 插入位置（stage 从 1 开始） |
| `model.use_cslf` | true / false | 是否启用 CSLF |
| `model.cslf_dim` | int | 融合维度 D |
| `train.monitor` | macro_f1 / accuracy / balanced_accuracy / roc_auc_macro / loss | 选择 best checkpoint 的指标 |
| `train.class_weights` | balanced / null | 类别加权 |
| `train.amp` | true / false | 混合精度 |
| `train.deterministic` | true / false | 严格确定性 |

---

## 7. 指标与产物

每个 run 自动保存：

- `config.yaml`、`train.log`
- `history.csv` / `history.jsonl`：逐 epoch 的 loss、accuracy、balanced accuracy、macro P/R/F1、weighted F1、AUROC、AUPRC、kappa、MCC、log loss、ECE、学习率、梯度范数、吞吐、GPU 峰值显存
- `training_curves.png`；启用 AR-Ghost/CSLF 时另有 `branch_weights.png`（AR 三分支权重 + CSLF 两路权重）
- `checkpoints/best.pt`、`last.pt`（含优化器、调度器、配置、类别名）
- `eval/{val,test}/`：`metrics.json`、分类报告、混淆矩阵（原始/归一化）、ROC、PR、每类指标图、逐样本预测概率
- `metrics.json`：本次 run 的汇总（便于聚合脚本扫描）

完整字段说明见 [docs/metrics.md](docs/metrics.md)。

---

## 8. 可复现性

- 数据划分由 `manifest.csv` 与 `summary.json` 固定；同一 seed 重复运行应得到相同划分。
- 所有 run 保存实际生效的完整配置。
- 模型选择只看验证集；测试集最后评估。
- 严格确定性（会变慢）：
  ```bash
  python -m scripts.train --config ... \
    --set train.deterministic=true --set train.amp=false --set data.num_workers=0
  ```
- 论文中报告 mean ± std（≥3 seeds），效率指标需注明硬件、batch size、输入尺寸与 FLOPs 工具。

实验矩阵与统计规范见 [docs/experiments.md](docs/experiments.md)。

---

## 9. 测试

```bash
python -m pytest
```

- `tests/test_data_pipeline.py`：合成数据的去重、聚类、划分、配置组合（无需 GPU/PyTorch）。
- `tests/test_models.py`：模型前向、消融开关、分支梯度、基线参数一致性（需要 PyTorch）。

---

## 10. 常见问题

| 问题 | 处理 |
| --- | --- |
| `Prepared dataset not found` | 先运行 `python -m scripts.prepare_dataset --dataset all` |
| 类别顺序报错 | `configs/datasets/*.yaml` 的 `class_names` 必须按字母序（ImageFolder 规则） |
| Windows 下 DataLoader 卡住/报错 | `--set data.num_workers=0` |
| GPU 显存不足 | 降低 `train.batch_size`（如 16），保持 `train.amp=true` |
| CPU 延迟波动大 | 固定线程数（如 `OMP_NUM_THREADS=4`），增加 `--runs`，报告中注明 |
| 五分类只看 accuracy 不够 | 同时看 macro-F1、balanced accuracy、每类 P/R/F1、混淆矩阵、AUROC |
| 是否需要患者级划分 | 有患者/检查 ID 时应在划分前按 ID 聚类；没有时不要声称患者级独立 |

---

## 11. 范围与声明

- 本项目的创新性由 AR-Ghost、CSLF 的结构设计以及 A0–A5 消融、双数据集独立验证、轻量对比与可解释性分析共同支撑；模块名称本身不构成原创性证明。
- `poly_cyst` 是图像类别，不等同于临床 PCOS 诊断。
- 两个数据集分别训练与测试，不能表述为跨数据集泛化。
- Grad-CAM 仅为定性可解释性分析；没有专家 ROI 时不报告定位精度。
- 所有结果应在实际数据上重新训练获得；仓库不附带数据与训练权重。
