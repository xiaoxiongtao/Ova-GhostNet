# 指标与实验产物说明

所有结果都写入 `outputs/`，训练脚本不会修改数据集。一次运行（run）对应一个完整目录。

## 1. 运行目录结构

```text
outputs/runs/<dataset>/<run_name>/
├── config.yaml                 # 实际生效的完整配置（含 CLI 覆盖）
├── train.log                   # 训练日志
├── history.jsonl               # 每个 epoch 一行，崩溃安全
├── history.csv                 # 汇总后的逐 epoch 指标
├── training_curves.png         # loss / accuracy / macro-F1 曲线
├── branch_weights.png          # 启用 AR-Ghost/CSLF 时生成：分支权重与融合权重
├── checkpoints/
│   ├── best.pt                 # 按 monitor 指标选择
│   └── last.pt                 # 最近一个 epoch，用于断点续训
├── eval/
│   ├── val/                    # 验证集完整评估
│   │   ├── metrics.json
│   │   ├── classification_report.csv
│   │   ├── confusion_matrix.csv / .png / _normalized.png
│   │   ├── roc_curves.png
│   │   ├── pr_curves.png
│   │   ├── class_metrics.png
│   │   └── predictions.csv
│   └── test/                   # 测试集完整评估（同结构）
├── gradcam/                    # 运行 scripts.gradcam 后生成
├── robustness/                 # 运行 scripts.evaluate_robustness 后生成
└── metrics.json                # 本次运行的汇总（run + best + val/test metrics）
```

## 2. 分类指标（val/test 的 `metrics.json`）

| 指标 | 说明 |
| --- | --- |
| `accuracy` | 总体准确率 |
| `balanced_accuracy` | 各类召回率的宏平均，适合类别不平衡 |
| `macro_precision` / `macro_recall` / `macro_f1` | 各类别等权平均 |
| `weighted_precision` / `weighted_recall` / `weighted_f1` | 按样本数加权 |
| `cohen_kappa` | 随机一致性校正后的 agreement |
| `mcc` | Matthews 相关系数，二分类/多分类均可用 |
| `log_loss` | 概率预测的交叉熵 |
| `ece` | 期望校准误差（15 bins，top-label） |
| `roc_auc_macro` | 每类 one-vs-rest AUROC 的宏平均 |
| `pr_auc_macro` | 每类 one-vs-rest AUPRC 的宏平均（AP） |
| `top5_accuracy` | 仅当类别数 > 5 时输出 |
| `per_class.*` | 每类 precision/recall/F1/support/AUROC/AUPRC |
| `confusion_matrix` | 原始计数矩阵（行=真实，列=预测） |

二分类时，AUROC 的宏平均等价于正类（索引 1）的 AUC；`predictions.csv` 中保留各类概率，便于后续做阈值分析。

## 3. 逐 epoch 指标（`history.csv`）

主要字段：

- `epoch`, `lr`
- `train_*` / `val_*`：上述指标的逐 epoch 版本（含每类 F1：`val_f1_<class>`）
- `train_grad_norm`：梯度范数（裁剪前）
- `train_throughput_images_per_s`, `val_throughput_images_per_s`
- `gpu_peak_mb`：该 epoch 的 GPU 峰值显存
- `ar_<stage>_block<i>_alpha1..3`：AR-Ghost 三个分支的平均权重（验证集）
- `cslf_fusion_beta_shallow`, `cslf_fusion_beta_deep`：CSLF 两路融合权重（验证集）

这些列可直接用于论文中的“动态权重随训练变化”图，也便于检查权重是否坍缩到单一分支。

## 4. 汇总表（`outputs/tables/`）

`scripts.aggregate_results` 会扫描 `outputs/runs/<dataset>` 下的所有 `metrics.json`，按运行组（run_name 去掉 `seedN`）聚合多个 seed：

- `<prefix>.csv`：完整 mean/std/count，适合继续分析
- `<prefix>.md`：Markdown 表格，可直接贴到报告
- `<prefix>.tex`：LaTeX 表格
- `outputs/figures/<prefix>_<metric>.png`：均值 ± 标准差条形图

## 5. 效率指标（`outputs/tables/efficiency_<dataset>.csv`）

| 字段 | 说明 |
| --- | --- |
| `parameters`, `parameters_m` | 可训练参数总量 |
| `flops`, `flops_g` | 单张前向 FLOPs（fvcore；缺失时 thop × 2） |
| `macs_g` | 约等于 FLOPs/2，注明为近似值 |
| `model_size_mb` | `state_dict` 序列化大小 |
| `latency_ms_per_image`, `latency_ms_std` | 指定设备/批量下每张图推理延迟 |
| `throughput_images_per_s` | 吞吐 |
| `peak_memory_mb` | GPU 峰值显存（CPU 为 NaN） |

**统计口径**：论文中必须写明设备、batch size、输入尺寸、预热次数、重复次数、FLOPs 工具及其定义。本项目默认 fvcore 口径，`macs_g` 仅作近似换算，不应与不同工具的数值直接比较。

## 6. 鲁棒性实验

`scripts.evaluate_robustness` 在测试集上施加 5 类扰动（高斯噪声、高斯模糊、亮度、对比度、JPEG 压缩）× 3 个严重程度，并保留 clean（severity=0）作为参照：

- `robustness/<split>.csv`
- `robustness/<split>.png`（macro-F1、accuracy 随 severity 变化）
- `robustness/<corruption>/severity_<n>.json`

## 7. 选择与报告原则

- 模型选择只依据验证集 `macro_f1`（可配置），测试集只在最后评估一次。
- 多 seed 结果统一报告 mean ± std；不要只挑最好的 seed。
- 五分类不能只看 accuracy，应同时报告 macro-F1、balanced accuracy、每类 P/R/F1、混淆矩阵与 macro-AUROC。
- 若类别极不平衡，可在 `train.class_weights: balanced` 与 `train.sampler: weighted` 之间二选一，不建议同时开启。
