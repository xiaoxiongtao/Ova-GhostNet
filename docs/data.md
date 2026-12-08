# Ova-GhostNet 数据集准备

本项目包含两个**彼此独立**的分类数据集，分别训练、分别测试，不做跨数据集迁移或联合训练。

| 数据集 | 任务 | 原始目录 | 类别 |
| --- | --- | --- | --- |
| Dataset A (`pcos`) | 二分类 | `datasets/PCOS/` | `infected`, `noninfected` |
| Dataset B (`ovarian5`) | 五分类 | `datasets/Ovarian_US/` | `complex_cyst`, `dominant_follicle`, `healthy`, `poly_cyst`, `simple_cyst` |

## 1. 原始数据布局

`ImageFolder` 要求每个类别一个子目录，类别顺序按字母序：

```text
datasets/
├── PCOS/
│   ├── infected/*.jpg
│   └── noninfected/*.jpg
└── Ovarian_US/
    ├── complex_cyst/*.jpg
    ├── dominant_follicle/*.jpg
    ├── healthy/*.jpg
    ├── poly_cyst/*.jpg
    └── simple_cyst/*.jpg
```

`configs/datasets/*.yaml` 中的 `class_names` 必须保持字母序，否则训练时会显式报错，避免标签顺序错位。

## 2. 一键准备

```bash
python -m scripts.prepare_dataset --dataset all
```

产物：

```text
datasets/processed/pcos/
├── train/<class>/*.jpg
├── val/<class>/*.jpg
├── test/<class>/*.jpg
├── manifest.csv
└── summary.json
```

`ovarian5` 同理。支持 `--copy-mode hardlink` 节省磁盘，`--dry-run` 只扫描和打印统计，不写入文件；已存在的 processed 目录默认跳过，`--overwrite` 重建。

本仓库实测（默认 seed=42、pHash 阈值 6）：

| 数据集 | 原始 | MD5 去重后 | train / val / test | 说明 |
| --- | ---: | ---: | --- | --- |
| `pcos` | 11,784 | 3,996 | 2,796 / 600 / 600 | 去重后与原始研究的 3,996 张一致；存在一个 304 张的近重复簇 |
| `ovarian5` | 6,876 | 2,284 | 1,597 / 342 / 345 | 最大近重复簇 15 张 |

PCOS 的 pHash 近似结构较重（14,530 对近重复），说明数据集中存在大量缩放/重压缩/增强副本。若发现聚类过宽，可降低阈值（如 `--phash-threshold 4`）并在 `summary.json` 中检查 `max_cluster_size` 与 `cluster_stats`。

## 3. 去重与防泄漏策略

1. **MD5 精确去重**：全局扫描，保留排序后的第一张；同一 MD5 出现在不同类别时记为 `class_conflict` 并写入摘要。
2. **pHash 近重复聚类**：64 位感知哈希（DCT，32×32 灰度），Hamming 距离 ≤ 阈值（默认 6）的同类图像合并为一个簇。
3. **按簇划分**：整个簇只能进入 train/val/test 之一，防止缩放、重压缩、轻微增强的近重复图像跨集合泄漏。
4. **泄漏复核**：划分后重新检查所有近重复对；同类跨 split 对数应为 0，跨类近重复单独报告（标签质量问题）。
5. **测试集隔离**：默认 70/15/15；测试集只在训练结束后评估一次，不参与模型选择。

> 没有患者 ID 时，不能声称“患者级独立划分”。若要写进论文，应表述为“image-level split with near-duplicate de-duplication”。若有患者/检查 ID，建议在 `prepare.py` 的 `split_records` 前按 ID 聚类。

## 4. manifest.csv 字段

| 字段 | 含义 |
| --- | --- |
| `source` | 相对原始数据根目录的路径 |
| `output` | 相对 processed 根目录的输出路径 |
| `class_name` | 类别名 |
| `split` | train / val / test |
| `md5` | 文件级精确哈希 |
| `phash` | 16 位十六进制感知哈希 |
| `cluster_id` | 近重复簇编号 |
| `width`, `height` | 原始分辨率 |

`summary.json` 额外记录：扫描总数、损坏文件、精确重复、跨类冲突、近重复对、簇大小分布、各 split 数量、泄漏检查、扫描耗时。

## 5. 新增数据集

1. 在 `configs/datasets/` 新建 YAML，填入 `name`、`num_classes`、`class_names`（字母序）、`display_names`、`raw_root`、`processed_root`。
2. 运行：
   ```bash
   python -m scripts.prepare_dataset --dataset <name>
   python -m scripts.analyze_dataset --dataset <name>  # 需要把 name 加入 choices
   ```
3. 新建实验配置或在命令中 `--dataset <name>` 覆盖。

## 6. 注意事项

- 五分类中的 `poly_cyst` 是**图像类别**（多囊卵巢形态），不等同于临床 PCOS 诊断；论文中不要与 Dataset A 的标签强行合并。
- 两个数据集的类别体系不同，不能把 Dataset A 训练出的模型直接迁移到 Dataset B 并称为泛化验证。
- 预处理（CLAHE + 高斯平滑）在训练/验证/测试中保持一致；测试时不做随机增强。
