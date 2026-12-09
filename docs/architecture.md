# 网络结构：Ova-GhostNet

## 1. 总体结构

```text
Input 224x224x3 (CLAHE 后的超声图)
  └─ Stem        112x112x16
     ├─ Stage1   112x112x16   (原始 Ghost bottleneck)
     ├─ Stage2    56x56x24    (原始 Ghost bottleneck)
     ├─ Stage3    28x28x40    (第 2 个 bottleneck 替换为 AR-Ghost) ─┐
     ├─ Stage4    14x14x80    (第 1 个 bottleneck 替换为 AR-Ghost)  │
     └─ Stage5    14x14x80    (原始 Ghost bottleneck)                │
                                        │                            │
                                        ▼                            ▼
                                   CSLF(F3, F5)  ← 跨阶段融合（Stage3 + Stage5）
                                        │
                                  GAP → FC → logits
```

- Stage 与通道布局与原始紧凑 GhostNet 完全一致，便于建立可复现基线。
- AR-Ghost 只替换 Stage3 的第二个 bottleneck（40→40, stride 1）和 Stage4 的唯一 bottleneck（40→80, stride 2），Stage5 保留原结构（见 `configs/defaults.yaml` 的 `ar_blocks`，索引为 `[stage, block]`，从 1 开始）。
- CSLF 默认把 Stage3（40 通道）和 Stage5（80 通道）投影到 D=24 维后融合；融合特征经 GAP 后送入线性分类器。
- 两个模块均可独立开关；全部关闭时与 `GhostNet` 参数量完全一致。

**Lite 部署变体（Route 2）**：关闭 AR-Ghost，只保留 CSLF；用 `model.width_mult` 缩放 Stage 通道（0.875/0.75），输入 192×192；CSLF 可用 `weighting=uniform` 去掉自适应 beta，用 `align=downsample` 在 14×14 融合以去掉 bilinear 上采样。目标是 40–50k 参数、面向边缘部署。详见 [lite.md](lite.md)。

## 2. 模块一：AR-Ghost（Adaptive Receptive-field Ghost Bottleneck）

### 2.1 结构

```text
X ──Ghost expand──> Fe (C_e × H × W)
                      │
              Channel Split (3 groups)
          ┌───────────┼────────────┐
          ▼           ▼            ▼
      DW 3×3      DW 5×5      DW 3×3, d=2
          │           │            │
          └──── Softmax(α1,α2,α3) ┘   ← 由 GAP(Fe) 经轻量 MLP 预测
                      │
        Concat(α1Z1, α2Z2, α3Z3) → Channel Shuffle
                      │
              Ghost projection
                      │
                  + shortcut(X)
```

### 2.2 关键计算

- Ghost 扩展：`Fe = Ghost_expand(X)`，与原始 bottleneck 的 `ghost1` 对应。
- 通道切分：`Fe = [F1, F2, F3]`，三组在通道维并行计算，而不是把完整通道复制三份。默认替换位置 C_e=120 或 240，可被 3 整除。
- 多尺度深度卷积：
  - `Z1 = DW3x3(F1)`
  - `Z2 = DW5x5(F2)`
  - `Z3 = DW3x3,d=2(F3)`
- 输入自适应权重：
  - `q = GAP(Fe)`
  - `s = W2 · SiLU(W1 q)`
  - `α = Softmax(s)`，`α ∈ R^3`
  - 分支权重随输入变化，不是三个固定常数。
- 融合：`Z = Concat(α1Z1, α2Z2, α3Z3)`，随后 channel shuffle 与 Ghost projection。
- 残差：若输入输出维度/分辨率不一致，使用与原始 GhostBottleneck 相同的 depthwise + pointwise 投影 shortcut。

### 2.3 三种权重模式（用于消融）

| `model.ar_weighting` | 机制 | 参数量 | 对应消融 |
| --- | --- | --- | --- |
| `dynamic` | 输入相关，GAP + 两层 MLP + Softmax | 少量 | A3 完整模型 |
| `static` | 可学习但输入无关的 3 个 logits | 3 | A5 |
| `uniform` | 固定 1/3，无参数 | 0 | A4 |

权重预测器默认瓶颈比 `ar_reduction: 16`，`ar_min_hidden: 4`，避免在 5–7 万参数的轻量网络上引入过大的开销。实际参数量请用：

```bash
python -m scripts.architecture_table --model ova_ghostnet --dataset ovarian5
```

### 2.4 插入位置

| Stage | 输出 | 原 bottleneck | 是否替换 |
| --- | --- | --- | --- |
| Stem | 112×112×16 | — | 否 |
| Stage1 | 112×112×16 | 1 个 | 否 |
| Stage2 | 56×56×24 | 2 个 | 否 |
| Stage3 | 28×28×40 | 2 个 | 第 2 个 |
| Stage4 | 14×14×80 | 1 个 | 是 |
| Stage5 | 14×14×80 | 1 个 | 否 |

Stage3/4 兼顾空间分辨率与语义强度，是超声图像中局部纹理、卵泡边缘与整体结构信息交汇的位置。替换位置可通过 `model.ar_blocks` 修改，例如同时替换 Stage3 两个 bottleneck：

```yaml
model:
  ar_blocks: [[3, 0], [3, 1], [4, 0]]
```

## 3. 模块二：CSLF（Cross-Stage Lightweight Feature Fusion）

### 3.1 计算

设 `F3 ∈ R^{40×28×28}`，`F5 ∈ R^{80×14×14}`：

1. 1×1 通道投影：`G3 = Conv1x1(F3)`，`G5 = Conv1x1(F5)`，均为 D=24 维（含 BN + SiLU）。
2. 空间对齐：`G5' = Upsample(G5, 28×28)`（双线性）。
3. 全局描述：`v3 = GAP(G3)`，`v5 = GAP(G5')`。
4. 自适应融合权重：`[β3, β5] = Softmax(MLP([v3, v5]))`。
5. 加权融合：`F_fusion = β3·G3 + β5·G5'`。
6. 轻量整合：`F_out = PWConv(DWConv(F_fusion))`，随后 GAP → FC。

融合权重 `β` 随输入变化，训练中会记录到 `history.csv` 的 `cslf_fusion_beta_*` 列。

### 3.2 设计动机

- 原始模型只用 Stage5 的全局池化特征分类，浅层纹理/边缘信息在多次下采样后可能损失。
- 直接拼接 28×28×40 与 14×14×80 会带来较大的通道与空间开销；CSLF 先用 1×1 投影到窄维度，再用加权求和而非拼接，控制计算量。
- 融合后再用深度可分离卷积整合，保持轻量。

## 4. 复杂度与论文表述

- 参数量、FLOPs、模型大小、CPU/GPU 延迟、峰值显存均可由 `scripts.benchmark_efficiency` 统一测量。
- 论文中应报告“相同输入尺寸、相同 batch、相同设备与计时设置”下的结果，并说明 FLOPs 工具（fvoccore）及其定义；不要把不同工具的 FLOPs 直接比较。
- 轻量化的目标不是参数量绝对最小，而是**在相近计算预算下获得更好的分类表现**，或在性能相近时具有更低开销。
- 两个模块的贡献必须由 A0–A5 消融分别支撑；不能只报告完整模型的提升。
- 动态权重机制的科学问题是“输入自适应是否优于固定多尺度”，A3 vs A4/A5 是核心证据。

## 5. 实现对应关系

| 组件 | 文件 |
| --- | --- |
| GhostModule / GhostBottleneck / GhostNet | `ovaghostnet/models/ghostnet.py` |
| AR-Ghost | `ovaghostnet/models/ar_ghost.py` |
| CSLF | `ovaghostnet/models/cslf.py` |
| Ova-GhostNet 组装与开关 | `ovaghostnet/models/ova_ghostnet.py` |
| 模型工厂（含基线网络） | `ovaghostnet/models/registry.py` |
