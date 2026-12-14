# 网络结构：Ova-GhostNet

## 1. 总体结构

```text
Input 224x224x3 (CLAHE 后的超声图)
  └─ Stem        112x112x16
     ├─ Stage1   112x112x16
     ├─ Stage2    56x56x24
     ├─ Stage3    28x28x40   ─┐
     ├─ Stage4    14x14x80    │
     └─ Stage5    14x14x80   ─┘
                    │
                    ▼
               CSLF(F3, F5)      ← 跨阶段融合（Stage3 细节 + Stage5 语义）
                    │
              GAP → FC → logits
```

- Stage 与通道布局与原始紧凑 GhostNet 完全一致，便于建立可复现基线。
- 唯一的结构改动是 **CSLF**：把 Stage3（40×28×28）与 Stage5（80×14×14）投影到窄维后融合，融合特征经 GAP 后送入线性分类器。
- `use_cslf=False` 时与 `GhostNet` 的参数量和前向拓扑完全一致。
- **全仓库统一输入尺寸为 224×224**；不再保留 192 输入的实验分支。
- AR-Ghost、dynamic/static/uniform 的 AR 分支加权已从代码和配置中删除（消融不支持，PCOS 上 3/3 seed 低于基线）。

## 2. CSLF：Cross-Stage Lightweight Feature Fusion

### 2.1 计算

设 `F3 ∈ R^{40×28×28}`，`F5 ∈ R^{80×14×14}`，融合维度 `D`：

1. 1×1 通道投影：`G3 = Conv1x1(F3)`，`G5 = Conv1x1(F5)`，均为 `D` 维（含 BN + SiLU）。
2. 空间对齐：
   - `upsample`：`G5' = BilinearUpsample(G5, 28×28)`（精度模式）；
   - `downsample`：`G3' = AdaptiveAvgPool(G3, 14×14)`（边缘模式，融合在 14×14 上做）。
3. 全局描述：`v3 = GAP(G3)`，`v5 = GAP(G5)`。
4. 融合权重：
   - `dynamic`：`[β3, β5] = Softmax(MLP([v3, v5]))`；
   - `static`：两个可学习 logits 的 Softmax；
   - `uniform`：固定 `0.5 / 0.5`，无参数。
5. 加权融合：`F_fusion = β3·G3 + β5·G5`（`downsample` 时 `G3` 先池化）。
6. 轻量整合：`F_out = PWConv(DWConv(F_fusion))`，随后 GAP → FC。

权重 `β` 在验证阶段记录到 `history.csv` 的 `cslf_fusion_beta_*` 列。

### 2.2 两种对齐模式

| `model.cslf_align` | 融合分辨率 | 主要用途 | 代价 |
| --- | --- | --- | --- |
| `upsample` | 28×28 | 精度点 | 保留 bilinear 插值，融合计算更大 |
| `downsample` | 14×14 | 边缘点 | 去掉插值，融合计算约为 28×28 的 1/4 |

### 2.3 三种权重模式

| `model.cslf_weighting` | 机制 | 参数量 | 说明 |
| --- | --- | --- | --- |
| `dynamic` | GAP + 两层 MLP + Softmax | 少量 | 输入自适应 |
| `static` | 2 个可学习 logits | 2 | 输入无关 |
| `uniform` | 固定 0.5/0.5 | 0 | 最简、最适合边缘 |

现有消融只验证了 AR 分支的权重机制，**CSLF 的 weighting/align 还需要单独消融**；在结论出来之前，不要写“uniform 一定更好”。

### 2.4 设计动机

- 原始模型只用 Stage5 的全局池化特征分类，浅层纹理/边缘信息在多次下采样后可能损失。
- 直接拼接 28×28×40 与 14×14×80 会带来较大的通道与空间开销；CSLF 先用 1×1 投影到窄维度，再用加权求和而非拼接，控制计算量。
- 融合后再用深度可分离卷积整合，保持轻量。

## 3. 模型变体（统一 224 输入）

| 配置 | 结构 | 参数量（5 类） | GMACs @224 |
| --- | --- | ---: | ---: |
| `ghostnet_*.yaml` | GhostNet 基线 | 57,957 | 0.0517 |
| `ova_ghostnet_*.yaml` | CSLF full width（A2） | 62,155 | 0.0535 |
| `lite_*.yaml` | CSLF-only，width 0.875 | 49,955 | 0.0459 |
| `lite_edge_*.yaml` | CSLF-only，width 0.75，uniform/downsample | 40,781 | 0.0419 |

PCOS（2 类）版本的参数量分别少 243：57,714 / 62,080 / 49,880 / 40,730。

## 4. 复杂度与论文表述

- 参数量、MACs、模型大小、CPU/GPU 延迟、峰值显存均可由 `scripts.benchmark_efficiency` 统一测量。
- 论文中应报告“相同输入尺寸、相同 batch、相同设备与计时设置”下的结果，并说明计数工具：fvcore 的 `flops` 实际按 MAC 计数，统一写 **GMACs**；不要把不同工具的结果直接比较。
- 参数量少不等于推理快：这个规模（40–60k 参数、0.04–0.05 GMACs）在 CPU 上很容易被 Python/launch 开销主导，必须用 ONNX Runtime / 目标设备实测 p50/p95。
- 现有证据只支持把 **CSLF** 写成核心贡献；AR-Ghost 和 AR 动态加权不应写进方法创新点。

## 5. 代码位置

| 组件 | 文件 |
| --- | --- |
| 紧凑 GhostNet 基线 | `ovaghostnet/models/ghostnet.py` |
| CSLF | `ovaghostnet/models/cslf.py` |
| GhostNet + CSLF | `ovaghostnet/models/ova_ghostnet.py` |
| 模型工厂 | `ovaghostnet/models/registry.py` |
| 效率测量 | `ovaghostnet/engine/efficiency.py` |
