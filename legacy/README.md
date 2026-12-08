# legacy/pre_refactor

这些是重构前的扁平脚本，仅作历史参考，**不参与当前项目运行**。它们包含硬编码的 AutoDL 路径、重复的模型工厂和只支持二分类的流程，已被新结构取代。

| 旧文件 | 新位置 |
| --- | --- |
| `ghostnet.py` | `ovaghostnet/models/ghostnet.py` |
| `train_models.py` | `scripts/train.py` + `ovaghostnet/engine/runner.py` |
| `evaluate_models.py` | `scripts/evaluate.py` + `ovaghostnet/engine/evaluator.py` |
| `profile_model_efficiency.py` | `scripts/benchmark_efficiency.py` + `ovaghostnet/engine/efficiency.py` |
| `gradcam_triple_panel.py` | `scripts/gradcam.py` + `ovaghostnet/viz/gradcam.py` |
| `prepare_dataset.py` | `scripts/prepare_dataset.py` + `ovaghostnet/data/prepare.py` |
| `analyze_raw_dataset.py` | `scripts/analyze_dataset.py` |
| `count_cleaned_images.py` | `scripts/analyze_dataset.py` / manifest 统计 |
| `plot_preprocessing_steps.py` | `scripts/plot_preprocessing.py` |
| `ghostnet_architecture_table.py` | `scripts/architecture_table.py` |

旧脚本中的路径（如 `/root/autodl-tmp/...`）不要继续使用；所有路径现在由 `configs/datasets/*.yaml` 管理。
