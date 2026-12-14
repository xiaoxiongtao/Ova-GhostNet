"""Run the CSLF ablation (A0 / dynamic / uniform / downsample) for one dataset.

Example
-------
python -m scripts.ablation --config configs/experiments/ablation_ovarian5.yaml
python -m scripts.ablation --config configs/experiments/ablation_pcos.yaml --seeds 42 43
"""

from __future__ import annotations

import argparse
import sys

from ovaghostnet.engine.aggregation import (
    DEFAULT_SUMMARY_METRICS,
    collect_runs,
    format_mean_std,
    summarize_runs,
    write_aggregate_tables,
)
from ovaghostnet.engine.runner import resolve_run_dir, run_training_job
from ovaghostnet.utils.config import deep_merge, load_config, resolve_path
from ovaghostnet.utils.logging import setup_logger
from ovaghostnet.utils.reporting import frame_to_markdown
from ovaghostnet.viz import plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Ablation experiment YAML.")
    parser.add_argument("--dataset", default=None, help="Override the dataset.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Override the seed list.")
    parser.add_argument("--variants", nargs="+", default=None, help="Run only these variant names.")
    parser.add_argument("--run-prefix", default="ablation", help="Prefix for run names.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run existing variants.")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume each variant from its last checkpoint.",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--no-aggregate", action="store_true", help="Skip the summary table.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config, dataset=args.dataset, overrides=args.set)
    logger = setup_logger("ablation")

    seeds = [int(seed) for seed in (args.seeds or config.get("seeds", [42]))]
    variants = list(config.get("variants") or [])
    if not variants:
        raise ValueError("Ablation config must define a non-empty 'variants' list.")
    if args.variants:
        wanted = set(args.variants)
        variants = [variant for variant in variants if variant["name"] in wanted]
        if not variants:
            raise ValueError(f"None of the requested variants exist: {args.variants}")

    base_model = dict(config.get("base_model") or config.get("model") or {})
    jobs = [(seed, variant) for seed in seeds for variant in variants]
    logger.info(
        "Ablation: %d variants x %d seeds = %d runs (dataset=%s)",
        len(variants),
        len(seeds),
        len(jobs),
        config["dataset"],
    )

    for index, (seed, variant) in enumerate(jobs, start=1):
        name = str(variant["name"])
        model_config = deep_merge(base_model, variant.get("model") or {})
        job_config = deep_merge(config, {"model": model_config, "seed": seed})
        for key in ("variants", "base_model", "seeds"):
            job_config.pop(key, None)
        job_config.setdefault("meta", {})["experiment"] = f"{args.run_prefix}/{name}"
        run_name = f"{args.run_prefix}/{name}/seed{seed}"
        run_dir = resolve_run_dir(job_config, run_name)

        if (run_dir / "metrics.json").exists() and not args.overwrite and args.resume is None:
            logger.info("[%d/%d] skip existing %s", index, len(jobs), run_name)
            continue
        logger.info(
            "[%d/%d] %s | seed=%d | model=%s",
            index,
            len(jobs),
            name,
            seed,
            model_config.get("name"),
        )
        try:
            run_training_job(
                job_config,
                run_name=run_name,
                seed=seed,
                resume=args.resume,
                overwrite=args.overwrite,
            )
        except FileExistsError as error:
            logger.warning("Skipping %s: %s", run_name, error)
        except Exception as error:  # keep the remaining grid running
            logger.exception("Variant %s seed %d failed: %r", name, seed, error)

    if args.no_aggregate:
        return 0

    runs_root = resolve_path(config["output"]["root"]) / "runs" / config["dataset"]
    rows = [row for row in collect_runs(runs_root) if str(row["group"]).startswith(args.run_prefix)]
    summary = summarize_runs(rows, DEFAULT_SUMMARY_METRICS)
    if summary.empty:
        logger.warning("No completed runs found under %s.", runs_root)
        return 0

    table_dir = resolve_path(config["output"]["root"]) / "tables"
    paths = write_aggregate_tables(
        summary, table_dir, f"ablation_{config['dataset']}", DEFAULT_SUMMARY_METRICS
    )
    figure_dir = resolve_path(config["output"]["root"]) / "figures"
    plots.plot_metric_comparison(
        summary,
        "macro_f1",
        figure_dir / f"ablation_{config['dataset']}_macro_f1.png",
        title=f"Ablation macro-F1 ({config['dataset']})",
    )
    plots.plot_metric_comparison(
        summary,
        "roc_auc_macro",
        figure_dir / f"ablation_{config['dataset']}_auroc.png",
        title=f"Ablation macro-AUROC ({config['dataset']})",
    )

    display = summary[["group", "model", "seeds"]].copy()
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro"):
        if f"{metric}_mean" in summary.columns:
            display[metric] = [
                format_mean_std(row, metric, ascii_only=True)
                for _, row in summary.iterrows()
            ]
    print("\n" + frame_to_markdown(display))
    logger.info("Ablation tables: %s", paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
