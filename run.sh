#!/usr/bin/env bash
# One-shot runner for the cleaned Ova-GhostNet experiment pipeline.
#
# What it runs (defaults):
#   - baseline GhostNet, CSLF full-width, Lite, Lite-edge on PCOS + ovarian5
#   - 3 seeds (42/43/44), 224 input, 100 epochs (from the YAML configs)
#   - Lite-edge distillation from the same-seed CSLF full-width teacher
#   - CSLF ablation (A0 / dynamic / uniform / downsample)
#   - result aggregation, efficiency tables, Pareto trade-off figures
#   - optional ONNX Runtime deployment benchmark, robustness, Grad-CAM
#
# Usage (Git Bash / WSL):
#   PYTHON=/d/SoftwareInstallation/anaconda3/envs/jerome/python.exe ./run.sh
#   DATASETS="ovarian5" ./run.sh
#   SEEDS="42 43 44" ./run.sh
#   DRY_RUN=1 ./run.sh                    # print commands only
#   ARCHIVE_LEGACY=0 OVERWRITE=0 ./run.sh # keep old runs, never replace
#   WITH_DISTILL=0 RUN_BENCHMARKS=0 ./run.sh
#   RUN_DEPLOY=0 RUN_EXTRAS=1 ./run.sh
#
# Notes:
#   - ARCHIVE_LEGACY=1 (default) moves outputs/runs to
#     outputs/archive/runs_<timestamp> before training.  This preserves old
#     AR/50-epoch artifacts and keeps the new aggregate tables clean.
#   - OVERWRITE=1 (default) replaces same-named run directories.
#   - Stop any old training process before running this script, otherwise the
#     archive move or the GPU work may conflict.
#   - Expected wall time on a single GPU: roughly 3-6 hours for both datasets.

set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PYTHON="${PYTHON:-python}"
DATASETS="${DATASETS:-pcos ovarian5}"
SEEDS="${SEEDS:-42 43 44}"
OVERWRITE="${OVERWRITE:-1}"
ARCHIVE_LEGACY="${ARCHIVE_LEGACY:-1}"
WITH_DISTILL="${WITH_DISTILL:-1}"
RUN_ANALYSIS="${RUN_ANALYSIS:-0}"
RUN_BENCHMARKS="${RUN_BENCHMARKS:-1}"
RUN_DEPLOY="${RUN_DEPLOY:-1}"
RUN_EXTRAS="${RUN_EXTRAS:-0}"
DRY_RUN="${DRY_RUN:-0}"
BENCH_DEVICES="${BENCH_DEVICES:-cpu}"
BENCH_THREADS="${BENCH_THREADS:-4}"
BENCH_RUNS="${BENCH_RUNS:-50}"

LOG_DIR="outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_$(date +%Y%m%d_%H%M%S).log"
FAILURES=()

log() {
    printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "$LOG_FILE"
}

run() {
    local description="$1"
    shift
    log "RUN: $description"
    log "CMD: $*"
    if [ "$DRY_RUN" = "1" ]; then
        log "DRY-RUN: skipped"
        return 0
    fi
    "$@" 2>&1 | tee -a "$LOG_FILE"
    local status="${PIPESTATUS[0]}"
    if [ "$status" -ne 0 ]; then
        log "FAILED ($status): $description"
        FAILURES+=("$description")
    fi
    return 0
}

ensure_python() {
    if ! "$PYTHON" -c "import torch, torchvision, numpy, pandas, sklearn, yaml" >/dev/null 2>&1; then
        log "ERROR: '$PYTHON' cannot import torch/torchvision/numpy/pandas/sklearn/PyYAML."
        log "Set PYTHON to the project environment, e.g.:"
        log "  PYTHON=/d/SoftwareInstallation/anaconda3/envs/jerome/python.exe ./run.sh"
        exit 1
    fi
    log "Python : $("$PYTHON" -c 'import sys; print(sys.executable)')"
    log "Torch  : $("$PYTHON" -c 'import torch; print(torch.__version__, "| cuda:", torch.cuda.is_available())')"
}

archive_runs() {
    if [ "$ARCHIVE_LEGACY" != "1" ]; then
        log "ARCHIVE_LEGACY=0: keeping existing outputs/runs."
        return 0
    fi
    local runs_dir="outputs/runs"
    if [ ! -d "$runs_dir" ]; then
        log "No existing outputs/runs to archive."
        return 0
    fi
    local stamp destination
    stamp="$(date +%Y%m%d_%H%M%S)"
    destination="outputs/archive/runs_$stamp"
    if [ "$DRY_RUN" = "1" ]; then
        log "DRY-RUN: would move $runs_dir -> $destination"
        return 0
    fi
    mkdir -p "outputs/archive"
    if mv "$runs_dir" "$destination"; then
        log "Archived existing runs to $destination"
    else
        log "WARNING: could not archive outputs/runs (a training process may be running)."
        FAILURES+=("Archive outputs/runs")
    fi
}

prepare_data() {
    local dataset
    for dataset in $DATASETS; do
        if [ ! -d "$PROJECT_ROOT/datasets/processed/$dataset/train" ]; then
            run "Prepare dataset $dataset" \
                "$PYTHON" -m scripts.prepare_dataset --dataset "$dataset"
        else
            log "Dataset $dataset already prepared; skipping prepare_dataset."
        fi
    done
    if [ "$RUN_ANALYSIS" = "1" ]; then
        run "Analyze datasets" "$PYTHON" -m scripts.analyze_dataset --dataset all
    fi
}

train_models() {
    local dataset seed config teacher
    local -a command
    for dataset in $DATASETS; do
        for seed in $SEEDS; do
            for config in "ghostnet_$dataset" "ova_ghostnet_$dataset" "lite_$dataset" "lite_edge_$dataset"; do
                command=(
                    "$PYTHON" -m scripts.train
                    --config "configs/experiments/$config.yaml"
                    --seed "$seed"
                )
                [ "$OVERWRITE" = "1" ] && command+=(--overwrite)
                run "Train $config seed $seed" "${command[@]}"
            done

            if [ "$WITH_DISTILL" = "1" ]; then
                teacher="outputs/runs/$dataset/ova_ghostnet_$dataset/seed$seed/checkpoints/best.pt"
                if [ -f "$teacher" ]; then
                    command=(
                        "$PYTHON" -m scripts.train
                        --config "configs/experiments/lite_edge_$dataset.yaml"
                        --seed "$seed"
                        --run-name "lite_edge_distill_$dataset/seed$seed"
                        --set train.distill.enabled=true
                        --set "train.distill.teacher_checkpoint=$teacher"
                    )
                    [ "$OVERWRITE" = "1" ] && command+=(--overwrite)
                    run "Train lite_edge_distill $dataset seed $seed" "${command[@]}"
                else
                    log "Skip distillation $dataset seed $seed: teacher checkpoint missing ($teacher)."
                fi
            fi
        done
    done
}

run_ablations() {
    local dataset
    local -a command
    for dataset in $DATASETS; do
        command=("$PYTHON" -m scripts.ablation --config "configs/experiments/ablation_$dataset.yaml")
        [ "$OVERWRITE" = "1" ] && command+=(--overwrite)
        run "CSLF ablation $dataset" "${command[@]}"
    done
}

aggregate_results() {
    local dataset
    for dataset in $DATASETS; do
        run "Aggregate $dataset" "$PYTHON" -m scripts.aggregate_results --dataset "$dataset"
    done
}

merge_efficiency() {
    local dataset="$1"
    log "Merge efficiency CSVs for $dataset"
    if [ "$DRY_RUN" = "1" ]; then
        log "DRY-RUN: skipped"
        return 0
    fi
    "$PYTHON" - "$dataset" <<'PY' 2>&1 | tee -a "$LOG_FILE"
import glob
import sys

import pandas as pd

dataset = sys.argv[1]
files = sorted(glob.glob(f"outputs/tables/eff_{dataset}_*.csv"))
if not files:
    raise SystemExit(f"no efficiency CSV files for {dataset}")

frames = [pd.read_csv(path) for path in files]
output = f"outputs/tables/efficiency_{dataset}.csv"
pd.concat(frames, ignore_index=True).to_csv(output, index=False)
print(f"wrote {output} ({sum(len(frame) for frame in frames)} rows from {len(files)} files)")
PY
    local status="${PIPESTATUS[0]}"
    if [ "$status" -ne 0 ]; then
        log "FAILED ($status): Merge efficiency $dataset"
        FAILURES+=("Merge efficiency $dataset")
    fi
}

run_benchmarks() {
    local dataset
    local -a bench_env command
    if [ "$RUN_BENCHMARKS" != "1" ]; then
        log "RUN_BENCHMARKS=0: skipping efficiency/trade-off tables."
        return 0
    fi
    for dataset in $DATASETS; do
        if [ "$DRY_RUN" != "1" ]; then
            rm -f "outputs/tables/eff_${dataset}_"*.csv
        fi
        bench_env=(
            env
            "OMP_NUM_THREADS=$BENCH_THREADS"
            "OPENBLAS_NUM_THREADS=$BENCH_THREADS"
            "MKL_NUM_THREADS=$BENCH_THREADS"
        )

        run "Efficiency main $dataset" \
            "${bench_env[@]}" "$PYTHON" -m scripts.benchmark_efficiency \
            --dataset "$dataset" --models ghostnet ova_ghostnet \
            --device $BENCH_DEVICES --batch-sizes 1 --runs "$BENCH_RUNS" \
            --output "outputs/tables/eff_${dataset}_main.csv"

        command=(
            "${bench_env[@]}" "$PYTHON" -m scripts.benchmark_efficiency
            --dataset "$dataset" --config "configs/experiments/lite_$dataset.yaml"
            --device $BENCH_DEVICES --batch-sizes 1 --runs "$BENCH_RUNS"
            --output "outputs/tables/eff_${dataset}_lite.csv"
        )
        run "Efficiency lite $dataset" "${command[@]}"

        command=(
            "${bench_env[@]}" "$PYTHON" -m scripts.benchmark_efficiency
            --dataset "$dataset" --config "configs/experiments/lite_edge_$dataset.yaml"
            --device $BENCH_DEVICES --batch-sizes 1 --runs "$BENCH_RUNS"
            --output "outputs/tables/eff_${dataset}_lite_edge.csv"
        )
        run "Efficiency lite_edge $dataset" "${command[@]}"

        command=(
            "${bench_env[@]}" "$PYTHON" -m scripts.benchmark_efficiency
            --dataset "$dataset" --config "configs/experiments/ablation_$dataset.yaml"
            --device $BENCH_DEVICES --batch-sizes 1 --runs "$BENCH_RUNS"
            --output "outputs/tables/eff_${dataset}_abl_dynamic.csv"
        )
        run "Efficiency ablation dynamic $dataset" "${command[@]}"

        command=(
            "${bench_env[@]}" "$PYTHON" -m scripts.benchmark_efficiency
            --dataset "$dataset" --config "configs/experiments/ablation_$dataset.yaml"
            --set model.cslf_weighting=uniform
            --device $BENCH_DEVICES --batch-sizes 1 --runs "$BENCH_RUNS"
            --output "outputs/tables/eff_${dataset}_abl_uniform.csv"
        )
        run "Efficiency ablation uniform $dataset" "${command[@]}"

        command=(
            "${bench_env[@]}" "$PYTHON" -m scripts.benchmark_efficiency
            --dataset "$dataset" --config "configs/experiments/ablation_$dataset.yaml"
            --set model.cslf_weighting=uniform
            --set model.cslf_align=downsample
            --device $BENCH_DEVICES --batch-sizes 1 --runs "$BENCH_RUNS"
            --output "outputs/tables/eff_${dataset}_abl_downsample.csv"
        )
        run "Efficiency ablation downsample $dataset" "${command[@]}"

        merge_efficiency "$dataset"
        run "Trade-off figure $dataset" \
            "$PYTHON" -m scripts.plot_tradeoff \
            --efficiency "outputs/tables/efficiency_${dataset}.csv" \
            --metrics "outputs/tables/aggregate_${dataset}.csv" \
            --x parameters_m --y macro_f1_mean \
            --output "outputs/figures/tradeoff_${dataset}.png"
    done
}

run_deployment() {
    local dataset config checkpoint
    if [ "$RUN_DEPLOY" != "1" ]; then
        log "RUN_DEPLOY=0: skipping ONNX Runtime deployment benchmark."
        return 0
    fi
    if ! "$PYTHON" -c "import onnx, onnxruntime" >/dev/null 2>&1; then
        log "Skip deployment: onnx / onnxruntime not installed (pip install -r requirements-deploy.txt)."
        return 0
    fi
    for dataset in $DATASETS; do
        for config in "lite_$dataset" "lite_edge_$dataset"; do
            checkpoint="outputs/runs/$dataset/$config/seed42/checkpoints/best.pt"
            if [ -f "$checkpoint" ]; then
                run "ONNX deployment $config $dataset" \
                    "$PYTHON" -m scripts.benchmark_deployment \
                    --config "configs/experiments/$config.yaml" \
                    --checkpoint "$checkpoint" \
                    --provider cpu --int8 --runs 100
            else
                log "Skip deployment $config $dataset: checkpoint missing ($checkpoint)."
            fi
        done
    done
}

run_extras() {
    local full baseline lite
    if [ "$RUN_EXTRAS" != "1" ]; then
        log "RUN_EXTRAS=0: skipping robustness and Grad-CAM."
        return 0
    fi
    full="outputs/runs/ovarian5/ova_ghostnet_ovarian5/seed42/checkpoints/best.pt"
    baseline="outputs/runs/ovarian5/ghostnet_ovarian5/seed42/checkpoints/best.pt"
    lite="outputs/runs/ovarian5/lite_ovarian5/seed42/checkpoints/best.pt"
    if [ -f "$lite" ]; then
        run "Robustness lite ovarian5" \
            "$PYTHON" -m scripts.evaluate_robustness --checkpoint "$lite"
    else
        log "Skip robustness: lite checkpoint missing."
    fi
    if [ -f "$full" ] && [ -f "$baseline" ]; then
        run "Grad-CAM ovarian5" \
            "$PYTHON" -m scripts.gradcam \
            --checkpoint "$full" --baseline-checkpoint "$baseline" --num-per-class 3
    else
        log "Skip Grad-CAM: full/baseline checkpoint missing."
    fi
}

log "============================================================"
log "Ova-GhostNet one-shot pipeline"
log "Project : $PROJECT_ROOT"
log "Datasets: $DATASETS"
log "Seeds   : $SEEDS"
log "Log     : $LOG_FILE"
log "DRY_RUN=$DRY_RUN ARCHIVE_LEGACY=$ARCHIVE_LEGACY OVERWRITE=$OVERWRITE"
log "WITH_DISTILL=$WITH_DISTILL RUN_BENCHMARKS=$RUN_BENCHMARKS RUN_DEPLOY=$RUN_DEPLOY RUN_EXTRAS=$RUN_EXTRAS"
log "============================================================"

ensure_python
archive_runs
prepare_data
train_models
run_ablations
aggregate_results
run_benchmarks
run_deployment
run_extras

log "============================================================"
if [ "${#FAILURES[@]}" -eq 0 ]; then
    log "All requested steps completed. Log: $LOG_FILE"
    exit 0
else
    log "Completed with ${#FAILURES[@]} failure(s):"
    printf ' - %s\n' "${FAILURES[@]}" | tee -a "$LOG_FILE"
    log "Log: $LOG_FILE"
    exit 1
fi
