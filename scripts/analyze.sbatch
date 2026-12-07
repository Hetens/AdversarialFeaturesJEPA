#!/bin/bash
# Probe a set of checkpoints on Unity: one array task per run, looping over its checkpoints.
#
#   RUNS="dense_episode_s0 dense_idm_episode_s0" CKPTS="step_*.pt epoch_000.pt" \
#       sbatch --array=0-1 scripts/analyze.sbatch
#   RUNS="episode_s0 idm_episode_s0" CKPTS=epoch_009.pt STEPS="mech" sbatch --array=0-1 scripts/analyze.sbatch
#   RUNS="idm_episode_action_s0" CKPTS=epoch_009.pt STEPS="analyze mech eval" sbatch --array=0 scripts/analyze.sbatch
#
# STEPS (default "analyze mech"): analyze = scripts/analyze.py, mech = scripts/mechanisms.py,
# eval = scripts/eval.py --tasks dataset (100 tasks, 50 steps, as in the write-ups).
# Every step skips a checkpoint whose output json already exists, so a requeued
# (preempted) task picks up where it stopped.
#
# Measured: mechanisms.py takes ~5 s and analyze.py ~10 s per checkpoint on an M-series laptop;
# peak RSS ~2 GB besides the memory-mapped frames. Inference only, fp32, < 2 GB of GPU memory.
#
#SBATCH --job-name=probe
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint=sm_75|sm_86|sm_89
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=runs/slurm/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

read -r -a RUN_LIST <<< "$RUNS"
RUN=${RUN_LIST[$SLURM_ARRAY_TASK_ID]}
STEPS=${STEPS:-analyze mech}

export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
export UV_CACHE_DIR="$SLURM_SUBMIT_DIR/.uv-cache" UV_LINK_MODE=copy
# Headless MuJoCo rendering for eval.py: EGL fails without a display on some nodes, OSMesa
# (software) works everywhere and matches the laptop's frames to within 0.1/255 on average.
export MUJOCO_GL=${MUJOCO_GL:-osmesa} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa}

echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): run=$RUN ckpts=$CKPTS steps=$STEPS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

read -r -a PATTERNS <<< "$CKPTS"   # split without expanding the globs here
shopt -s nullglob
for pattern in "${PATTERNS[@]}"; do
    for ckpt in runs/$RUN/$pattern; do
        stem=$(basename "$ckpt" .pt)
        for step in $STEPS; do
            case $step in
                analyze) out=runs/$RUN/analysis_$stem.json; cmd=(scripts/analyze.py --checkpoint "$ckpt") ;;
                mech)    out=runs/$RUN/mech_$stem.json;     cmd=(scripts/mechanisms.py --checkpoint "$ckpt") ;;
                eval)    out=runs/$RUN/eval_dataset_$stem.json
                         cmd=(scripts/eval.py --checkpoint "$ckpt" --tasks dataset --episodes 100 --max-steps 50) ;;
                *) echo "unknown step $step"; exit 1 ;;
            esac
            if [[ -f $out ]]; then echo "skip $out"; continue; fi
            echo "== $step $ckpt"
            uv run --frozen python "${cmd[@]}"
        done
    done
done
echo "done"
