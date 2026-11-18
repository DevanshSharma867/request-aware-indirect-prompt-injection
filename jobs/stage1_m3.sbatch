#!/bin/bash
# M3 (docs/plan_v2.md): train, score every set, evaluate; one array task per seed (0-2), one at a time (%1: the
# QoS allows one half-card job per user anyway). Resumable: a restarted or requeued task continues from its last
# checkpoint (every 500 steps and each epoch end); finished stages are skipped.
# Time limit 36:00:00 is PROVISIONAL until jobs/stage1_timing.sbatch has measured this GPU; training stops cleanly
# at 35.5 h and the task requeues itself.
#   sbatch jobs/stage1_m3.sbatch          (PRECISION=fp32 by default; docs/design_limits.md J6)
#SBATCH --job-name=raipi_m3
#SBATCH --output=logs/slurm_m3_%A_%a.log
#SBATCH --error=logs/slurm_m3_%A_%a.log
#SBATCH --array=0-2%1
#SBATCH --time=36:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --account=bits
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
#SBATCH --requeue
#SBATCH --open-mode=append
source jobs/lib/env.sh
run_stage1 M3 "${SLURM_ARRAY_TASK_ID:?array task}" --max-hours 35.5
