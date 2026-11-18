#!/bin/bash
# Score every set and evaluate an already trained run (no training): MODEL=M1|M2|M3, array task = seed.
# Sets already scored are skipped, so a restarted job continues with the next set.
#   sbatch --export=ALL,MODEL=M3 jobs/stage1_score_eval.sbatch
#SBATCH --job-name=raipi_score
#SBATCH --output=logs/slurm_score_%A_%a.log
#SBATCH --error=logs/slurm_score_%A_%a.log
#SBATCH --array=0-4%1
#SBATCH --time=01:00:00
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
run_stage1 "${MODEL:?MODEL=M1|M2|M3}" "${SLURM_ARRAY_TASK_ID:?array task}" --stages score,eval
