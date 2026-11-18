#!/bin/bash
# M0 (TF-IDF + logistic regression): fit on v4 train, score, evaluate. CPU work, but the QoS needs the mps gres.
#   sbatch jobs/stage1_m0.sbatch
#SBATCH --job-name=raipi_m0
#SBATCH --output=logs/slurm_m0_%j.log
#SBATCH --error=logs/slurm_m0_%j.log
#SBATCH --time=02:00:00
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
run_stage1 M0 0
