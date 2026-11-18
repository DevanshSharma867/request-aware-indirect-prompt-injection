#!/bin/bash
# Throughput and memory of M1-M3 on this GPU (scripts/stage1_timing.py): run once before the training jobs, in fp32
# and (if the card has hardware bf16) bf16. Writes results/timing/*.json only.
#   sbatch jobs/stage1_timing.sbatch
#SBATCH --job-name=raipi_timing
#SBATCH --output=logs/slurm_timing_%j.log
#SBATCH --error=logs/slurm_timing_%j.log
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
python scripts/stage1_timing.py --precision fp32
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_bf16_supported(including_emulation=False) else 1)"   && python scripts/stage1_timing.py --precision bf16 --models M1,M3
