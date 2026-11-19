#!/bin/bash
# Sanity checks, not in plan v2: masked-val re-scoring (LLMail challenge strings). Runs after the M3 array.
#SBATCH --job-name=raipi_sanity
#SBATCH --output=/home/csisnlp_18/raipi_sanity/rescore_%j.log
#SBATCH --error=/home/csisnlp_18/raipi_sanity/rescore_%j.log
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --account=bits
#SBATCH --qos=gpu_csis_course
#SBATCH --gres=mps:50
set -euo pipefail
SCRATCH=/scratch/csisnlp_18
export HF_HOME=$SCRATCH/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TMPDIR=$SCRATCH/tmp
export CUDA_MPS_PINNED_DEVICE_MEM_LIMIT="0=48G"
source $SCRATCH/venvs/raipi/bin/activate
cd ~/raipi_sanity
echo "raipi commit $(git -C ~/raipi rev-parse HEAD) dirty=$(git -C ~/raipi status --porcelain --untracked-files=no | wc -l)"
python sanity_rescore.py val_masked_changed.parquet out
