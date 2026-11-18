# Shared setup for jobs/*.sbatch (BITS Sharanga, course account). Source it right after the #SBATCH header.
# Cluster facts (checked 2026-11-18): partition gpu_rtx_pro_6000_6_csis_hyd (gpunode8, 5x RTX PRO 6000 Blackwell,
# time limit 2 days), account bits, QoS gpu_csis_course: per user at most cpu=4, gres/mps=50 (half a card), mem=80G,
# so one of our GPU jobs runs at a time. Home: 40G soft quota (results, data). Scratch /scratch/csisnlp_18: no quota,
# files deleted 30 days after last modification (venv, HF cache, checkpoints).
set -euo pipefail
SCRATCH=${SCRATCH:-/scratch/csisnlp_18}
export HF_HOME=${HF_HOME:-$SCRATCH/hf_cache} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export TMPDIR=${TMPDIR_RAIPI:-$SCRATCH/tmp}
export CKPT_ROOT=${CKPT_ROOT:-$SCRATCH/raipi_ckpt}
export CUDA_MPS_PINNED_DEVICE_MEM_LIMIT="0=48G"   # VRAM is not capped by the gres; cap at half the card
VENV=${VENV:-$SCRATCH/venvs/raipi}
mkdir -p logs "$CKPT_ROOT" "$TMPDIR"
find "$SCRATCH/venvs/raipi" "$HF_HOME" "$CKPT_ROOT" -xdev -exec touch -c -h {} + 2>/dev/null || true  # purge clock
source "$VENV/bin/activate"
python - <<'PY' || { echo "GPU check failed on $(hostname); not starting" >&2; exit 4; }
import torch
x = torch.ones(1, device="cuda"); torch.cuda.synchronize(); assert x.item() == 1.0
p = torch.cuda.get_device_properties(0)
print(f"GPU {p.name}, {p.total_memory / 2**30:.1f} GiB, cc {p.major}.{p.minor}, "
      f"bf16 hardware {torch.cuda.is_bf16_supported(including_emulation=False)}")
PY
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "dirty tree; not starting" >&2; exit 5; fi
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-} on $(hostname) at $(date); commit $(git rev-parse HEAD)"

# run_stage1 MODEL SEED [extra args]: runs scripts/stage1_run.py; on exit 3 (training stopped at --max-hours with
# its state saved) the job requeues itself and resumes from the checkpoint.
run_stage1() {
  local model=$1 seed=$2; shift 2
  set +e
  python scripts/stage1_run.py --model "$model" --seed "$seed" --precision "${PRECISION:-fp32}" "$@"
  local rc=$?
  set -e
  if [ $rc -eq 3 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "training paused with state saved; requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; exit 0
  fi
  return $rc
}
