#!/bin/bash
# Sync code and data to the cluster and check them there. Nothing is submitted.
#
#   scripts/sync_cluster.sh push     code (git bundle of HEAD, clean tree required) + data -> bits-hpc:~/raipi,
#                                    then on the cluster: checkout that commit, hash check, venv and HF models
#   scripts/sync_cluster.sh pull     copy results/stage1 and results/timing back (never checkpoints)
#
# Code: ~/raipi (home). Data: ~/raipi/data (home; 64 MB). Venv: $SCRATCH/venvs/raipi. HF cache:
# $SCRATCH/hf_cache (login node has internet; jobs run offline). Checkpoints: $SCRATCH/raipi_ckpt.
set -euo pipefail
HOST=${HOST:-bits-hpc}
REMOTE=${REMOTE:-raipi}
SCRATCH=/scratch/csisnlp_18
cd "$(git rev-parse --show-toplevel)"

case "${1:-}" in
push)
  [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first: tree is dirty"; exit 1; }
  COMMIT=$(git rev-parse HEAD)
  git bundle create /tmp/raipi.bundle HEAD
  scp -q /tmp/raipi.bundle "$HOST:raipi.bundle"
  rsync -a --relative data/v4/split_seed_0/ data/transfer/sets_adliu/ "$HOST:$REMOTE/"
  ssh "$HOST" bash -s "$COMMIT" "$REMOTE" "$SCRATCH" <<'REMOTE_SCRIPT'
set -euo pipefail
COMMIT=$1; REMOTE=$2; SCRATCH=$3
cd ~
if [ ! -d "$REMOTE/.git" ]; then
  tmp=$(mktemp -d); git clone -q raipi.bundle "$tmp/r"; mv "$tmp/r/.git" "$REMOTE/.git"; rm -rf "$tmp"
fi
cd "$REMOTE"
git fetch -q ~/raipi.bundle HEAD && git checkout -q -f "$COMMIT"
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { echo "checkout failed"; exit 1; }
export UV_CACHE_DIR=$SCRATCH/uv-cache UV_PYTHON_INSTALL_DIR=$SCRATCH/uv-python HF_HOME=$SCRATCH/hf_cache
V=$SCRATCH/venvs/raipi
if [ ! -x "$V/bin/python" ]; then uv venv -q --python 3.11 "$V"; fi
uv pip install -q --python "$V/bin/python" -r requirements.txt
"$V/bin/python" scripts/check_data_hashes.py
"$V/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
for repo, rev in (("microsoft/deberta-v3-base", "8ccc9b6"), ("answerdotai/ModernBERT-base", "8949b90")):
    print(repo, snapshot_download(repo, revision=rev))
PY
echo "synced commit $COMMIT"
REMOTE_SCRIPT
  ;;
pull)
  mkdir -p results
  rsync -a "$HOST:$REMOTE/results/stage1" "$HOST:$REMOTE/results/timing" results/ 2>/dev/null || true
  rsync -a "$HOST:$REMOTE/logs/" results/cluster_logs/
  ;;
*) echo "usage: $0 push|pull"; exit 2 ;;
esac
