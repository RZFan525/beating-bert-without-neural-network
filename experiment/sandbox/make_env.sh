#!/bin/bash
# One Python environment for each session, built inside the container at the path where the session will see it.
#   make_env.sh A B C D
#   LOCK=python/small.lock make_env.sh A B C D
# python/agent.lock is what our sessions had: 63 packages, several GB, with PyTorch, CuPy and Triton for GPU trials.
# python/small.lock is NumPy and SciPy, all that the four final programs need. Versions and hashes are the same.
set -euo pipefail
SANDBOX=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P); LOCK=$(readlink -e "${LOCK:-$SANDBOX/python/agent.lock}"); source "$SANDBOX/site.sh"
for name in "$@"; do
  env=$ROOT/environments/$name/env; mkdir -p "$env" "$ROOT/environments/$name/home"
  [ -x "$env/bin/python" ] && { echo "$env exists"; continue; }
  apptainer --silent exec --containall --bind "$env:/env" --bind "$LOCK:/locked.txt:ro" "$IMAGE" bash -c '
    python3 -m venv /env && /env/bin/python -m pip install --no-cache-dir --require-hashes --only-binary :all: -r /locked.txt && /env/bin/python -m pip check'
done
