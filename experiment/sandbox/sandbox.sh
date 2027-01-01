#!/bin/bash
# Run one command inside the sandbox of a session. Meant for a compute node, not for a shared login node.
#   sandbox.sh NAME RUN [command...]
# NAME  the session: sessions/NAME was made by kit/host/session.py --mode mount, environments/NAME by make_env.sh
# RUN   a folder on the node's own disk with tmp/ (becomes /tmp) and egress/ (the socket of egress_proxy.py)
# Inside there is the read-only image and /workspace, /workspace/data (read-only), /env, /home/agent and /tmp. Nothing else:
# no files of yours, no other session, no processes of the host, no scheduler, no network card. The only way out is the proxy.
set -euo pipefail
SANDBOX=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P); source "$SANDBOX/site.sh"
name=$1 run=$2; shift 2
[ $# -gt 0 ] || set -- bash --norc -i
ws=$ROOT/sessions/$name env=$ROOT/environments/$name/env home=$ROOT/environments/$name/home
for d in "$ws/data" "$env/bin" "$home" "$run/tmp" "$run/egress" "$run/host" "$DATA/fit"; do
  [ -d "$d" ] || { echo "missing folder: $d" >&2; exit 1; }; done
[ -x "$AGENT" ] || { echo "no coding agent at $AGENT, see site.sh" >&2; exit 1; }

args=(--containall --cleanenv --net --network none --home "$home:/home/agent" --cwd /workspace
  --bind "$ws:/workspace" --bind "$DATA:/workspace/data:ro" --bind "$env:/env"
  --bind "$run/tmp:/tmp" --bind "$run/egress:/run/egress:ro"
  --bind "$(readlink -f "$AGENT"):/opt/agent-cli/claude:ro"
  --bind "$SANDBOX/sandbox-init:/opt/agent-cli/sandbox-init:ro" --bind "$SANDBOX/start-agent:/opt/agent-cli/start-agent:ro"
  --bind "$SANDBOX/managed-settings.json:/etc/claude-code/managed-settings.json:ro")
# What the experimenter hands out cannot be changed. A seed session has no start/.
for f in prompt.md task.md api.md lbg.md resources.json tools explore-policy; do args+=(--bind "$ws/$f:/workspace/$f:ro"); done
grep -q '"start": null' "$ws/resources.json" || args+=(--bind "$ws/start:/workspace/start:ro")

set_env() { export "APPTAINERENV_$1=$2"; }
for v in $(compgen -e | grep -E '^(APPTAINER|SINGULARITY)(ENV_|_BIND)'); do unset "$v"; done
set_env PATH /env/bin:/opt/agent-cli:/usr/local/bin:/usr/bin:/bin
set_env VIRTUAL_ENV /env
set_env TMPDIR /tmp
set_env TERM "${TERM:-xterm-256color}"
set_env PYTHONNOUSERSITE 1
set_env NUMBA_CACHE_DIR /tmp/numba-cache          # the default is next to the source, which tools/run.py does not allow to change
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS; do set_env $v "${SLURM_CPUS_PER_TASK:-1}"; done
for v in HTTPS_PROXY HTTP_PROXY https_proxy http_proxy; do set_env $v http://127.0.0.1:3128; done
for v in NO_PROXY no_proxy; do set_env $v localhost,127.0.0.1; done
set_env AGENT_MODEL "$MODEL"
set_env AGENT_EFFORT "$EFFORT"
for v in DISABLE_AUTOUPDATER DISABLE_TELEMETRY DISABLE_ERROR_REPORTING CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL; do set_env $v 1; done
set_env ENABLE_CLAUDEAI_MCP_SERVERS false
set_env CLAUDE_CODE_DISABLE_AUTO_MEMORY 1         # nothing is remembered between conversations
set_env CLAUDE_CODE_RETRY_WATCHDOG 1              # nobody is watching: wait for a usage limit to reset, however often
set_env CLAUDE_CODE_RETRY_WATCHDOG_USAGE_LIMIT_RECHECK_MS 600000
set_env CLAUDE_CODE_RESUME_THRESHOLD_MINUTES 100000000       # "start-agent continue" must not stop at a question
set_env CLAUDE_CODE_RESUME_TOKEN_THRESHOLD 1000000000
export APPTAINER_CACHEDIR="$run/host" APPTAINER_TMPDIR="$run/host"
exec apptainer --silent exec "${args[@]}" "$IMAGE" /opt/agent-cli/sandbox-init "$@"
