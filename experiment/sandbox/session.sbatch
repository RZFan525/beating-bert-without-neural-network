#!/bin/bash
#SBATCH --job-name=session
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=5-00:00:00
#SBATCH --signal=B:USR1@240
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
# Holds one session on a compute node: the proxy, and a tmux terminal whose shell lives in the sandbox.
#   SANDBOX=/path/to/experiment/sandbox ROOT=/path/to/work sbatch -J session-A session.sbatch A
#   srun --jobid=JOB --overlap --pty tmux -S /tmp/session-JOB/host/tmux.sock attach        then: start-agent
# Add your account and partition to sbatch. The experiment has no time limit but a cluster does. So the job queues a
# successor, which starts only if this one is cut off by the time limit or a failure of the node. It opens the same sandbox
# and lets the agent go on with its conversation. The chain ends when the terminal is closed or the work is sealed.
set -euo pipefail
A=$1 mode=${2:-start}
source "$SANDBOX/site.sh"; export SANDBOX ROOT
hostname; date -u; echo "session $A, job $SLURM_JOB_ID, $SLURM_CPUS_PER_TASK cores, $mode"
RUN=$SCRATCH_DIR/session-$SLURM_JOB_ID; mkdir -m 700 "$RUN" "$RUN/tmp" "$RUN/egress" "$RUN/host"
T=(tmux -S "$RUN/host/tmux.sock")
open="exec bash '$SANDBOX/sandbox.sh' $A '$RUN'"
cut_off= next=
trap 'cut_off=1' USR1                             # Slurm sends it a few minutes before the time limit
cleanup() {
  [ -n "$cut_off" ] || [ -z "$next" ] || scancel "$next" || true          # ended on purpose: no successor
  "${T[@]}" kill-server 2>/dev/null || true
  kill $(jobs -p) 2>/dev/null || true
  chmod -R u+rwX "$RUN" 2>/dev/null || true; rm -rf "$RUN"
}
trap cleanup EXIT
if [ "$mode" = continue ] && [ -e "$ROOT/sessions/$A/seal.json" ]; then echo "the work is sealed"; exit 0; fi
mkdir -p "$ROOT/logs"
( trap 'kill $(jobs -p) 2>/dev/null; exit 0' TERM
  while :; do
    /usr/bin/python3 -I "$SANDBOX/egress_proxy.py" --socket "$RUN/egress/proxy.sock" --allow "$SANDBOX/egress-allow.txt" --log "$ROOT/logs/$A-connections-$SLURM_JOB_ID.tsv" &
    wait $! || true; rm -f "$RUN/egress/proxy.sock"; sleep 2
  done ) &
for _ in $(seq 100); do [ -S "$RUN/egress/proxy.sock" ] && break; sleep 0.2; done
[ -S "$RUN/egress/proxy.sock" ] || { echo "the proxy did not start"; exit 1; }
"${T[@]}" -f "$SANDBOX/tmux.conf" new-session -d -s main -x 200 -y 50 "$open"
"${T[@]}" set -g default-command "$open"
[ "$mode" != continue ] || { sleep 20; "${T[@]}" send-keys -t main "start-agent continue" Enter; }
echo "terminal ready: srun --jobid=$SLURM_JOB_ID --overlap --pty tmux -S $RUN/host/tmux.sock attach"
while [ -z "$cut_off" ] && "${T[@]}" has-session -t main 2>/dev/null; do
  if [ -z "$next" ] && [ $SECONDS -ge 600 ]; then            # not earlier, so that a broken start cannot repeat itself
    next=$(sbatch --parsable --job-name="$SLURM_JOB_NAME" --account="$SLURM_JOB_ACCOUNT" --partition="$SLURM_JOB_PARTITION" \
      --dependency=afternotok:"$SLURM_JOB_ID" --kill-on-invalid-dep=yes "$SANDBOX/session.sbatch" "$A" continue) || next=
  fi
  sleep 15
done
date -u
[ -z "$cut_off" ] || { echo "time limit reached, job ${next:-none} goes on"; exit 3; }     # not 0: this lets the successor start
echo "terminal closed"
