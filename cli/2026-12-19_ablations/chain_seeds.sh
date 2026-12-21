#!/bin/bash
# Submit the ablation job for several seeds, one after another, because the
# gpu_devel QOS allows one job per user in the queue (pending or running).
# Run it on a login node inside tmux or with nohup. It only polls squeue,
# so it uses almost no CPU. It stops at the first job that does not end in
# COMPLETED, so a broken seed does not burn the next ones.
#
# Usage, from the project root:
#   bash cli/2026-12-19_ablations/chain_seeds.sh [--after JOBID] SEED...
# CHAIN_SCRIPT and CHAIN_VAR chain another script over another variable, for
# example the PathMNIST devel jobs:
#   CHAIN_SCRIPT=cli/2026-12-19_ablations/ablations_pathmnist_devel.sh \
#   CHAIN_VAR=JOB bash cli/2026-12-19_ablations/chain_seeds.sh 1 2 3 4
# --after waits for an already submitted job (for example seed 43) first.
# REAL=1 (the default here) logs to W&B. POLL sets the seconds between
# checks (default 120).

set -euo pipefail
script="${CHAIN_SCRIPT:-cli/2026-12-19_ablations/ablations.sh}"
var="${CHAIN_VAR:-SEED}"
poll="${POLL:-120}"
export REAL="${REAL:-1}"

log() { echo "[$(date '+%F %T')] $*"; }

after=""
if [[ "${1:-}" == --after ]]; then
    after="${2:?--after needs a job id}"
    shift 2
fi
seeds=("$@")
if [[ ${#seeds[@]} -eq 0 ]]; then
    echo "Usage: $0 [--after JOBID] SEED..." >&2
    exit 1
fi
for seed in "${seeds[@]}"; do
    [[ "$seed" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "Bad value: $seed" >&2; exit 1; }
done
[[ -f "$script" ]] || { echo "Run from the project root." >&2; exit 1; }
mkdir -p experiments/2026-12-19_ablations/logs

# True while the job is pending or running.
in_queue() { [[ -n "$(squeue -h -j "$1" 2>/dev/null || true)" ]]; }

# Wait until the job leaves the queue, then require the state COMPLETED.
wait_for() {
    local job="$1" state="" try
    while in_queue "$job"; do sleep "$poll"; done
    for try in 1 2 3 4 5; do
        state="$(sacct -j "$job" -X -n -P -o State 2>/dev/null | head -n 1)"
        state="${state%% *}"
        [[ -n "$state" ]] && break
        sleep "$poll"
    done
    log "Job ${job} ended with state: ${state:-unknown}"
    [[ "$state" == COMPLETED ]]
}

if [[ -n "$after" ]]; then
    log "Waiting for job ${after}"
    wait_for "$after" || { log "Stopping: job ${after} did not complete."; exit 1; }
fi

for seed in "${seeds[@]}"; do
    job=""
    for try in 1 2 3; do
        if job="$(env "${var}=${seed}" sbatch --parsable "$script")"; then
            break
        fi
        log "sbatch failed for seed ${seed} (try ${try}). Retrying."
        job=""
        sleep "$poll"
    done
    [[ -n "$job" ]] || { log "Stopping: could not submit seed ${seed}."; exit 1; }
    job="${job%%;*}"
    log "Submitted seed ${seed} as job ${job}"
    wait_for "$job" || { log "Stopping: job ${job} (seed ${seed}) did not complete."; exit 1; }
done
log "All seeds completed: ${seeds[*]}"
