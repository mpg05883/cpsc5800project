#!/bin/bash
#
# Start an interactive session on the Bouchet `agent` partition, meant for
# long-lived coding-agent workflows (7 day max). See docs/clusters/bouchet.md.
#
# The partition limits each user to 2 running jobs with at most 1 CPU and 8G
# memory per job, so the defaults below are the maximum allowed. No GPU is
# available here. Every default can be overridden with an environment
# variable.
#
# Usage from the project's root directory:
#   ./cli/utils/start_interactive_agent_session.sh
#   TIME=7-00:00:00 ./cli/utils/start_interactive_agent_session.sh
#
# Environment variables:
#   PARTITION  Slurm partition (default: agent)
#   CPUS       CPUs per task (default: 1)
#   MEM        Total memory (default: 8G)
#   TIME       Walltime as D-HH:MM:SS (default: 1-00:00:00, max 7-00:00:00)
#   ACCOUNT    Slurm account (default: unset, uses your default account)

set -e

PARTITION="${PARTITION:-agent}"
CPUS="${CPUS:-1}"
MEM="${MEM:-8G}"
TIME="${TIME:-1-00:00:00}"

args=(
    --job-name=interactive-agent
    --partition="$PARTITION"
    --nodes=1
    --ntasks=1
    --cpus-per-task="$CPUS"
    --mem="$MEM"
    --time="$TIME"
)
[[ -n "${ACCOUNT:-}" ]] && args+=(--account="$ACCOUNT")

echo "Requesting interactive job: partition=${PARTITION}, cpus=${CPUS}, mem=${MEM}, time=${TIME}" >&2
exec srun "${args[@]}" --pty bash -l
