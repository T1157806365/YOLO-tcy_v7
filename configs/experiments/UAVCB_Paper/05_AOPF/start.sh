#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
case "${1:-}" in train|test|val|check|resume|all) act=$1; shift;; *) echo 'start.sh train|val|test|check|resume|all [IDs]'; exit 2;; esac
mkdir -p logs pid
job="UAVCB_05_${act}_$(date +%Y%m%d_%H%M%S)_$$"
nohup bash "$here/$act.sh" "$@" >"logs/$job.log" 2>&1 </dev/null &
p=$!
echo "$p" > "pid/$job.pid"
echo "PID $p   tail -F logs/$job.log"
