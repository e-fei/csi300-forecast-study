#!/bin/sh
# One bounded, project-local waiter per task. Holds no GPU while a card is busy.
set -eu
umask 077
case "$1" in 0) task=price;; 1) task=ranking;; *) exit 2;; esac
root=private_runs/master-cutoff-20261129-a
test "$(stat -c %a .)" = 700
exec 8>"$root/wait-$task.lock"
flock -n 8 || exit 0
done_count() { find "$root/jobs" -type f -path "*/cutoff-full-s?-$task/result.json" | wc -l; }
attempt=0
while test "$attempt" -lt 120; do
    attempt=$((attempt+1))
    if test "$(done_count)" -eq 5; then exit 0; fi
    # The fitted lane's own lock and the launcher's repeated device check also guard resumption.
    if flock -n "$root/$task.lock" true &&
       test "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" = 0 &&
       test "$(nvidia-smi -i "$1" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')" = 0 &&
       test -z "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits)"; then
        if sh scripts/launch_master_lane.sh "$1" final; then test "$(done_count)" -eq 5; exit; fi
        # If the fitter actually got as far as training, surface its failure rather than looping.
        if test -n "$(find "$root" -maxdepth 1 -name "gpu-$task-*.csv" -print -quit)"; then exit 1; fi
    fi
    if test "$attempt" -eq 1; then printf 'Waiting for a free assigned card; no GPU acquired.\n'; fi
    sleep 15
done
printf 'Allocated card not clear within 30 minutes; no allocation forced.\n' >&2
exit 75
