#!/bin/sh
# Chain onto the already active 2024 lane. No device allocation while waiting.
set -eu
umask 077
case "$1" in 0) task=price;; 1) task=ranking;; *) exit 2;; esac
root=private_runs/master-matrix-20261129-a
flock "$root/$task.lock" true
count=$(find "$root/jobs" -type f -path "*/2024-*-$task/result.json" | wc -l)
test "$count" -eq 20
for attempt in 1 2 3 4 5 6; do
    if test "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" = 0; then
        exec sh scripts/launch_master_lane.sh "$1" history2022_2023
    fi
    sleep 5
done
printf 'Assigned device did not become free; no new job started.\n' >&2
exit 3
