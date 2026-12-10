#!/bin/sh
# Run from the private deployed project directory, after the site/user has allocated device 0 or 1.
set -eu
umask 077
case "$1" in 0) task=price;; 1) task=ranking;; *) exit 2;; esac
mode=${2:-history}
case "$mode" in history) set -- "$1";; history2024) set -- "$1" --fold 2024;; history2022_2023) set -- "$1" --fold 2023 --fold 2022;; final) set -- "$1" --final;; *) exit 2;; esac
card=$1; shift
test "$(stat -c %a .)" = 700
test -z "${CUDA_VISIBLE_DEVICES+x}${SLURM_JOB_ID+x}${PBS_JOBID+x}${LSB_JOBID+x}"
case "${NVIDIA_VISIBLE_DEVICES:-all}" in all) ;; *) exit 2;; esac
gpu=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" = 0
test "$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')" = 0
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)"
export CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$PWD/.cache" TORCH_HOME="$PWD/.cache/torch" CUDA_CACHE_PATH="$PWD/.cache/cuda" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec "${MASTER_PYTHON:?Set MASTER_PYTHON to the approved CUDA environment}" -u scripts/master_matrix_fit.py --task "$task" "$@"
