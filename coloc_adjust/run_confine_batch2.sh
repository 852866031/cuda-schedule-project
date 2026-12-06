#!/bin/bash
# Nov 23, second part: the control that failed in run_confine_batch.sh (eager engine really off the task's SMs), and both sides limited by MPS percentages.
cd "$(dirname "$0")"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/coloc_mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/coloc_mps/log; mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
CUDA_VISIBLE_DEVICES=0 nvidia-cuda-mps-control -d; sleep 1
EAGER=1 ENGINE_GREEN=1 NOCAPTURE=1 bash run_confine_pair.sh 0 8010 eagergreen
ENGINE_PCT=81 TASK_PCT=19 bash run_confine_pair.sh 0 8010 pct81_19
echo quit | nvidia-cuda-mps-control
echo "CONFINE BATCH 2 DONE"
