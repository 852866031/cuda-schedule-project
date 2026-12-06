#!/bin/bash
# Nov 23: the two ways to confine a default-mode engine, tried once each. GPU 1: green context with the graphs recorded on its stream
# (engine alone, 8 and 32 SMs must be several times slower if the limit binds). GPU 0, under MPS: active thread percentage on the
# engine; then four pair runs with the compute-only task (run_confine_pair.sh).
cd "$(dirname "$0")"
( OUTPFX=gcap COLOC_ENGINE_GREEN_CAPTURE=1 bash run_sm_quick.sh 1 8011 "full 8 32" > logs_sm/confine_gpu1.out 2>&1 ) &
export CUDA_MPS_PIPE_DIRECTORY=/tmp/coloc_mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/coloc_mps/log; mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
CUDA_VISIBLE_DEVICES=0 nvidia-cuda-mps-control -d; sleep 1
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=5 OUTPFX=mps5 bash run_sm_quick.sh 0 8010 "full"
bash run_confine_pair.sh 0 8010 none
ENGINE_PCT=81 bash run_confine_pair.sh 0 8010 pct81
ENGINE_GREEN=1 bash run_confine_pair.sh 0 8010 green
EAGER=1 ENGINE_GREEN=1 NOCAPTURE=1 bash run_confine_pair.sh 0 8010 eagergreen
echo quit | nvidia-cuda-mps-control
wait
echo "CONFINE BATCH DONE"
