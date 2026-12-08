# Shared environment for every script in pd_jit/scripts. Source it.
PDJIT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$PDJIT/.venv/bin/activate"
export MODEL=${MODEL:-Qwen/Qwen3-14B}
export HF_HUB_OFFLINE=1
export PYTHONHASHSEED=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LOGS="$PDJIT/logs"
export RESULTS="$PDJIT/results"
mkdir -p "$LOGS" "$RESULTS"
