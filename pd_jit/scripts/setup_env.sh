#!/usr/bin/env bash
# Builds pd_jit/.venv: vLLM 0.30.0 + kvcached built from upstream main.
# Why 0.30.0: kvcached main (f47abcc, 2026-12-05) patches vLLM only below 0.31
# (kvcached/integration/vllm/patches.py: VLLM_ALL_RANGE ">=0.17.0,<0.31.0.dev0"; offload page
# pinning ">=0.29.0,<0.31.0"). vLLM 0.34.0 is the newest release but is outside that range.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
VENV="$HERE/.venv"
SRC="$HERE/third_party/kvcached"
KVCACHED_COMMIT=f47abcc1a2a04597a7d7ab2761bf1f15950084d6
export PATH="$HOME/.local/bin:$PATH"
[ -d "$SRC" ] || git clone https://github.com/ovg-project/kvcached.git "$SRC"
git -C "$SRC" checkout --quiet "$KVCACHED_COMMIT"
uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
uv pip install "vllm==0.30.0" setuptools wheel aiohttp numpy pandas matplotlib nvidia-ml-py requests
# NIXL: vLLM 0.30.0's requirements/kv_connectors.txt pins nixl == 1.4.1 (PyPI latest is 1.5.2).
uv pip install "nixl==1.4.1"
uv pip install "$SRC" --no-build-isolation
echo "kvcached source commit: $(git -C "$SRC" rev-parse HEAD) ($(git -C "$SRC" log -1 --format=%cd --date=short))"
python -c "import importlib.metadata as m; print({p: m.version(p) for p in ['vllm','kvcached','torch','transformers']})"
