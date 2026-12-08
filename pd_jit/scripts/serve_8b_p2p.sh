#!/usr/bin/env bash
# 1P1D pair on the host-RAM tier + peer tier path, Qwen3-8B (D12 on).
#   prefill: stock vLLM on GPU 0; decode: under kvcached (instance pd_d0) on GPU 1, fixed 20 GiB KV pool,
#   no cap on the idle prefix cache at start (changed at run time with kvcached.control).
#   Each engine has a host-RAM tier of TIER_GIB (default 32, D7's size for 1P1D); decode also stores the
#   tokens it generates ("offload_prompt_only": false, D4), so a session's earlier turns are whole in
#   decode's own host RAM.
set -euo pipefail
export MODEL=Qwen/Qwen3-8B
export D_ENV="KVCACHED_MAX_CACHED_TOKENS=-1"
export D_ARGS="--kv-cache-memory-bytes 20G"
export D_XCFG='"offload_prompt_only":false'
exec "$(dirname "$0")/serve_pair.sh" p2p kvcached "${TIER_GIB:-32}"
