#!/usr/bin/env bash
# The 1P1D pair used from D8 on: Qwen3-8B, NIXL pull.
#   prefill: stock vLLM on GPU 0, MultiConnector [host-RAM tier of P_TIER_GIB (default 64), NIXL producer],
#            KV layout LBNHC (the only one kvcached's decode engine accepts).
#   decode:  under kvcached (instance pd_d0) on GPU 1, NIXL consumer, fixed 20 GiB KV pool, no cap on the
#            idle prefix cache at start (changed at run time with kvcached.control).
set -euo pipefail
export MODEL=Qwen/Qwen3-8B
TIER=$(( ${P_TIER_GIB:-64} * 1024 * 1024 * 1024 ))
export P_ENV="VLLM_KV_CACHE_LAYOUT=LBNHC"
export D_ENV="KVCACHED_CONTIGUOUS_LAYOUT=false KVCACHED_MAX_CACHED_TOKENS=-1"
export D_ARGS="--kv-cache-memory-bytes 20G"
export P_CFG="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"engine_id\":\"pd-prefill-0\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$TIER}},{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\"}]}}"
exec "$(dirname "$0")/serve_pair.sh" pull kvcached
