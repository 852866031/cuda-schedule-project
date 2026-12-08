#!/usr/bin/env bash
# Start a prefill engine on GPU 0 (port 8100) and a decode engine on GPU 1 (port 8200) on one path.
#   serve_pair.sh <path: pull|push|p2p> <decode mode: stock|kvcached> [tier GiB for p2p, default 16]
# Extra keys for decode's kv_connector_extra_config on the p2p path: D_XCFG='"offload_prompt_only":false'
# Extra vllm args for one side: P_ARGS="..." D_ARGS="..."; extra env: P_ENV="K=V K=V" D_ENV="K=V K=V"
set -euo pipefail
HERE=$(dirname "$0")
PATHMODE=$1; DMODE=$2; TIER_GIB=${3:-16}
COMMON=(--max-model-len 40960)
case $PATHMODE in
  pull) CONN=NixlConnector;;
  push) CONN=NixlPushConnector;;
  p2p)  CONN=OffloadingConnector;;
  *) echo "bad path"; exit 2;;
esac
if [[ $PATHMODE == p2p ]]; then
  BYTES=$((TIER_GIB*1024*1024*1024))
  PCFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"engine_id\":\"pd-prefill-0\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":$BYTES,\"secondary_tiers\":[{\"type\":\"p2p\",\"port\":5710}]}}"
  DCFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"engine_id\":\"pd-decode-0\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":$BYTES,\"secondary_tiers\":[{\"type\":\"p2p\",\"port\":5711}]${D_XCFG:+,$D_XCFG}}}"
else
  PCFG="{\"kv_connector\":\"$CONN\",\"kv_role\":\"kv_producer\",\"engine_id\":\"pd-prefill-0\"}"
  DCFG="{\"kv_connector\":\"$CONN\",\"kv_role\":\"kv_consumer\",\"engine_id\":\"pd-decode-0\"}"
fi
PCFG=${P_CFG:-$PCFG}   # P_CFG replaces the prefill engine's whole --kv-transfer-config
DOPT=(); [[ $DMODE == kvcached ]] && DOPT=(--kvcached pd_d0)
for kv in ${D_ENV:-}; do DOPT+=(--env "$kv"); done
POPT=(); for kv in ${P_ENV:-}; do POPT+=(--env "$kv"); done
"$HERE/serve.sh" p0 0 8100 --env VLLM_NIXL_SIDE_CHANNEL_PORT=5600 "${POPT[@]}" -- "${COMMON[@]}" --kv-transfer-config "$PCFG" ${P_ARGS:-}
"$HERE/serve.sh" d0 1 8200 --env VLLM_NIXL_SIDE_CHANNEL_PORT=5601 "${DOPT[@]}" -- "${COMMON[@]}" --kv-transfer-config "$DCFG" ${D_ARGS:-}
"$HERE/wait_ready.sh" p0 8100 900 && "$HERE/wait_ready.sh" d0 8200 900
