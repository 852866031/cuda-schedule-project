#!/usr/bin/env bash
# run_eval10.sh plus MPS percentage limits (Nov 24): ENGINE_PCT=81 starts the engine with CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=81 (a limit on the number
# of SMs that also holds for a default-mode engine, CUDA graphs); TASK_PCT=19 starts the second task (tenant of the gen_* schemes, or the synthetic
# task) with CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=19 and no green context. With both set the two do not share SMs in effect (PLAN_n22.md, Nov 23 afternoon).
# run_eval9.sh plus engine options: EAGER=1 starts the engine with --enforce-eager (no CUDA graphs); ENGINE_REMAINING_OF=32 puts the engine's steps on the
# 138 SMs left after a 32-SM split (green context from its first step), so that it shares no SM with a second task on the first 32.
# run_eval8.sh plus (Nov 22/23 night): the device's bandwidth counter logged next to every run (<tag>_gpm.csv), a latency-feedback scheme with any
# target (gen_slo, SLO=0.02), and a synthetic second task instead of the tenant (aggr: bw_aggr.py, AGK=gemv32|compute|tiny, AGBPS, AGSMS).
# One evaluation scheme end to end (design §3.7). run_eval7.sh with the result directory as a variable and three generic schemes
# (plan of Nov 21, S3 / S4): the tenant's flags come from TFLAGS, so any tenant variant and pacing can be run without a new case.
#   RESDIR=results_n21 TAG=<name> GBPS=<GB/s> TFLAGS="<ft_worker flags>" run_eval8.sh gen_fix      fixed byte budget
#   RESDIR=results_n21 TAG=<name> TFLAGS="..." run_eval8.sh gen_slow15 | gen_slow5                 budget from the slow TPOT loop
#   the tenant always sits on a 32-SM green context (GREEN_SMS). Everything else as run_eval7.sh:
#   run_eval7.sh <scheme> [schedule]   (run_eval6 + the schemes of PLAN_overnight3.md, R4; results in results_o3/, logs in logs_o3/;
#   the TPOT reference of the feedback schemes is the baseline of the same night, results_o3/adjust_notenant_phases.csv)
#     c1_fix      tenant on a fixed 32-SM green context, fixed GB/s allowance (GBPS, default 50), pause after each step
#     c1_fine     the same allowance kept in slices at block boundaries (SLICE blocks, default: results_o3/r1_slice.txt, else 8)
#     c2a, c2b    c1_fix with tenant variant V1 / V2 of results_o3/r2_variants.json, paced to the usual tenant's tokens/s
#     c1_slow15, c1_slow5   32-SM tenant, GB/s allowance from the slow TPOT loop (target +15 % / +5 %)
#   earlier text:     500 W round: schemes of run_eval3.sh + tpot_slo5 / tpot_slo15 (P1.1) + green_dyn2 (P2)
#     green32        tenant on a fixed 32-SM green context (no gate, MPS on)
#     green_dyn      tenant SM share set by the VRAM scheduler from the arrival rate (SM_TABLE), no gate
#     engine_green   engine confined to ENGINE_SMS (default 128) SMs + tenant on the rest-ish (green_dyn table)
# Starts: MPS daemon, decode-only engine (kvcached main, 28 GiB host-RAM tier, prefix caching off,
# busy-window patch + transfer tracer), router + VRAM scheduler on :8001, sampler, FT worker (per scheme),
# then the reference prefix workload with the RPS schedule through the router; tears everything
# down and runs analyze_coloc.py. Logs in coloc_adjust/logs, results in coloc_adjust/results.
set -uo pipefail
PL=$(nvidia-smi --query-gpu=power.limit -i 0 --format=csv,noheader,nounits | cut -d. -f1)
if [[ -z $PL || $PL -gt 500 ]]; then echo "GPU 0 power limit is ${PL:-unknown} W; this round requires <= 500 W (sudo nvidia-smi -i 0,1 -pl 500)"; exit 9; fi
ARM=$1; SCHED=${2:-"0:1,90:2,180:3,270:1,360:4,420:0.5,480:2,510:3,540:2,570:1,600:1"}
DUR=${DUR:-660}
C=$(cd "$(dirname "$0")" && pwd); KV=$C/../kvcached_validation
export VENV_NAME=.venv-main
source "$KV/scripts/env.sh"
export COLOC_XFER_DIR=/dev/shm
RD=${RESDIR:-results_n21}; RES=$C/$RD; TAG=${TAG:-$ARM}; S=$RES/$TAG; L=$C/${RD/results/logs}; mkdir -p "$RES" "$L"
GBPS=${GBPS:-50}; SLICE=${SLICE:-$(cat "$RES/r1_slice.txt" 2>/dev/null || echo 8)}
rm -f /dev/shm/coloc_xfer_inf.csv /dev/shm/coloc_xfer_ft.csv /dev/shm/coloc_ft_budget /dev/shm/coloc_ft_state /dev/shm/coloc_ft_snapshot.pt /dev/shm/coloc_hp_busy
# Only this runner's own engine is stopped (never scripts/stop.sh: it kills every vLLM on the box, incl. the GPU-1 LMCache tests)
stop_own() { local pf="$KV/logs/vllm_coloc_${ARM}.pid"; local pid; pid=$(cat "$pf" 2>/dev/null)
  if [[ -n $pid ]]; then pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null; sleep 4; pkill -KILL -P "$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null; rm -f "$pf"; fi
  pkill -f "[s]cripts/loadgen.py --mode prefix" 2>/dev/null; pkill -f "[s]ampler.py --out $RES" 2>/dev/null; }
stop_own
pkill -f "[c]oloc_adjust/controller.py" 2>/dev/null
for p in $(pgrep -f "[c]oloc_adjust/ft_worker.py"); do grep -qa "corun2_\|tenant_bytes" "/proc/$p/cmdline" || kill "$p" 2>/dev/null; done; sleep 1   # not the tenants of the synthetic runs on the other card   # bracket: the pattern must not match a shell whose command line quotes it

# --- MPS (user-space daemon on GPU 0); every GPU process below inherits the pipe dir
export CUDA_MPS_PIPE_DIRECTORY=/tmp/coloc_mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/coloc_mps/log   # short path: Unix-socket length limit
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if [[ ${MPS:-1} == 1 ]]; then CUDA_VISIBLE_DEVICES=0 nvidia-cuda-mps-control -d; sleep 1; fi

# --- engine
export PYTHONPATH=$C/hp_patch COLOC_HP_SIGNAL=1 COLOC_XFER_TRACE=1
[[ $ARM == engine_green || $ARM == green_split ]] && export COLOC_ENGINE_SMS=${ENGINE_SMS:-128}
[[ -n ${ENGINE_REMAINING_OF:-} ]] && export COLOC_ENGINE_SMS=$ENGINE_REMAINING_OF COLOC_ENGINE_SMS_REMAINING=1
EXTRA_ENGINE=(); [[ ${EAGER:-0} == 1 ]] && EXTRA_ENGINE=(-- --enforce-eager)
[[ -n ${ENGINE_PCT:-} ]] && { export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$ENGINE_PCT; echo "engine under MPS active thread percentage $ENGINE_PCT"; }
"$KV/scripts/serve.sh" "coloc_$ARM" kvcached --offload "${OFFLOAD:-28}" "${EXTRA_ENGINE[@]}" > /dev/null
if ! "$KV/scripts/wait_ready.sh" "coloc_$ARM" 600 > "$L/${TAG}_engine_start.txt" 2>&1; then echo "engine failed"; cat "$L/${TAG}_engine_start.txt" | tail -5; exit 3; fi
grep -h "green context" "$KV"/logs/*coloc_${ARM}*.log 2>/dev/null | tail -1
unset PYTHONPATH COLOC_HP_SIGNAL COLOC_XFER_TRACE COLOC_ENGINE_SMS COLOC_ENGINE_SMS_REMAINING CUDA_MPS_ACTIVE_THREAD_PERCENTAGE

# --- router / VRAM scheduler
# The loop's range of budgets, 10-150 GB/s, was chosen for the usual tenant (13.5 MB per token: 740 to 11,000 tok/s). A tenant that moves
# 5.34 MB per token gets the same range in tokens/s with 4-60 GB/s; at 10 GB/s it could not be slowed below 1,870 tok/s.
GMIN=${GBPS_MIN:-10}; GMAX=${GBPS_MAX:-150}
case "${TFLAGS:-}" in *cb_vocab4096f*) GMIN=${GBPS_MIN:-4}; GMAX=${GBPS_MAX:-60};; esac
CTL_OPTS=(--listen 8001 --upstream http://localhost:$VLLM_PORT --ipc "$KV_IPC" --log "${S}_controller.csv")
case $ARM in
  decode_alone) CTL_OPTS+=(--no-adjust);;
  adjust_notenant) ;;   # VRAM scheduler adjusts the KV limit by load, nobody uses the freed VRAM: the baseline for the prototype
  static_split) CTL_OPTS+=(--no-adjust --fixed-budget-gib "${STATIC_FT_GIB:-6}"); kvctl limit "$KV_IPC" "${STATIC_KV_GIB:-6.7}G" > /dev/null;;
  adjust|adjust_nogate|adjust_mps20|green32|green_split) ;;
  tpot_slo5)  CTL_OPTS+=(--tpot-slo 0.05 --tpot-ref "$RES/adjust_notenant_phases.csv");;   # P1.1: tenant tokens/s capped from the decode TPOT error
  tpot_slo15) CTL_OPTS+=(--tpot-slo 0.15 --tpot-ref "$RES/adjust_notenant_phases.csv");;
  c1_fix|c1_fine|c2a|c2b|gen_fix) CTL_OPTS+=(--gbps-fixed "$GBPS");;                        # a constant byte allowance
  gen_slow15) CTL_OPTS+=(--tpot-slo 0.15 --slo-mode slow --tpot-ref "$RES/adjust_notenant_phases.csv" --gbps-min "$GMIN" --gbps-max "$GMAX");;
  gen_slow5)  CTL_OPTS+=(--tpot-slo 0.05 --slo-mode slow --tpot-ref "$RES/adjust_notenant_phases.csv" --gbps-min "$GMIN" --gbps-max "$GMAX");;
  gen_slo)    CTL_OPTS+=(--tpot-slo "${SLO:?}" --slo-mode slow --tpot-ref "$RES/adjust_notenant_phases.csv" --gbps-min "$GMIN" --gbps-max "$GMAX");;   # any target
  aggr) ;;    # the VRAM scheduler as with no tenant; the second task is the synthetic workload below
  c1_slow15) CTL_OPTS+=(--tpot-slo 0.15 --slo-mode slow --tpot-ref "$RES/adjust_notenant_phases.csv");;
  c1_slow5)  CTL_OPTS+=(--tpot-slo 0.05 --slo-mode slow --tpot-ref "$RES/adjust_notenant_phases.csv");;
  green_dyn2) CTL_OPTS+=(--sm-table "${SM_TABLE:-0:128,0.5:96,1:64,2:32,3:16,4:16}");;
  green_dyn|engine_green) CTL_OPTS+=(--sm-table "${SM_TABLE:-0:128,0.5:96,1:64,2:32,3:16,4:16}");;
  green_opt) CTL_OPTS+=(--sm-table "${SM_TABLE:-0:96,0.5:64,1:32,2:16,3:8,4:8}" --shrink-window "${SHRINK_WINDOW:-10}");;   # optimisation round: conservative SM share + smoothed shrink
esac
python "$C/controller.py" "${CTL_OPTS[@]}" > "$L/${TAG}_controller.log" 2>&1 & CP=$!
sleep 3
# --- sampler
python "$KV/scripts/sampler.py" --out "${S}_sampler.csv" --duration $((DUR + 200)) --ipc "$KV_IPC" --metrics-url "http://localhost:$VLLM_PORT/metrics" & SP=$!
CUDA_VISIBLE_DEVICES=0 python "$C/gpm_log.py" --out "${S}_gpm.csv" --duration $((DUR + 200)) > "$L/${TAG}_gpm.log" 2>&1 & GP=$!   # device-wide bandwidth counter, power, clock
# --- tenant
FP=""
case $ARM in
  static_split) CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --fixed-budget-gib "${STATIC_FT_GIB:-6}" > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;   # round 2: no gate (the gate starves the tenant; the static split must be compared with the un-gated adaptive scheme)
  adjust)       CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --gate --fresh > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;
  adjust_nogate) CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;
  tpot_slo5|tpot_slo15) CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;   # MPS, no SM cap: the tokens/s cap is the only throttle
  green_dyn2) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-dynamic --green-sms 128 --green-prebuilt > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;
  green32)       CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-sms 32 > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;
  c1_fix|c1_slow15|c1_slow5) CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-sms 32 > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;
  gen_fix|gen_slow15|gen_slow5|gen_slo) echo "$ARM tenant flags: ${TFLAGS:-}"
                 if [[ -n ${TASK_PCT:-} ]]; then echo "tenant under MPS active thread percentage $TASK_PCT, no green context"
                   CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$TASK_PCT CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-sms 0 ${TFLAGS:-} > "$L/${TAG}_ft.log" 2>&1 & FP=$!
                 else CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-sms "${GREEN_SMS:-32}" ${TFLAGS:-} > "$L/${TAG}_ft.log" 2>&1 & FP=$!; fi;;
  c1_fine)       CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-sms 32 --pace block --slice-blocks "$SLICE" > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;
  c2a|c2b)       VF=$(cd "$C" && python o3_vflags.py "$([[ $ARM == c2a ]] && echo V1 || echo V2)"); echo "$ARM tenant flags: $VF"
                 if [[ $VF == NONE ]]; then echo "no variant chosen for $ARM"; else [[ $VF == *--compile* ]] && VF="$VF --no-slow-shapes"   # a compiled model cannot run the shapes with offload (they work through hooks)
                      CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-sms 32 $VF > "$L/${TAG}_ft.log" 2>&1 & FP=$!; fi;;
  green_split)   CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-remaining-of "${ENGINE_SMS:-128}" > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;   # engine on the first 128 SMs, tenant on the other 42, no switching
  green_dyn|engine_green|green_opt) CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh --green-dynamic --green-sms 32 > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;
  adjust_mps20)  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${MPS_PCT:-20} CUDA_VISIBLE_DEVICES=0 python "$C/ft_worker.py" --out "${S}_ft.csv" --fresh > "$L/${TAG}_ft.log" 2>&1 & FP=$!;;   # spatial cap instead of the gate
  aggr)          ACTL=/dev/shm/coloc_aggr_ctl.json; ASM=${AGSMS:-32}; ASET=$ASM
                 [[ -n ${TASK_PCT:-} ]] && { ASM=0; ASET=""; echo "synthetic task under MPS active thread percentage $TASK_PCT, no green context"; }
                 echo "{\"seq\": 1, \"sms\": $ASM, \"gbps\": ${AGBPS:?}, \"kernel\": \"${AGK:-gemv32}\"}" > "$ACTL"
                 echo "aggr: ${AGK:-gemv32} at ${AGBPS} on ${ASM} SMs (0 = what MPS allows)"
                 (cd "$C" && { [[ -n ${TASK_PCT:-} ]] && export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$TASK_PCT; CUDA_VISIBLE_DEVICES=0 python bw_aggr.py --ctl "$ACTL" --out "${S}_aggr.csv" --sms-set "$ASET" --kernel "${AGK:-gemv32}" --chunk-mb 64 --chunks 32 > "$L/${TAG}_aggr.log" 2>&1; }) & FP=$!
                 sleep 20;;   # contexts and buffer ready before the load starts
esac
sleep 5
# --- load through the router
python "$KV/scripts/loadgen.py" --mode prefix --rate 1 --rps-schedule "$SCHED" --duration "$DUR" --url http://localhost:8001 \
    --n-sessions 32 --prefix-tokens 6144 --unique-tokens 128 --max-tokens 128 --skew zipf --out "${S}_load.jsonl" 2>&1 | tee "$L/${TAG}_load.log" | grep -v "^{" | tail -3
# --- teardown
[[ $ARM == aggr ]] && { echo '{"quit": 1, "seq": 2, "sms": 0, "gbps": 0}' > /dev/shm/coloc_aggr_ctl.json; sleep 1; pkill -f "[b]w_aggr.py --ctl /dev/shm/coloc_aggr_ctl.json" 2>/dev/null; }
[[ -n $FP ]] && kill $FP 2>/dev/null; sleep 2
kill $SP $CP $GP 2>/dev/null; sleep 1
cp /dev/shm/coloc_xfer_inf.csv "${S}_xfer_inf.csv" 2>/dev/null; cp /dev/shm/coloc_xfer_ft.csv "${S}_xfer_ft.csv" 2>/dev/null
cp "${S}_load.jsonl.t0" "${S}_t0.txt" 2>/dev/null
stop_own
if [[ ${MPS:-1} == 1 ]]; then echo quit | nvidia-cuda-mps-control; fi
python "$C/analyze_coloc.py" --arm "$TAG" --dir "$RES" --schedule "$SCHED" 2>&1 | tail -30
echo "DONE $ARM"
