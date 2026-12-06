#!/usr/bin/env bash
# Nov 24 (run_n22b_gpu0.sh with run_eval11.sh: ENGINE_PCT and TASK_PCT, MPS percentage limits, are passed through as well).
# Night of Nov 22/23, GPU 0: runs of the 11-minute reference schedule through run_eval9.sh (bandwidth counter logged in every run), results in results_n22/.
#   run_n22_gpu0.sh <comma list of run names, in the order given>
# Tenants: usual; with both changes (vocabulary blocks + torch.compile on layers and output layer), the "cvfm" flags of run_n21_gpu0f.sh.
set -uo pipefail
C=$(cd "$(dirname "$0")" && pwd); export RESDIR=${RESDIR:-results_n23a}; R=$C/$RESDIR; L=$C/${RESDIR/results/logs}; mkdir -p "$R" "$L"
LOG=$L/batch_gpu0.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
free_check() { local u; u=$(nvidia-smi --query-gpu=memory.used -i 0 --format=csv,noheader,nounits); if (( u > 700 )); then say "GPU 0 has $u MiB in use before a run: waiting 30 s"; sleep 30;
  u=$(nvidia-smi --query-gpu=memory.used -i 0 --format=csv,noheader,nounits); if (( u > 700 )); then say "GPU 0 still has $u MiB in use: stopping"; exit 7; fi; fi; }
FVOC="--compile-blocks --no-slow-shapes --head vocab --vocab-block 4096 --head-fused --bpt-json $C/results_prof/bytes_per_token_prof.json --bpt-variant cb_vocab4096f"
FMEM="--tiers-json $C/results_prof/tiers_cb_vocab4096f.json"
VOC="--head vocab --vocab-block 4096 --bpt-json $C/results_prof/bytes_per_token_prof.json --bpt-variant vocab4096"
BOTH="$FVOC $FMEM"
run() { local tag=$1 scheme=$2; shift 2; free_check; say "start $tag ($scheme) ${ENGINE_PCT:+ENGINE_PCT=$ENGINE_PCT} ${TASK_PCT:+TASK_PCT=$TASK_PCT} ${TFLAGS:-} ${GBPS:+GBPS=$GBPS} ${SLO:+SLO=$SLO} ${AGK:+AGK=$AGK AGBPS=$AGBPS}"
  TAG=$tag "$C/run_eval11.sh" "$scheme" > "$L/${tag}_run.log" 2>&1; local rc=$?
  say "end $tag rc=$rc $(grep -c . "$R/${tag}_load.jsonl" 2>/dev/null) request rows; tenant steps $(grep -c . "$R/${tag}_ft.csv" 2>/dev/null); gpm rows $(grep -c . "$R/${tag}_gpm.csv" 2>/dev/null)"; sleep 15; }
for name in ${1//,/ }; do
  case $name in
    notenant*)      TFLAGS="" run "adjust_${name}" adjust_notenant;;                                             # the engine alone
    usual_b50*)     GBPS=50 TFLAGS="--bpt-json $C/results_prof/bytes_per_token_prof.json --pace bytes --pace-window-ms 0" run "$name" gen_fix;;   # usual tenant, 50 GB/s, pause after the step
    c1_fix*)        GBPS=50 TFLAGS="" run "$name" c1_fix;;
    usual_c*)       g=${name#usual_c}; g=${g%%_*}; GBPS=$g TFLAGS="" run "$name" c1_fix;;                                  # usual tenant, budget from the name, pause after the step                                                       # the same with the pacing code of Nov 16 (the run of Nov 21)
    both_b*_step*)  g=${name#both_b}; g=${g%%_*}; GBPS=$g TFLAGS="$BOTH --pace bytes --pace-window-ms 0"  run "$name" gen_fix;;   # both changes, budget from the name, pause after the step
    both_b*_w12*)   g=${name#both_b}; g=${g%%_*}; GBPS=$g TFLAGS="$BOTH --pace bytes --pace-window-ms 12" run "$name" gen_fix;;   # ... chunks of 12 ms
    both_b*_strict*) g=${name#both_b}; g=${g%%_*}; GBPS=$g TFLAGS="$BOTH --pace bytes --pace-window-ms 12 --pace-strict" run "$name" gen_fix;;   # ... chunks of 12 ms, budget as an upper bound
    v_b*_step*)     g=${name#v_b}; g=${g%%_*}; GBPS=$g TFLAGS="$VOC --pace bytes --pace-window-ms 0" run "$name" gen_fix;;      # change 1 only
    bw*)            g=${name#bw}; g=${g%%_*}; AGK=gemv32 AGBPS=$g AGSMS=32 TFLAGS="" run "$name" aggr;;          # the bandwidth workload of section 8.5 at g GB/s on 32 SMs
    compute_max*)   AGK=compute AGBPS=-1 AGSMS=32 TFLAGS="" run "$name" aggr;;                                   # matrix products that stay in the cache, as fast as 32 SMs go
    compute_k*)     g=${name#compute_k}; g=${g%%_*}; AGK=compute AGBPS=$g AGSMS=32 TFLAGS="" run "$name" aggr;;  # ... at g thousand products per second
    tiny_k*)        g=${name#tiny_k}; g=${g%%_*}; AGK=tiny AGBPS=$g AGSMS=32 TFLAGS="" run "$name" aggr;;        # g thousand kernel launches per second with almost no data
    slo*_w12*)      p=${name#slo}; p=${p%%_*}; SLO=$(python3 -c "print($p / 100)") GBPS_MIN=${GBPS_MIN:-1} GBPS_MAX=${GBPS_MAX:-60} TFLAGS="$BOTH --pace bytes --pace-window-ms 12" run "$name" gen_slo;;   # latency feedback, target p %
    slo*_strict*)   p=${name#slo}; p=${p%%_*}; SLO=$(python3 -c "print($p / 100)") GBPS_MIN=${GBPS_MIN:-1} GBPS_MAX=${GBPS_MAX:-60} TFLAGS="$BOTH --pace bytes --pace-window-ms 12 --pace-strict" run "$name" gen_slo;;
    *) say "unknown run $name";;
  esac
done
say "batch done: $1"
