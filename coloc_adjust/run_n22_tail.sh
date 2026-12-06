#!/usr/bin/env bash
# End of the night of Nov 22/23: after both_b50_strict of run_n22_batch4.sh, run both_b2.5_step in place of v_b50_step (see PLAN_n22.md, 05:14), then the engine alone.
# Stops the batch-4 wrapper and its driver (given as PIDs) in the 15 s pause between two runs.
cd "$(dirname "$0")"
until grep -q "end both_b50_strict" logs_n22/batch_gpu0.log; do sleep 2; done
kill "$1" "$2" 2>/dev/null; sleep 12
RESDIR=results_n22 ./run_n22d_gpu0.sh both_b2.5_step,notenant_end2
echo "TAIL DONE"
