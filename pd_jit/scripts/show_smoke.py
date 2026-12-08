import json, sys
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r.get('error'): print('ERR', r['error'][:300]); continue
    print(f"turn {r['turn']:2d} in {r['prompt_tokens']:6d} earlier {r['earlier_tokens']:6d} out {r['n_out']:5d} p_cached {r['p_cached']:6d} d_cached {r['d_cached']:6d} prefill {1000*(r['t_prefill_done']-r['t_send']):6.0f} ms  P-done->first {1000*(r['t_first']-r['t_prefill_done']):6.0f} ms  decode {r['t_last']-r['t_first']:5.1f} s")
