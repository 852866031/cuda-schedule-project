"""LMCacheMPConnector with time stamps, to see where a request's time on an engine goes before its first forward pass.
Nothing else is changed: every method calls the original and writes one JSON line per event to
$TIMED_LMC_LOG.<role>.<pid>.jsonl (role: scheduler or worker; both live in the engine core process).

Used through vLLM's kv_connector_module_path (serve_lmc.sh with KV_MODULE=timed_lmc_connector).

Events, with time.time():
  scheduler side
    arrive        the request enters the engine's waiting queue (prompt tokens, max_tokens)
    lookup_poll   the scheduler asked for the request's external hit and the lookup result was not there yet
    lookup_done   the lookup result is there: tokens held locally (as given by the scheduler), tokens to load
    alloc         blocks are allocated for the tokens to load; the request now waits for the load
    step          one scheduler step (build_connector_meta), with the number of requests given tokens in it
    forward       the first step in which the request is given tokens to compute, and how many
    finished      the request has finished
  worker side
    load_submit   the retrieve is handed to the LMCache server (at the start of a model step)
    load_done     the worker reports the retrieve as finished (at the end of a model step)
    copy_seen     scheduler side: the first scheduling pass that finds the copy finished on the GPU
    promote / store_wait   written by the switches below

Three switches, all off by default, read from the environment and applied only on engines whose tag
(LMC_ENGINE_TAG, set by serve_lmc.sh) starts with JIT_ENGINES (default "d": decode only, prefill unchanged).
The copy stays asynchronous in all of them: running requests are never held up by a load.
  JIT_LOOKUP_WAIT_MS=5   wait up to this long inside the scheduler's call for the lookup answer (the LOOKUP
                         acknowledgement, then the status reply) instead of asking again one step later.
                         Past the limit it falls back to asking again at the next step.
  JIT_FAST_PROMOTE=1     the scheduler asks, in each scheduling pass, whether a waiting request's copy has
                         finished on the GPU and schedules the request in that pass, instead of waiting for
                         the worker's report at the end of a step (which reaches it two steps later because
                         the engine keeps two steps in flight). Needs scheduler and worker in one process.
                         A failed load is left to the worker's report and the engine's own recovery.
  JIT_STORE_WAIT_MS=200  if the lookup finds fewer full chunks than the prompt has (prefill has answered but
                         its last store is still on its way to host RAM), release the lookup and ask again
                         at the next step, for at most this long; then go on with what is there."""
import json, os, threading, time
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

_LOCK = threading.RLock()     # guards the worker adapter's table of retrieves against the scheduler thread
_WORKER = None                # the worker-side connector of this process


def _patch_scheduler():
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus
    if getattr(Scheduler, "_jit_patched", False): return
    orig = Scheduler._try_promote_blocked_waiting_request

    def patched(self, request):
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS and request.request_id not in self.finished_recving_kv_req_ids:
            c = self.connector
            if isinstance(c, TimedLMCacheMPConnector) and c._copy_finished(request.request_id):
                self.finished_recving_kv_req_ids.add(request.request_id)
        return orig(self, request)

    Scheduler._try_promote_blocked_waiting_request = patched
    Scheduler._jit_patched = True


class TimedLMCacheMPConnector(LMCacheMPConnector):
    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        path = os.environ.get("TIMED_LMC_LOG")
        self._tl = open(f"{path}.{role.name.lower()}.{os.getpid()}.jsonl", "a", buffering=1) if path else None
        self._tl_state = {}          # request id -> set of one-off events already written
        on = os.environ.get("LMC_ENGINE_TAG", "").startswith(os.environ.get("JIT_ENGINES", "d"))
        num = lambda k: float(os.environ.get(k, "0") or 0) if on else 0.0
        self._lookup_wait = num("JIT_LOOKUP_WAIT_MS") / 1e3
        self._fast_promote = num("JIT_FAST_PROMOTE") > 0
        self._store_wait = num("JIT_STORE_WAIT_MS") / 1e3
        self._short_since = {}       # request id -> time of the first lookup answer that was short
        if role.name == "WORKER":
            global _WORKER
            _WORKER = self
        else:
            _patch_scheduler()
        self._ev("config", lookup_wait_ms=self._lookup_wait * 1e3, fast_promote=self._fast_promote, store_wait_ms=self._store_wait * 1e3)

    def _ev(self, ev, req=None, once=False, **kw):
        if self._tl is None: return
        if once:
            seen = self._tl_state.setdefault(req, set())
            if ev in seen: return
            seen.add(ev)
        self._tl.write(json.dumps({"t": time.time(), "ev": ev, "req": req, **kw}) + "\n")

    # scheduler side
    def on_new_request(self, request):
        self._ev("arrive", request.request_id, prompt=len(request.all_token_ids), max_tokens=getattr(request, "max_tokens", None))
        return super().on_new_request(request)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid, ad = request.request_id, self.scheduler_adapter
        t_in = time.monotonic(); t_end = t_in + self._lookup_wait
        for _ in range(8):
            if self._store_wait and rid in ad._pending_lookups:
                have = ad.check_lookup_result(rid)            # None while the answer is not there
                params = ad._lookup_params.get(rid)
                if have is not None and params is not None:
                    chunk = ad.lmcache_tokens_per_chunk
                    want = len(params[0]) // chunk * chunk
                    since = self._short_since.setdefault(rid, time.monotonic())
                    if have < want and time.monotonic() - since < self._store_wait:
                        if have: ad.free_lookup_locks(params[0], 0, have, rid, cache_salt=params[1] or "", request_configs=params[2])
                        ad.cleanup_lookup_result(rid)          # the next call submits a new lookup
                        self._ev("store_wait", rid, have=have, want=want)
                        return None, True
            r = super().get_num_new_matched_tokens(request, num_computed_tokens)
            if r[0] is not None or time.monotonic() >= t_end: break
            ack = ad._unacked_lookups.get(rid)
            futs = list(ack.futures.values()) if ack is not None else [f for f, _ in ad._lookup_status.get(rid, {}).values()]
            for f in futs: f.wait(max(0.0, t_end - time.monotonic()))
        if r[0] is None: self._ev("lookup_poll", rid)
        else: self._ev("lookup_done", rid, once=True, local=num_computed_tokens, to_load=r[0], in_call_ms=(time.monotonic() - t_in) * 1e3)
        return r

    def _copy_finished(self, rid):
        """Scheduler side, once per scheduling pass for a request waiting for its load. True = schedule it now."""
        w = _WORKER
        if w is None: return False
        with _LOCK:
            ent = w.worker_adapter.retrieve_futures.get(rid)
            if ent is None or not ent[0].query(): return False
            self._ev("copy_seen", rid, once=True)
            if not self._fast_promote: return False
            try: ok = ent[0].result(timeout=0)
            except Exception: return False
            if not ok: return False                           # failed load: the worker reports it as before
            w.worker_adapter.retrieve_futures.pop(rid, None); w.worker_adapter.retrieve_events.pop(rid, None)
        self._ev("promote", rid)
        return True

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens: self._ev("alloc", request.request_id, to_load=num_external_tokens)
        return super().update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        n = scheduler_output.num_scheduled_tokens
        self._ev("step", n=len(n), tokens=scheduler_output.total_num_scheduled_tokens)
        for rid, k in n.items(): self._ev("forward", rid, once=True, tokens=k)
        return super().build_connector_meta(scheduler_output)

    def request_finished(self, request, block_ids):
        self._ev("finished", request.request_id)
        self._tl_state.pop(request.request_id, None); self._short_since.pop(request.request_id, None)
        return super().request_finished(request, block_ids)

    # worker side
    def start_load_kv(self, forward_context, **kwargs):
        try:
            for m in self._get_connector_metadata().requests:
                if m.direction == "RETRIEVE": self._ev("load_submit", m.request_id)
        except Exception:
            pass
        with _LOCK: return super().start_load_kv(forward_context, **kwargs)

    def get_finished(self, finished_req_ids):
        with _LOCK: val = super().get_finished(finished_req_ids)
        for rid in (val[1] or ()): self._ev("load_done", rid)
        return val
