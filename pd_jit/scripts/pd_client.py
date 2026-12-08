"""Send one request through a prefill engine (P) and a decode engine (D) the way a router would,
for each transfer path, and return the timestamps of both legs.

paths:
  pull  NixlConnector (NixlPullConnector): P first; its response's kv_transfer_params go to D.
  push  NixlPushConnector: P and D at the same time, same X-Request-Id; D is told P's coordinates.
  p2p   OffloadingConnector + TieringOffloadingSpec + p2p tier: P gets remote_decoder, D gets
        remote_prefiller, same kv_request_id. `p2p_concurrent` chooses whether D is sent with P or
        after P's response.
  single  no P: the request goes to D alone (D computes or loads everything itself).
"""
import asyncio, time, uuid
from pdlib import complete

P_ENGINE_ID = "pd-prefill-0"
P_NIXL_PORT = 5600      # VLLM_NIXL_SIDE_CHANNEL_PORT of P
P_P2P_PORT = 5710       # VLLM_P2P_SIDE_CHANNEL_PORT of P


async def pd_request(session, path, p_url, d_url, prompt, max_tokens, *, p2p_concurrent=False,
                     min_tokens=None, d_extra_kv=None, d_body=None):
    d_body = d_body or {}
    rid = str(uuid.uuid4())
    hdr = {"X-Request-Id": rid}
    out = {"path": path, "rid": rid, "prompt_tokens": len(prompt)}
    if path == "single":
        d = await complete(session, d_url, prompt, max_tokens, min_tokens=min_tokens, headers=hdr, extra=dict(d_body))
        out.update(d=d, p=None)
    elif path == "pull":
        p = await complete(session, p_url, prompt, 1, stream=False, headers=hdr,
                           extra={"kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False,
                                                         "remote_engine_id": None, "remote_block_ids": None,
                                                         "remote_host": None, "remote_port": None}})
        kv = p.get("kv_transfer_params")
        if p["error"] or not kv:
            out.update(p=p, d=None, t0=p["t_send"], error=p["error"] or "prefill returned no kv_transfer_params")
            return out
        if d_extra_kv:
            kv = {**kv, **d_extra_kv}
        d = await complete(session, d_url, prompt, max_tokens, min_tokens=min_tokens, headers=hdr,
                           extra={"kv_transfer_params": kv, **d_body})
        out.update(p=p, d=d)
    elif path == "push":
        p_task = asyncio.create_task(complete(
            session, p_url, prompt, 1, stream=False, headers=hdr,
            extra={"kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False,
                                          "remote_engine_id": None, "remote_block_ids": None,
                                          "remote_host": None, "remote_port": None}}))
        d = await complete(session, d_url, prompt, max_tokens, min_tokens=min_tokens, headers=hdr,
                           extra={"kv_transfer_params": {"do_remote_decode": False, "do_remote_prefill": True,
                                                         "remote_engine_id": P_ENGINE_ID, "remote_host": "localhost",
                                                         "remote_port": P_NIXL_PORT, "tp_size": 1, "pp_size": 1,
                                                         "remote_request_id": rid}, **d_body})
        out.update(p=await p_task, d=d)
    elif path == "p2p":
        p_kv = {"remote_decoder": {"kv_request_id": rid}}
        d_kv = {"remote_prefiller": {"kv_request_id": rid, "remote_host": "localhost", "remote_port": P_P2P_PORT}}
        if p2p_concurrent:
            p_task = asyncio.create_task(complete(session, p_url, prompt, 1, stream=False, headers=hdr,
                                                  extra={"kv_transfer_params": p_kv}))
            d = await complete(session, d_url, prompt, max_tokens, min_tokens=min_tokens, headers=hdr,
                               extra={"kv_transfer_params": d_kv, **d_body})
            out.update(p=await p_task, d=d)
        else:
            p = await complete(session, p_url, prompt, 1, stream=False, headers=hdr,
                               extra={"kv_transfer_params": p_kv})
            d = await complete(session, d_url, prompt, max_tokens, min_tokens=min_tokens, headers=hdr,
                               extra={"kv_transfer_params": d_kv, **d_body})
            out.update(p=p, d=d)
    else:
        raise ValueError(path)
    p, d = out.get("p"), out.get("d")
    out["error"] = (p and p["error"]) or (d and d["error"]) or None
    t0 = (p or d)["t_send"]
    out["t0"] = t0
    if d:
        out["ttft_s"] = (d["t_first"] - t0) if d["t_first"] else None
        out["total_s"] = d["t_last"] - t0
        out["n_out"] = d["n_out"]
        out["text"] = d["text"]
    if p:
        out["prefill_s"] = p["t_last"] - p["t_send"]
        # gap from the end of prefill (P's response) to D's first token
        out["gap_s"] = (d["t_first"] - p["t_last"]) if (d and d["t_first"]) else None
    return out


PKV = {"do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None,
       "remote_block_ids": None, "remote_host": None, "remote_port": None}


async def pd_request_early(session, p_url, d_url, earlier, prompt, max_tokens, *, min_tokens=None, d_body=None):
    """NIXL pull with the early load of the earlier turns (arm C; 'early3' in t_early.py).
    1. a request holding only the earlier turns goes to P (max_tokens=1);
    2. when P has answered it, the turn goes to P and the early request goes on to D at the same moment,
       so D pulls the earlier turns while P computes the new turn;
    3. D gets the turn when both are done.
    Time is counted from step 1 (t0). If a step of the early load fails, the turn is served without it and
    `early_error` says why. Returns pd_request's fields plus t_early_p_done, t_turn_p_send, t_early_d_done."""
    d_body = d_body or {}
    rid = str(uuid.uuid4())
    out = {"path": "pull+early", "rid": rid, "prompt_tokens": len(prompt), "early_error": None,
           "t_early_p_done": None, "t_turn_p_send": None, "t_early_d_done": None}
    ep = await complete(session, p_url, earlier, 1, stream=False, headers={"X-Request-Id": rid + "-e"},
                        extra={"kv_transfer_params": dict(PKV)})
    t0 = ep["t_send"]
    out["t_early_p_done"] = ep["t_last"]
    ed_task = None
    if ep["error"] or not ep.get("kv_transfer_params"):
        out["early_error"] = "P: " + (ep["error"] or "no kv_transfer_params")
    else:
        ed_task = asyncio.create_task(complete(session, d_url, earlier, 1, headers={"X-Request-Id": rid + "-e"},
                                               extra={"kv_transfer_params": ep["kv_transfer_params"]}))
    out["t_turn_p_send"] = time.time()
    p = await complete(session, p_url, prompt, 1, stream=False, headers={"X-Request-Id": rid},
                       extra={"kv_transfer_params": dict(PKV)})
    if ed_task:
        ed = await ed_task
        out["t_early_d_done"] = ed["t_last"]
        if ed["error"]:
            out["early_error"] = "D: " + ed["error"]
    kv = p.get("kv_transfer_params")
    if p["error"] or not kv:
        out.update(p=p, d=None, t0=t0, error=p["error"] or "prefill returned no kv_transfer_params")
        return out
    d = await complete(session, d_url, prompt, max_tokens, min_tokens=min_tokens, headers={"X-Request-Id": rid},
                       extra={"kv_transfer_params": kv, **d_body})
    out.update(p=p, d=d, t0=t0, error=d["error"], n_out=d["n_out"], text=d["text"],
               ttft_s=(d["t_first"] - t0) if d["t_first"] else None, total_s=d["t_last"] - t0)
    return out
