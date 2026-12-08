"""Small client helpers shared by the step-0 measurement scripts.

Prompts are lists of token ids sent to /v1/completions, so lengths are exact and no chat template
is involved. Token ids are drawn from a seeded generator over ordinary vocabulary ids (Qwen3's
special tokens start at 151,643 and are never drawn)."""
import json, os, random, time
import aiohttp

VOCAB_LO, VOCAB_HI = 1000, 100000
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-14B")
# KV bytes per token in bfloat16: layers * 2 (K and V) * KV heads * head size * 2 bytes.
# Qwen3-14B has 40 layers, Qwen3-8B 36; both have 8 KV heads of size 128.
KV_BYTES_PER_TOKEN = {"Qwen/Qwen3-14B": 163840, "Qwen/Qwen3-8B": 147456}[MODEL]


def make_tokens(seed, n):
    r = random.Random(seed)
    return [r.randrange(VOCAB_LO, VOCAB_HI) for _ in range(n)]


async def complete(session, url, prompt, max_tokens, **kw):
    """complete_once, sent a second time when the server closed an idle kept-alive connection just as it
    was reused (aiohttp reports it as ServerDisconnectedError or as a connection reset, errno 104): the
    error comes back within a second, before any response header, and the engine never saw the request (uvicorn closes a connection idle for 5 s, the same length as the think time in the
    load runs). t_send stays the first attempt's, so the retry's cost is counted; `retried` marks it."""
    out = await complete_once(session, url, prompt, max_tokens, **kw)
    if (out["error"] or "").startswith(("ServerDisconnectedError", "ClientOSError: [Errno 104]")) and out["status"] is None \
            and out["t_last"] - out["t_send"] < 1.0:
        t_send = out["t_send"]
        out = await complete_once(session, url, prompt, max_tokens, **kw)
        out["t_send"] = t_send
        out["retried"] = True
    return out


async def complete_once(session, url, prompt, max_tokens, *, stream=True, extra=None, headers=None,
                        min_tokens=None):
    """One /v1/completions call. Returns a dict with wall-clock instants (time.time()):
    t_send, t_first (first chunk carrying text or a token), t_last, plus n_out, text, usage and any
    kv_transfer_params the engine returned."""
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
            "stream": stream}
    if min_tokens is not None:
        body["min_tokens"] = min_tokens
    if stream:
        body["stream_options"] = {"include_usage": True}
    if extra:
        body.update(extra)
    out = {"t_send": time.time(), "t_first": None, "t_last": None, "n_out": 0, "text": "",
           "usage": None, "kv_transfer_params": None, "error": None, "status": None, "out_token_ids": []}
    try:
        async with session.post(url + "/v1/completions", json=body, headers=headers or {}) as resp:
            out["status"] = resp.status
            if resp.status != 200:
                out["error"] = (await resp.text())[:500]
                out["t_last"] = time.time()
                return out
            if not stream:
                j = await resp.json()
                out["t_first"] = out["t_last"] = time.time()
                out["text"] = j["choices"][0].get("text", "")
                out["usage"] = j.get("usage")
                out["n_out"] = (j.get("usage") or {}).get("completion_tokens", 0)
                out["kv_transfer_params"] = j.get("kv_transfer_params")
                out["raw"] = {k: v for k, v in j.items() if k not in ("choices",)}
                out["token_ids"] = j["choices"][0].get("token_ids")
                return out
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                j = json.loads(data)
                if "error" in j:
                    out["error"] = json.dumps(j["error"])[:500]
                    continue
                now = time.time()
                if j.get("kv_transfer_params"):
                    out["kv_transfer_params"] = j["kv_transfer_params"]
                if j.get("usage"):
                    out["usage"] = j["usage"]
                for ch in j.get("choices", []):
                    if ch.get("text") or ch.get("token_ids"):
                        if out["t_first"] is None:
                            out["t_first"] = now
                        out["t_last"] = now
                        out["text"] += ch.get("text") or ""
                        out["out_token_ids"] += ch.get("token_ids") or []
            if out["usage"]:
                out["n_out"] = out["usage"].get("completion_tokens", 0)
    except Exception as e:  # connection reset when an engine dies, timeouts
        out["error"] = f"{type(e).__name__}: {e}"[:500]
    if out["t_last"] is None:
        out["t_last"] = time.time()
    return out


def client_session(total_timeout=1800):
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=total_timeout),
                                 connector=aiohttp.TCPConnector(limit=0))


def scrape(url, contains=()):
    """Return {metric_name{short labels}: value} from /metrics, keeping lines whose name contains any of
    `contains`; the long model_name and engine labels are dropped and _bucket/_created lines skipped."""
    import re, urllib.request
    body = urllib.request.urlopen(url + "/metrics", timeout=5).read().decode()
    out = {}
    for line in body.splitlines():
        if line.startswith("#") or "_bucket" in line or "_created" in line:
            continue
        name = line.split("{")[0].split(" ")[0]
        if contains and not any(c in name for c in contains):
            continue
        labels = re.sub(r'(model_name|engine)="[^"]*",?', "", line[len(name):].rsplit(" ", 1)[0]).replace("{}", "").rstrip(",}") 
        labels = labels + "}" if labels.startswith("{") else labels
        try:
            out[name + labels] = float(line.rsplit(" ", 1)[-1])
        except ValueError:
            pass
    return out


def diff(a, b):
    return {k: b[k] - a.get(k, 0.0) for k in b if abs(b[k] - a.get(k, 0.0)) > 1e-12}
