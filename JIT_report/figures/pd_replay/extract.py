"""Optional CPU-only rebuild from the original dynamic-routing logs in this checkout."""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / "pd_comparison/dynamic/runs"
TRACE = ROOT / "pd_jit/traces/bailian_coder_q4_30min.jsonl"
STEP = 20
ARMS = {"A512": "Uniform 512", "B": "Disaggregate 1P3D"}
CASES = ["main", "prompt", "generation", "even", "burst", "window45", "window84",
         "half", "reference", "fast", "fast_repeat"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, data):
    with (HERE / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def values(rows, key):
    return np.array([float(r[key]) for r in rows if r[key] != ""])


def seen_prefix():
    seen, earlier = set(), set()
    with TRACE.open() as f:
        for r in sorted(map(json.loads, f), key=lambda r: r["timestamp"]):
            if -600 <= r["timestamp"] < 1800:
                if r["input_length"] >= 256 and all(i in seen for i in r["hash_ids"][:16]):
                    earlier.add(str(r["chat_id"]))
                seen.update(r["hash_ids"])
    return earlier


def summary(path, case, arm, req, meta, stats):
    assert len(req) == meta["measured"] == stats["n"]
    assert stats["errors"] == stats["all_preemptions"] == 0
    assert all(not g["missing_busy"] for g in stats["gpus"])
    duration = meta["duration"]
    result = dict(case=case, layout=ARMS[arm], run=path.name, warmup_s=meta["warm"],
                  duration_s=duration, arrivals=len(req), input_s=values(req,"nin").sum()/duration,
                  demand_s=values(req,"nout").sum()/duration, output_s=stats["output_tokens"]/duration,
                  drain_s=stats["drain"], unobserved=stats["unobserved"])
    # Remove each request's own startup time before aggregating. One-token replies span zero ms.
    end_to_end = (values(req,"final_s")-values(req,"send_s"))*1000
    first_to_last = end_to_end-values(req,"ttft")
    assert len(first_to_last)==len(req) and np.all(first_to_last>=-1e-6)
    assert np.allclose(first_to_last, [float(r["tpot"] or 0)*(int(r["nout"])-1) for r in req])
    for key, data in [("ttft", values(req,"ttft")), ("first_gap", values(req,"gap")),
                      ("avg_tpot", values(req,"tpot")), ("e2e", end_to_end),
                      ("first_to_last", first_to_last),
                      ("token2", np.array([float(r["ttft"])+float(r["gap"]) for r in req if r["gap"]]))]:
        result[key+"_mean_ms"] = data.mean()
        for pct in (50,90,99):
            result[f"{key}_p{pct}_ms"] = np.percentile(data,pct)
    for pct in (50,90,99):
        result[f"tpot_p{pct}_ms"] = stats["later_itl"][f"p{pct}"]
    result["first_gap_contribution_ms"] = np.mean(
        [float(r["gap"])/(int(r["nout"])-1) for r in req if r["gap"]])
    for g in stats["gpus"]:
        for field in ("busy","kv_mean","kv_max","waiting_max"):
            result[f"gpu{g['gpu']}_{field}"] = g[field]
    result["handoffs"] = stats["checks"]["measured_transfers"]
    result["capacity_waits"] = stats.get("capacity_wait","")
    for k in ("shared_ms","submit_ms","service_ms","copy_ms","detect_ms","schedule_ms","forward_ms"):
        result[k+"_p99"] = stats.get("transfer",{}).get(k,{}).get("p99","")
    if arm=="B":
        assert result["handoffs"] == len(values(req,"gap"))
        assert all(r["nout"]=="1" or r["nin"]==r["d_cached"] for r in req)
        transfers=[r for r in read(path/"strict_handoffs.csv") if r["measured"]=="True"]
        assert sum(r["capacity_wait"]=="True" for r in transfers)==result["capacity_waits"]
    for flag in ["True","False"]:
        group=[r for r in transfers if r["capacity_wait"]==flag] if arm=="B" else []
        name="waited" if flag=="True" else "no_wait"
        for key in ("gap_ms","shared_ms","copy_ms"):
            result[f"{name}_median_{key}"]=np.median(values(group,key)) if group else ""
    return result


def main_series(path, arm, req, meta, stats, earlier):
    seconds = read(path/"seconds.csv")
    assert [(int(r["gpu"]),int(r["second"])) for r in seconds] == [(g,s) for g in range(4) for s in range(1800)]
    sec = {k:values(seconds,k).reshape(4,90,STEP).mean(axis=2)
           for k in ("busy_pct","kv_gib","nvml_gib","waiting","running")}
    out = np.zeros(90)
    events = []
    with (path/"requests.jsonl").open() as f:
        for r in map(json.loads,f):
            ts = np.array(r["first"]["times"]+r.get("decode",{}).get("times",[]))-meta["t0"]
            assert len(ts)==r["output_length"]
            out += np.bincount((ts[(ts>=0)&(ts<1800)]//STEP).astype(int),minlength=90)
            if r["measured"] and len(ts)>2:
                events.append((ts[2:],1000*np.diff(ts[1:])))
    ends,gaps = map(np.concatenate,zip(*events))
    assert out.sum()==stats["output_tokens"]
    pct = [50,75,90,95,96,97,98,99,99.5,99.9]
    quantiles = []
    for q,v in zip(pct,np.percentile(gaps,pct)):
        if q in (50,90,99):
            assert abs(v-stats["later_itl"][f"p{q}"])<.001
        quantiles.append(dict(layout=ARMS[arm],observed_gaps=len(gaps),percentile=q,tpot_ms=v))
    shared=read(path/"backpressure.csv") if arm=="B" else []
    if arm=="B":
        times={r["id"]:float(r["trace_s"]) for r in req}
        paired_handoff(req,path)
        points=[dict(trace_s=times[r["id"]], capacity_wait=int(r["capacity_wait"]=="True"),
                     router_ms=float(r["shared_ms"]),copy_ms=float(r["copy_ms"]),gap_ms=float(r["gap_ms"]))
                for r in read(path/"strict_handoffs.csv") if r["measured"]=="True"]
        assert len(points)==2848
        write("handoff_times", sorted(points,key=lambda p:p["trace_s"]))
    bins=[]
    for i in range(90):
        a=i*STEP
        cohort=[r for r in req if a<=float(r["trace_s"])<a+STEP]
        observed=gaps[(ends>=a)&(ends<a+STEP)]
        reused=sum(r["id"] in earlier and int(r["first_cached"])>=256 for r in cohort)
        row=dict(layout=ARMS[arm],start_s=a,requests=len(cohort),reused=reused,
                 input_s=values(cohort,"nin").sum()/STEP,demand_s=values(cohort,"nout").sum()/STEP,
                 output_s=out[i]/STEP,ttft_ms=np.median(values(cohort,"ttft")),
                 first_gap_ms=np.median(values(cohort,"gap")),avg_tpot_ms=values(cohort,"tpot").mean(),
                 gap_count=len(observed),p90_tpot_ms=np.percentile(observed,90),p99_tpot_ms=np.percentile(observed,99),
                 decode_waiting=values(shared[a:a+STEP],"shared").mean() if shared else "",
                 held=values(shared[a:a+STEP],"held0").mean() if shared else "")
        for g in range(4):
            for k,data in sec.items():
                row[f"gpu{g}_{k}"]=data[g,i]
        bins.append(row)
    return bins,quantiles


def paired_handoff(split_requests,path):
    """Match the median first gap among capacity waits to the same Uniform request."""
    blocked=[r for r in read(path/"strict_handoffs.csv")
             if r["measured"]=="True" and r["capacity_wait"]=="True"]
    selected=sorted(blocked,key=lambda r:float(r["gap_ms"]))[len(blocked)//2]
    assert np.isclose(float(selected["gap_ms"]),np.median(values(blocked,"gap_ms")))
    pair=[]
    for arm,requests in [("A512",read(RUNS/"A512/cohort.csv")),("B",split_requests)]:
        r,=[r for r in requests if r["id"]==selected["id"]]
        pair.append(dict(layout=ARMS[arm],id=r["id"],trace_s=r["trace_s"],prompt=r["nin"],
                         cached=r["first_cached"],output=r["nout"],prefill_gpu=r["gpu"],
                         decode_gpu=r["dgpu"] or r["gpu"],ttft_ms=float(r["ttft"]),
                         gap_ms=float(r["gap"]),router_ms=float(selected["shared_ms"]) if arm=="B" else "",
                         copy_ms=float(selected["copy_ms"]) if arm=="B" else ""))
    assert all(pair[0][k]==pair[1][k] for k in ("trace_s","prompt","cached","output"))
    write("paired_handoff",pair)


def decode_capacity():
    """Reconstruct the first 1.5× replay and the two decisions for its circled request."""
    example="22178"
    path=RUNS/"case_fast_B"
    start=json.loads((path/"origin.json").read_text())["t0"]
    cohort=read(path/"cohort.csv")
    handoffs={r["id"]:r for r in read(path/"strict_handoffs.csv") if r["measured"]=="True"}
    checks={k:[] for k in handoffs}
    with (path/"routes.jsonl").open() as f:
        for event in map(json.loads,f):
            k=str(event["id"])
            if k in checks and event["stage"] in ("wait","decode"):
                checks[k].append(event)

    timeline=[]
    decisions=[]
    for r in cohort:
        k=r["id"]
        row=dict(id=k,trace_s=float(r["trace_s"]),check_s="",assigned_s="",required="",
                 available="",waited="",gap_ms="")
        timeline.append(row)
        if k not in handoffs:
            assert int(r["nout"])==1
            continue
        h=handoffs[k]
        waited=h["capacity_wait"]=="True"
        assert [e["stage"] for e in checks[k]]==(["wait","decode"] if waited else ["decode"])
        first,last=checks[k][0],checks[k][-1]
        # Allocate whole pages for the input plus token 1. One GPU must fit all of them.
        need=((int(r["nin"])+1+15)//16)*16
        available=max([0]+[s["free"]-s["headroom"] for s in first["choices"].values()])
        assert waited==(available<need)
        assert last["choices"][str(last["gpu"])]["fit"]
        assert np.isclose(float(h["shared_ms"]),1000*(last["t"]-last["arrival"]))
        row.update(check_s=first["t"]-start,assigned_s=last["t"]-start,required=need,
                   available=available,waited=int(waited),gap_ms=float(h["gap_ms"]))
        if k==example:
            for event in checks[k]:
                for gpu,s in event["choices"].items():
                    assert s["free"]==s["pool"]-max(s["booked"],s["used"])
                    assert s["headroom"]==8192+384*(s["live"]+1)
                    decisions.append(dict(id=k,stage=event["stage"],gpu=gpu,live=s["live"],
                                          free=s["free"],headroom=s["headroom"],required=need,
                                          available=max(0,s["free"]-s["headroom"]),fit=int(s["fit"])))
    assert len(cohort)==472 and len(handoffs)==471 and len(decisions)==6
    write("capacity_timeline",timeline)
    write("capacity_decisions",decisions)

    comparison=[]
    for run in ("E1_B","case_fast_B","case_fast_A512"):
        r,=[r for r in read(RUNS/run/"cohort.csv") if r["id"]==example]
        item=dict(run=run,id=example,prompt=r["nin"],output=r["nout"],gap_ms=float(r["gap"]),
                  router_ms="",copy_ms="")
        if run.endswith("_B"):
            h,=[h for h in read(RUNS/run/"strict_handoffs.csv") if h["id"]==example]
            assert np.isclose(float(h["gap_ms"]),item["gap_ms"])
            item.update(router_ms=float(h["shared_ms"]),copy_ms=float(h["copy_ms"]))
        comparison.append(item)
    assert len({(r["prompt"],r["output"]) for r in comparison})==1
    write("capacity_example",comparison)


if __name__=="__main__":
    decode_capacity()
    earlier=seen_prefix()
    totals,series,quantiles,arrivals=[],[],[],[]
    public_arrivals=[]
    for case in CASES:
        fingerprints=[]
        for arm in ARMS:
            run={"main":arm,"reference":"E1_"+arm}.get(case,f"case_{case}_{arm}")
            path=RUNS/run
            req=read(path/"cohort.csv")
            meta=json.loads((path/"origin.json").read_text())
            stats=json.loads((path/"summary.json").read_text())
            fingerprints.append((meta["sha256"],sorted((r["id"],r["trace_s"],r["nin"],r["nout"]) for r in req)))
            totals.append(summary(path,case,arm,req,meta,stats))
            if case=="main":
                bins,qs=main_series(path,arm,req,meta,stats,earlier)
                series.extend(bins)
                quantiles.extend(qs)
        assert fingerprints[0]==fingerprints[1],case
        if case in ("prompt","generation","even","burst"):
            # The two runs share one schedule. Keep the first 20 s for the in-row charts.
            for second in range(20):
                sizes=[int(r["nin"]) for r in req if second<=float(r["trace_s"])<second+1]
                assert set(sizes)<={512,8192}
                arrivals.append(dict(case=case,second=second,long_inputs=sizes.count(8192),
                                     short_inputs=sizes.count(512)))
        elif case!="main":
            times=values(req,"trace_s")
            duration=int(meta["duration"])
            assert duration%10==0 and np.all((times>=0)&(times<duration))
            counts=np.bincount((times//10).astype(int),minlength=duration//10)
            assert counts.sum()==len(req)
            public_arrivals.extend(dict(case=case,start_s=i*10,requests=count)
                                   for i,count in enumerate(counts))
    write("synthetic_arrivals",arrivals)
    write("public_arrivals",public_arrivals)
    write("runs",totals)
    write("replay",series)
    write("quantiles",quantiles)
