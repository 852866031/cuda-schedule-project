"""Redraw Parts 3 and 4 from the CSVs here. Reuse the report's Matplotlib style."""
from pathlib import Path
import csv
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pd_setup"))
import render as art
from render import board, text, line, box, P, D, U, HOST, OLD, INK, SUB, PALE, LINE

UNIFORM, SPLIT = "Uniform 512", "Disaggregate 1P3D"
COLORS = {UNIFORM: U, SPLIT: D}
def read(name):
    with (HERE / (name+".csv")).open() as f:
        return list(csv.DictReader(f))

RUN = {(r["case"],r["layout"]):r for r in read("runs")}
def finish(name):
    art.fig.canvas.draw()
    renderer=art.fig.canvas.get_renderer()
    for t in art.ax.texts:
        b=t.get_window_extent(renderer)
        assert b.x0>=0 and b.x1<=1200 and b.y0>=0 and b.y1<=art.height,t.get_text()
    art.fig.savefig(HERE/(name+".png"),dpi=165,facecolor="white")
    art.plt.close(art.fig)


def overview():
    board(391,"PART 3     /     BAILIAN CODER     /     30-MINUTE REPLAY",
          "Uniform 512 and Disaggregate 1P3D on the same 2,866 requests","")
    legend(108,"↓   Lower is better          ↑   Higher is better")
    metrics=[
        ("TTFT","median, ms","ttft_p50_ms",1),
        ("First gap","median, ms","first_gap_p50_ms",1),
        ("Time to token 2","median, ms","token2_p50_ms",1),
        ("P90 TPOT","ms / token","tpot_p90_ms",1),
        ("P99 TPOT","ms / token","tpot_p99_ms",1),
        ("Avg TPOT","ms / token","avg_tpot_mean_ms",2),
        ("End-to-end","median, s","e2e_p50_ms",2),
        ("Output rate","tokens / s","output_s",0),
        ("Drain time","after 30 min, s","drain_s",0)]
    base=331
    line(24,base,1176,base,LINE,1.3)
    for i,(title,unit,key,precision) in enumerate(metrics):
        x=88+128*i
        if i:
            line(x-64,154,x-64,base,LINE,.8)
        arrow="↑" if key=="output_s" else "↓"
        text(x,164,f"{arrow} {title}",10.5,INK,True,"center")
        text(x,186,unit,10,SUB,False,"center")
        values=[float(RUN["main",l][key])/(1000 if key=="e2e_p50_ms" else 1) for l in COLORS]
        for center,v,c in zip([x-28,x+28],values,COLORS.values()):
            h=104*v/max(values)
            box(center-20,base-h,40,h,c,1)
            text(center,base-h-13,f"{v:,.{precision}f}",11,c,True,"center")
    text(600,363,"Each pair has its own zero-based scale. End-to-end runs from send to last token. Drain time covers unfinished replies after minute 30.",10.5,SUB,False,"center")
    finish("overview")


def replay(layouts=(UNIFORM,SPLIT)):
    pair=len(layouts)==2
    title="The same 30 minutes on four GPUs" if pair else layouts[0]+" on the 30-minute replay"
    board(2378,"3.1     /     BAILIAN CODER     /     DYNAMIC ROUTING",title,
          "Qwen3-8B   ·   Four A100s   ·   2,866 scheduled arrivals   ·   Each point covers 20 seconds after a ten-minute warm-up.")
    width=450 if pair else 970
    xs=[199,716] if pair else [199]
    data=read("replay")
    series={l:[r for r in data if r["layout"]==l] for l in layouts}
    def panel(y,h,field,label,unit,top,ticks,axis=False):
        text(29,y+h/2-12,label,11.5,INK,True)
        text(29,y+h/2+12,unit,10.5,SUB)
        for x,l in zip(xs,layouts):
            a=art.fig.add_axes([x/1200,1-(y+h)/art.height,width/1200,h/art.height])
            pts=series[l]
            times=(art.vals(pts,"start_s")+10)/60
            a.set(xlim=(0,30),ylim=(0,top))
            a.set_axisbelow(True)
            for sp in a.spines.values():sp.set_visible(False)
            a.set_xticks(range(0,31,5))
            a.set_yticks(ticks,[f"{v:,}" for v in ticks])
            a.tick_params(length=0,labelsize=9.6,pad=5,labelbottom=axis)
            a.grid(color="#d7e1eb",lw=.65)
            c=COLORS[l]
            if field=="requests":
                reuse=art.vals(pts,"reused")/20
                a.bar(times,reuse,width=.31,color="#257de0")
                a.bar(times,art.vals(pts,"requests")/20-reuse,bottom=reuse,width=.31,color="#b9d6f5")
                continue
            if field=="queue":
                v=sum(art.vals(pts,f"gpu{i}_waiting") for i in range(4 if l==UNIFORM else 1))
            else:
                v=art.vals(pts,field)
            if l==SPLIT and (field.startswith("gpu0") or field=="queue"):c=P
            a.plot(times,v,c=c,lw=1.8)
            a.fill_between(times,0,v,color=c,alpha=.095)
    def section(y,name,detail):
        text(29,y,name,14,INK,True)
        text(1168,y,detail,11,SUB,False,"right")
    for x,l in zip(xs,layouts):
        text(x,174,l,15,COLORS[l],True)
        n=int(sum(art.vals(series[l],"reused")))
        text(x+width,174,f"{n:,} reused prefixes",11,SUB,False,"right")
    box(199,207,19,12,"#257de0",1)
    text(228,213,"At least 256 previously seen prefix tokens reused",11,SUB)
    box(755,207,19,12,"#b9d6f5",1)
    text(783,213,"Other arrivals",11,SUB)
    panel(239,112,"requests","Workload","requests / s",2.55,[0,1,2],True)
    section(412,"GPU assignments","Mixed = prefill and decode on the same GPU")
    for x,l in zip(xs,layouts):
        for i in range(4):
            c=U if l==UNIFORM else D if i else P
            role="Mixed" if l==UNIFORM else "Decode" if i else "Prefill"
            box(x+i*width/4,437,width/4-4,34,PALE[c],4)
            text(x+(i+.5)*width/4-2,454,f"{i}   {role}",10.5,c,True,"center")
    section(506,"Active KV cache","Used KV pages per GPU    ·    Each pool holds about 19.4 GiB")
    for i in range(4):
        panel(536+87*i,67,f"gpu{i}_kv_gib",f"GPU {i}","GiB",20,[0,10,20],i==3)
    section(933,"GPU busy time","Fraction of sampled time with a kernel running")
    for i in range(4):
        panel(965+74*i,54,f"gpu{i}_busy_pct",f"GPU {i}","% busy",108,[0,50,100])
    panel(1267,67,"queue","Prefill queue","requests",1.1,[0,.5,1],True)
    section(1395,"What the client sees","Request metrics use scheduled arrival time   ·   Lower latency is better")
    for i,(key,label,unit,limit,ticks) in enumerate([
        ("ttft_ms","Median TTFT","ms",1000,[0,500,1000]),
        ("first_gap_ms","Median first gap","ms",220,[0,100,200]),
        ("avg_tpot_ms","Avg TPOT","ms / token",45,[0,20,40]),
        ("p90_tpot_ms","P90 TPOT","ms / token",100,[0,50,100]),
        ("p99_tpot_ms","P99 TPOT","ms / token",100,[0,50,100]),
        ("output_s","Output rate","tokens / s",1800,[0,900,1800])]):
        panel(1432+132*i,104,key,label,unit,limit,ticks,True if i==5 else False)
    for x in xs:
        text(x+width/2,2256,"Minutes into replay",12,SUB,False,"center")
    line(32,2283,1168,2283)
    text(32,2309,"Each row shares a scale across both layouts. The prefill queue sums waiting requests on the GPUs handling prompts.",11,SUB)
    text(32,2334,"Avg TPOT includes the first gap. P90 and P99 use individual gaps ending in each window, starting with token 2 to token 3.",11,SUB)
    text(32,2359,"Output counts all tokens received in the window. GPU rows average one-second measurements.",11,SUB)
    finish("main" if pair else "uniform" if layouts[0]==UNIFORM else "disaggregate")


def legend(y, note="Lower latency is better"):
    for x,l in [(32,UNIFORM),(282,SPLIT)]:
        box(x,y-7,19,14,COLORS[l],2)
        text(x+28,y,l,12,COLORS[l],True)
    text(1167,y,note,11,SUB,False,"right")


def tails():
    board(542,"3.2     /     DURING GENERATION     /     BAILIAN CODER",
          "Uniform leads at P90. Disaggregate leads at P99.",
          "Each bar shows a percentile of 2,326,054 gaps per layout, starting with token 2 to token 3. The first gap is excluded.")
    legend(172)
    data=read("quantiles")
    text(32,216,"TPOT (ms)",11,SUB,True)
    for tick in range(0,101,20):
        y=454-2.16*tick
        line(90,y,1168,y)
        text(78,y,str(tick),10,SUB,False,"right")
    for i,q in enumerate([50,75,90,95,97,99,99.9]):
        mid=165+153*i
        for j,l in enumerate(COLORS):
            v,=[float(r["tpot_ms"]) for r in data if r["layout"]==l and float(r["percentile"])==q]
            x=mid-25+j*50
            box(x-21,454-v*2.16,42,v*2.16,COLORS[l],2)
            text(x,439-v*2.16,f"{v:.1f}",11,COLORS[l],True,"center")
        text(mid,475,f"P{q}",12,INK,True,"center")
    text(32,517,"At P99, 99% of the observed gaps are at or below the bar. The two runs use the same requests through completion.",11,SUB)
    finish("tails")


def paired_handoff():
    u,d=read("paired_handoff")
    board(660,"3.3     /     BAILIAN CODER     /     ONE MATCHED REQUEST",
          "Why did token 2 arrive later on Disaggregate 1P3D?",
          f"Request {u['id']}   ·   {int(u['prompt']):,} input tokens   ·   Both runs reused {int(u['cached']):,} prefix tokens. Times start when the client sends the request.")
    for x,label in [(363,"Token 1 received"),(701,"First gap"),(1058,"Token 2 received")]:
        text(x,176,label,13,INK,True,"center")
    for i,r in enumerate((u,d)):
        y=252+i*125
        c=COLORS[r["layout"]]
        text(32,y-13,r["layout"],13,c,True)
        text(32,y+17,"Same GPU" if not i else "Two GPUs",11,SUB)
        first,gap=float(r["ttft_ms"]),float(r["gap_ms"])
        for mid,ms,gpu in [(363,first,r["prefill_gpu"]),(1058,first+gap,r["decode_gpu"])]:
            box(mid-106,y-44,212,88,PALE[c])
            text(mid,y-15,f"GPU {gpu}",11,c,True,"center")
            text(mid,y+14,f"{ms:,.1f} ms",15,INK,True,"center")
        art.flow(481,939,y,c)
        text(705,y-22,f"{gap:,.1f} ms",17,OLD if i else c,True,"center")
        text(705,y+24,"The KV cache is already on GPU 0." if not i else
             "Wait for space, copy KV, then decode.",11,SUB,False,"center")
    line(32,451,1168,451)
    text(32,484,"Inside the first gap on Disaggregate 1P3D",15,INK,True)
    wait,copy=float(d["router_ms"]),float(d["copy_ms"])
    for x,w,label,ms,c in [
        (32,369,"Wait for decode memory",wait,OLD),
        (416,303,"Copy KV over NVLink",copy,P),
        (734,434,"Other scheduling, decode and delivery",gap-wait-copy,HOST)]:
        box(x,512,w,82,PALE[c])
        text(x+w/2,535,label,12,c,True,"center")
        text(x+w/2,568,f"{ms:,.1f} ms",15,INK,True,"center")
    text(32,630,"This request had the median first gap among the 45 requests that waited for decode memory in 1P3D. The arrows show order only.",11,SUB)
    finish("paired_handoff")


def handoffs():
    board(837,"3.3     /     DISAGGREGATE 1P3D     /     BAILIAN CODER",
          "Disaggregate 1P3D only    /    When did token 2 stall?",
          "Both colors show the same 1P3D run. Each dot represents a request. Read down a column to compare waits and copies.")
    data=read("handoff_times")
    demand=[r for r in read("replay") if r["layout"]==SPLIT]
    t=art.vals(data,"trace_s")/60
    waits=art.vals(data,"capacity_wait").astype(bool)
    assert waits.sum()==45 and waits[t>=26].sum()==40
    for x,c,s in [(193,D,"2,803 found space right away"),(531,OLD,"45 waited for space")]:
        box(x,165,16,12,c,2)
        text(x+24,171,s,11,c,True)
    text(1168,171,"40 of 45 waits in the last four minutes",11,OLD,True,"right")
    for j,(label,unit,key,y,h,lim,ticks) in enumerate([
        ("Workload","requests / s","requests",205,93,(0,2.6),[0,1,2]),
        ("Token 1 to 2","seconds","gap_ms",334,132,(0,6),[0,2,4,6]),
        ("Wait for space","seconds","router_ms",493,132,(0,6),[0,2,4,6]),
        ("NVLink copy","ms","copy_ms",651,92,(0,14),[0,6,12])]):
        text(30,y+h/2-12,label,12,INK,True)
        text(30,y+h/2+11,unit,10.5,SUB)
        a=art.fig.add_axes([193/1200,1-(y+h)/art.height,970/1200,h/art.height])
        a.set(xlim=(0,30),ylim=lim)
        a.set_axisbelow(True)
        a.axvspan(26,30,color=PALE[OLD],zorder=0)
        for sp in a.spines.values():sp.set_visible(False)
        a.set_xticks(range(0,31,5))
        a.set_yticks(ticks,[f"{v:,}" for v in ticks])
        a.tick_params(length=0,labelsize=10,labelbottom=j in (0,3))
        a.grid(color="#d7e1eb",lw=.65)
        if not j:
            a.bar((art.vals(demand,"start_s")+10)/60,art.vals(demand,key)/20,width=.31,color=P)
        else:
            v=art.vals(data,key)/(1000 if j in (1,2) else 1)
            for mask,c in [(~waits,D),(waits,OLD)]:
                a.scatter(t[mask],v[mask],s=15 if c==OLD else 5,color=c,alpha=.9 if c==OLD else .33,lw=0)
    text(678,788,"Scheduled arrival (minutes into replay)",12,SUB,False,"center")
    text(32,819,"Router wait and copy time both contribute to the first gap. The 18 replies that ended at token 1 appear only in the workload.",11,SUB)
    finish("handoffs")


WORKLOAD_METRICS = [
    ("ttft_p50_ms","↓ TTFT","ms",".0f"),
    ("token2_p50_ms","↓ Token 2","ms since send",".0f"),
    ("tpot_p99_ms","↓ P99 TPOT","ms / token",".1f"),
    ("first_to_last_p50_ms","↓ First to last","token time (s)",".2f"),
]


def workload_header():
    for i,(_,title,unit,_) in enumerate(WORKLOAD_METRICS):
        text(449+i*138,234,title,11.5,INK,True)
        if i==3:
            text(449+i*138,257,unit,11.5,INK,True)
        else:
            text(449+i*138,259,unit,10,SUB)
    text(1084,245,"Which is faster?",12,INK,True,"center")


def workload_bars(case,y,limits):
    for i,(key,_,_,fmt) in enumerate(WORKLOAD_METRICS):
        limit=limits[i]
        x=449+138*i
        for k,l in enumerate(COLORS):
            v=float(RUN[case,l][key])/(1000 if key=="first_to_last_p50_ms" else 1)
            assert 0<=v<=limit
            yy=y-20+40*k
            box(x,yy-8,70,16,"#eaf0f4",2)
            box(x,yy-8,70*v/limit,16,COLORS[l],1)
            text(x+119,yy,format(v,fmt),11,COLORS[l],True,"right")


def workload_outcomes(y,outcomes):
    for dy,(color,label,metrics) in zip((-28,28),outcomes):
        box(1007,y+dy-25,159,50,PALE[color])
        text(1086,y+dy-10,label,11.5,color,True,"center")
        text(1086,y+dy+10,metrics,10,color,False,"center")


def synthetic():
    board(908,"4.1     /     SYNTHETIC WORKLOADS",
          "What if 15 requests arrive in one second instead of ten?",
          "Each run has 270 requests in three minutes. The last two rows use the same requests in the same order. Only arrival times change.")
    legend(168,"↓   Lower is better for all four latency measures")
    arrivals=read("synthetic_arrivals")
    cases=[
        ("prompt","Long prompts","8,192 in · 128 out","Even spacing"),
        ("generation","Long replies","512 in · 1,024 out","Even spacing"),
        ("even","Mixed · even","576 tokens out","15 spread over 10 s"),
        ("burst","Mixed · bursts","576 tokens out","15 in 1 s, then 9 s idle")]
    text(32,245,"Workload",12,INK,True)
    text(202,234,"Scheduled arrivals",12,INK,True)
    text(202,259,"First 20 s · 1 s bins",10.5,SUB)
    for x,c,desc in [(202,P,"8,192 input tokens"),(431,art.GOLD,"512 input tokens")]:
        box(x,190,13,10,c,1)
        text(x+21,195,desc,10.5,c,True)
    text(32,195,"One block per request",10.5,SUB,True)
    workload_header()
    for j,(case,name,detail,timing) in enumerate(cases):
        y=345+j*132
        line(32,y-66,1168,y-66)
        text(32,y-27,name,12.5,INK,True)
        text(32,y,detail,10.5,SUB)
        text(32,y+25,timing,10.5,SUB)
        bins=[r for r in arrivals if r["case"]==case]
        assert len(bins)==20 and sum(int(r["long_inputs"])+int(r["short_inputs"]) for r in bins)==30
        base=y+30
        for t in [0,5,10,15,20]:
            x=202+10.5*t
            line(x,base-77,x,base,LINE,.7)
            text(x,base+15,f"{t}s" if t==20 else str(t),9.5,SUB,False,"center")
        line(202,base,412,base)
        for r in bins:
            x=202+float(r["second"])*10.5
            blocks=[P]*int(r["long_inputs"])+[art.GOLD]*int(r["short_inputs"])
            for k,c in enumerate(blocks):
                box(x+1,base-5*(k+1),8.5,4.4,c,.45)
        if case=="burst":
            for x in (207,312):
                text(x,base-85,"15",10,INK,True,"center")
        else:
            text(307,base-44,"1–2 requests / s",10.5,SUB,False,"center")
        workload_bars(case,y,(2400,2500,60,15))
        if case=="even":
            box(1007,y-39,159,78,PALE[D])
            text(1086,y-13,"1P3D",13,D,True,"center")
            text(1086,y+14,"All four metrics",10.5,D,False,"center")
        elif case=="generation":
            box(1007,y-44,159,88,PALE[HOST])
            text(1086,y-23,"Similar duration",11.5,INK,True,"center")
            text(1086,y+2,"Token 1  ·  1P3D",10.5,D,True,"center")
            text(1086,y+25,"Token 2  ·  Uniform",10.5,U,True,"center")
        else:
            outcomes = ([(D,"1P3D","TTFT, token 2, P99"),(U,"Uniform","First to last")]
                        if case=="prompt" else
                        [(U,"Uniform","TTFT and token 2"),(D,"1P3D","P99 and first to last")])
            workload_outcomes(y,outcomes)
    line(32,807,1168,807)
    text(32,833,"Mixed requests alternate 8,192 and 512 input tokens. Both schedules repeat every 10 seconds, averaging 1.5 requests per second.",11,SUB)
    text(32,861,"First to last token time includes the gap between tokens 1 and 2 and excludes TTFT. For long replies, the difference is 0.25 s over about 14 s.",11,SUB)
    text(32,889,"Compare bars within each column. P99 TPOT measures gaps after token 2. Other bars show medians across all 270 requests.",11,SUB)
    finish("synthetic")


def public_scenarios():
    cases=[("window45","45–50 min"),("window84","84–89 min"),
           ("half","0.5×"),("reference","1×"),("fast","1.5×"),("fast_repeat","1.5× repeat")]
    board(1230,"4.2     /     PUBLIC TRACE     /     BAILIAN CODER",
          "At 1.5×, Uniform delivers tokens 1 and 2 sooner",
          "1P3D keeps P99 TPOT lower in all six comparisons. Its first token arrives sooner in the first four rows.")
    legend(168,"↓   Lower is better for all four latency measures")
    arrivals=read("public_arrivals")
    box(32,190,13,10,P,1)
    text(53,195,"Scheduled requests per 10 seconds",10.5,P,True)
    text(340,195,"All timelines use the same axes. Blank space after the bars falls outside the replay window.",10.5,SUB)
    text(32,245,"Workload",12,INK,True)
    text(202,234,"Scheduled arrivals",12,INK,True)
    text(202,259,"Requests / 10 s",10.5,SUB)
    workload_header()
    for j,(case,name) in enumerate(cases):
        y=345+j*132+(44 if j>=2 else 0)
        if j==2:
            box(32,y-108,1136,40,PALE[HOST],4)
            text(48,y-88,"Minutes 62–67    /    The same 472 requests at three arrival rates. We repeated 1.5× in reverse launch order.",11.5,INK,True)
        if j==4:
            art.ax.add_patch(art.FancyBboxPatch((19,y-66),1162,264,
                boxstyle="round,pad=0,rounding_size=12",facecolor="none",edgecolor=OLD,linewidth=1.8))
        else:
            line(32,y-66,1168,y-66)
        run=RUN[case,SPLIT]
        duration=int(run["duration_s"])
        n=int(run["arrivals"])
        text(32,y-26,name,12.5,INK,True)
        text(32,y,f"{n} in {duration} s",10.5,SUB)
        text(32,y+24,f"{n/duration:.2f} requests / s",10.5,SUB)
        bins=[r for r in arrivals if r["case"]==case]
        assert [int(r["start_s"]) for r in bins]==list(range(0,duration,10))
        assert sum(int(r["requests"]) for r in bins)==n
        base=y+32
        for t in (0,200,400,600):
            x=214+t/3
            line(x,base-80,x,base,LINE,.7)
            text(x,base+16,f"{t}s" if t==600 else str(t),9.5,SUB,False,"center")
        for v in (0,16,32):
            line(214,base-2.5*v,414,base-2.5*v,LINE,.7)
            text(206,base-2.5*v,str(v),9.5,SUB,False,"right")
        for r in bins:
            h=2.5*int(r["requests"])
            assert 0<=h<=80
            art.ax.add_patch(art.Rectangle((214+int(r["start_s"])/3,base-h),2.8,h,color=P,lw=0))
        workload_bars(case,y,(600,800,90,18))
        if case in ("fast","fast_repeat"):
            outcomes=[(U,"Uniform","TTFT, token 2, duration"),(D,"1P3D","P99 TPOT")]
        elif case=="window45":
            box(1007,y-49,159,98,PALE[HOST])
            text(1086,y-27,"Similar duration",11.5,INK,True,"center")
            text(1086,y,"Uniform · Token 2",10.5,U,True,"center")
            text(1086,y+27,"1P3D · TTFT and P99",10.5,D,True,"center")
            continue
        else:
            outcomes=[(U,"Uniform","Token 2 and duration"),(D,"1P3D","TTFT and P99 TPOT")]
        workload_outcomes(y,outcomes)
    gaps=[float(RUN[c,SPLIT]["first_gap_p99_ms"])/1000 for c in ("fast","fast_repeat")]
    text(32,1143,f"See 4.3    /    In the two outlined runs, the P99 gap from token 1 to token 2 reached {gaps[0]:.1f} s and {gaps[1]:.1f} s on 1P3D.",11.5,OLD,True)
    text(32,1177,"Duration means first to last token time. In the first row it was similar on both layouts, differing by just 0.04 s.",11,SUB)
    text(32,1206,"P99 TPOT measures gaps after token 2. The other three measures are medians across requests, including late completions.",11,SUB)
    finish("public")


def center(x,y,s,size=12,c=INK,b=True):
    text(x,y,s,size,c,b,"center")


def right(x,y,s,size=12,c=INK,b=True):
    text(x,y,s,size,c,b,"right")


def rect(x,y,w,h,c):
    art.ax.add_patch(art.Rectangle((x,y),w,h,facecolor=c,edgecolor="none"))


def capacity_timeline():
    cohort=read("capacity_timeline")
    checks=sorted((r for r in cohort if r["check_s"]),key=lambda r:float(r["check_s"]))
    example=next(i for i,r in enumerate(checks) if r["id"]=="22178")
    times=np.array([float(r["check_s"]) for r in checks])
    blocked=np.array([r["waited"]=="1" for r in checks])
    avail=np.array([int(r["available"]) for r in checks])
    required=np.array([int(r["required"]) for r in checks])
    gaps=np.array([float(r["gap_ms"]) for r in checks])
    assert np.all(blocked==(avail<required))
    early=np.median(avail[times<40])
    late=np.median(avail[(times>=160)&(times<200)])
    # Count only measured requests, from the first failed check to GPU assignment.
    queue=[(float(r[key]),delta) for r in checks if r["waited"]=="1"
           for key,delta in (("check_s",1),("assigned_s",-1))]
    qtime,delta=np.array(sorted(queue)).T
    q=np.cumsum(delta)
    assert q.max()==19 and q[-1]==0 and blocked.sum()==98 and max(times)<240
    assert len(checks)==471 and round(qtime[0])==146
    board(962,'4.3    /    FULL REPLAY     /     DISAGGREGATE 1P3D AT 1.5×',
          'At 146 seconds, new replies begin to queue for decode space',
          'Bailian Coder  ·  472 scheduled requests in 200 s. One ended at token 1. The other 471 needed a decode GPU.')
    for x,col,label in [(35,P,'Scheduled arrivals'),(285,D,'Found space immediately'),(598,OLD,'Had to wait for space')]:
        box(x,162,13,12,col,2)
        text(x+22,168,label,11,col,True)
    right(1167,168,'Each dot represents one handoff.',10.5,SUB,False)
    x0,wd=195,710
    def X(t):return x0+t*wd/240
    xR=933
    def aside(y,title,desc,c):
        text(xR,y,title,12,c,True)
        for i,l in enumerate(desc):text(xR,y+27+22*i,l,10.5,SUB)
    for j,(top,h,vmax,ticks,title,unit) in enumerate([
            (221,92,18,[0,9,18],'Workload','Requests / 5 s'),
            (356,131,100000,[0,50000,100000],'Available KV','Best GPU, slots'),
            (537,95,20,[0,10,20],'Decode queue','Requests waiting'),
            (686,136,0,[100,1000,10000,30000],'First gap','Token 1 to 2')]):
        def Y(v):
            return top+h-h*((np.log10(v)-2)/np.log10(300) if j==3 else v/vmax)
        text(32,top+h/2-13,title,12,INK,True)
        text(32,top+h/2+13,unit,10.5,SUB)
        if j==3:text(32,top+h/2+34,'Log scale',10,SUB)
        rect(X(200),top,X(240)-X(200),h,'#f1f5f9')
        for t in range(0,241,40):
            art.ax.plot([X(t),X(t)],[top,top+h],lw=.65,c=LINE,zorder=1.3)
            if j==3:center(X(t),top+h+21,str(t),10.5,SUB,False)
        for v in ticks:
            art.ax.plot([X(0),X(240)],[Y(v),Y(v)],lw=.7,c=LINE,zorder=1.3)
            label= {100:'0.1 s',1000:'1 s',10000:'10 s',30000:'30 s'}[v] if j==3 else (str(v//1000)+'k' if v>=1000 else str(v))
            right(x0-10,Y(v),label,10,SUB,False)
        if j==0:
            counts=np.histogram([float(r['trace_s']) for r in cohort],bins=np.arange(0,201,5))[0]
            assert counts.max()<=vmax and counts.sum()==472
            for i,n in enumerate(counts):rect(X(i*5)+1,Y(n),X(5)-X(0)-2,top+h-Y(n),P)
            aside(top+6,'Arrivals end at 200 s',['Some requests reach','decode later, after their','parent or prefill finishes.'],P)
            center(X(qtime[0]),204,'First wait · 146 s',10.5,OLD)
            center(X(220),204,'Drain',10,SUB)
        elif j==2:
            art.ax.step(X(np.r_[0,qtime,240]),Y(np.r_[0,q,0]),where='post',lw=1.7,c=OLD)
            art.ax.fill_between(X(np.r_[0,qtime,240]),Y(np.r_[0,q,0]),top+h,step='post',color=OLD,alpha=.09)
            aside(top+6,'Up to 19 waiting',['98 of 471 handoffs waited.','At 1×, all 471 found space','on the first check.'],OLD)
        else:
            values=avail if j==1 else gaps
            for flag,col in [(False,D),(True,OLD)]:
                mask=blocked==flag
                art.ax.scatter(X(times[mask]),Y(values[mask]),s=10,c=col,alpha=.78,linewidth=0,zorder=3)
            art.ax.scatter(X(times[example]),Y(values[example]),s=98,edgecolor=INK,facecolor='none',linewidth=1.35,zorder=4)
            if j==1:
                aside(top+4,'Space runs low',['Best of three GPUs after','reservations. Median free',f'slots fell from {early:,.0f} in',f'the first 40 s to {late:,.0f} in','seconds 160–200.'],D)
            else:
                aside(top+8,'Token 2 can take seconds',['The circled request had',f'{avail[example]:,} slots available and',f'needed {required[example]:,}. Its first',f'gap lasted {gaps[example]/1000:.2f} s.'],OLD)
        art.ax.plot([X(qtime[0])]*2,[top,top+h],c=OLD,lw=1.15,ls='--',zorder=2.5)
    center(X(120),873,'Seconds from replay start',11.5,INK)
    line(32,897,1167,897)
    text(32,918,'Dots use the time of the first routing check after token 1. The queue counts requests waiting for a GPU with enough KV slots.',10.5,SUB)
    text(32,942,'The two circles mark request 22178. At 1.5×, the P99 first gap rose to 26.2 s while P99 NVLink copy time stayed near 9 ms.',10.5,SUB)
    finish('capacity_timeline')


def capacity_example():
    reference,fast,uniform=read("capacity_example")
    assert [r["run"] for r in (reference,fast,uniform)]==["E1_B","case_fast_B","case_fast_A512"]
    uniform_gap=float(uniform["gap_ms"])
    board(658,'4.3    /    ONE REPLY     /     DISAGGREGATE 1P3D',
          'Where did the 26 seconds between tokens 1 and 2 go?',
          'Bailian Coder  ·  Request 22178  ·  13,874 input tokens  ·  The same 472 requests replayed in 300 s and 200 s.')
    text(32,169,'Prefill returns token 1',13,P,True)
    right(1168,169,'Decode returns token 2',13,D)
    art.flow(237,953,169,HOST)
    center(593,154,'First gap',11,SUB)
    for x,label,desc,col in [(305,'Wait for a GPU','Enough space for the full KV',OLD),(548,'Copy KV','GPU to GPU via NVLink',D),(791,'Other work','Setup, scheduling and token 2',HOST),(1059,'First gap','Sum of the three parts',INK)]:
        center(x,215,label,13,col)
        center(x,242,desc,10.5,SUB,False)
    for i,(label,d) in enumerate([('1×',reference),('1.5×',fast)]):
        y=305+102*i
        gap,wait,copy=(float(d[k]) for k in ("gap_ms","router_ms","copy_ms"))
        rest=gap-wait-copy
        assert rest>0
        text(32,y-10,label,17,INK,True)
        text(32,y+17,['300 s replay','200 s replay'][i],11,SUB)
        for x,v,col in [(305,wait,OLD),(548,copy,D),(791,rest,HOST),(1059,gap,INK)]:
            box(x-104,y-36,208,72,PALE.get(col,'#e9eff6'))
            center(x,y,f'{v:,.2f} ms',15,col)
        for x,s in [(426,'+'),(670,'+'),(926,'=')]:center(x,y,s,18,SUB)
    box(32,480,1136,92,PALE[OLD])
    text(52,509,f'{100*wait/gap:.1f}% of the first gap was spent waiting for decode space.',15,OLD,True)
    text(52,545,'All three decode GPUs initially lacked room after reservations. The copy could start only when one GPU could fit the request.',11.5,INK)
    text(32,604,f'Uniform 512 delivered token 2 just {uniform_gap:.2f} ms after token 1 for this request at 1.5×. Both stages ran on the same GPU.',11,SUB)
    text(32,632,'This is one slow reply. Across all 471 handoffs at 1.5×, the median first gap was 158 ms and P99 was 26.2 s. Values are rounded.',11,SUB)
    finish('capacity_example')


def capacity_decisions():
    decisions=read("capacity_decisions")
    need=int(decisions[0]["required"])
    assert need==13888
    board(747,'4.3    /    THE ROUTING DECISION     /     DISAGGREGATE 1P3D AT 1.5×',
          'Why could none of the three decode GPUs take this reply?',
          'Request 22178 needs 13,888 KV slots on one GPU. The router leaves space for replies that are still growing.')
    text(32,169,'13,874 prompt tokens  +  token 1',12,INK,True)
    art.flow(335,391,169)
    text(410,169,'Round up to 16-slot pages',12,INK,True)
    art.flow(653,709,169)
    text(729,169,'868 pages  =  13,888 slots required',12,OLD,True)
    for i,stage in enumerate(("wait","decode")):
        choices={r["gpu"]:{k:int(r[k]) for k in ("free","headroom","available","fit")}
                 for r in decisions if r["stage"]==stage}
        x=32+i*579
        col=[OLD,D][i]
        box(x,202,557,55,PALE[col])
        text(x+15,229,['After token 1','26.014 seconds later'][i],13,col,True)
        right(x+541,229,['No GPU fits','GPU 3 fits'][i],12,col)
        text(x+14,284,'KV slots available after reservations',11,SUB)
        start=x+96; scale=365/23000
        for j,dev in enumerate(('1','2','3')):
            s=choices[dev]
            av=s['available']
            assert (av>=need)==s['fit']
            y=345+j*64
            text(x+14,y,'GPU '+dev,12,INK,True)
            rect(start,y-12,365,24,'#edf2f6')
            if av:rect(start,y-12,av*scale,24,D if s['fit'] else HOST)
            right(x+541,y,f'{av:,}',12,D if s['fit'] else INK)
        lim=start+need*scale
        art.ax.plot([lim,lim],[326,497],ls='--',lw=1.5,c=OLD)
        center(lim,309,'Needs 13,888',10.5,OLD)
        s=choices['3']
        box(x,516,557,95,'#f3f7fa')
        text(x+14,540,'GPU 3',11.5,INK,True)
        text(x+14,569,f'{s["free"]:,} free  −  {s["headroom"]:,} reserved  =  {s["free"]-s["headroom"]:,} available',12,col,True)
        text(x+14,592,['Too little room to start the copy.','The router selects GPU 3. The NVLink copy takes 8.51 ms.'][i],10.5,SUB)
    text(32,648,'One GPU must hold the entire prompt cache. The router cannot combine free slots across devices.',13,INK,True)
    text(32,686,'Free slots account for both observed KV use and pending allocations. The router also reserves 8,192 slots plus 384 per live request,',11,SUB)
    text(32,712,'including the new request. These bars show what the router can allocate under that policy. A zero does not mean physical memory is full.',11,SUB)
    finish('capacity_decisions')


def pressure():
    board(658,"4.3     /     DECODE CAPACITY     /     BAILIAN CODER, MINUTES 62–67",
          "At 1.5×, the wait for decode space reaches seconds",
          "Each run has 471 replies that continue past token 1. The first gap includes waiting for space, copying KV and generating token 2.")
    legend(168)
    cases=[("half","0.5×"),("reference","1×"),("fast","1.5×"),("fast_repeat","1.5× repeat")]
    text(32,218,"P99 first gap (ms)    ·    Logarithmic scale",13,INK,True)
    text(1168,218,"Output during replay (tokens / s)",13,INK,True,"right")
    for tick in [10,100,1000,10000]:
        y=438-45*(np.log10(tick)-1)
        text(84,y,f"{tick:,}",10,SUB,False,"right")
        line(96,y,602,y)
    for tick in [0,500,1000,1500,2000]:
        y=438-.092*tick
        text(688,y,f"{tick:,}",10,SUB,False,"right")
        line(698,y,1168,y)
    for i,(case,label) in enumerate(cases):
        for col,mid in enumerate([158+127*i,757+117*i]):
            text(mid,462,label,11,INK,True,"center")
            for j,l in enumerate(COLORS):
                r=RUN[case,l]
                x=mid-25+j*50
                t=float(r["output_s" if col else "first_gap_p99_ms"])
                h=.092*t if col else 45*(np.log10(t)-1)
                if col:
                    box(x-19,438-h,38,h,COLORS[l],2)
                else:
                    art.ax.scatter(x,438-h,s=65,color=COLORS[l],zorder=3)
                text(x,423-h,f"{t:,.0f}",10,COLORS[l],True,"center")
    line(32,493,1168,493)
    text(32,520,"Inside Disaggregate 1P3D",12,D,True)
    for j,(name,key) in enumerate([("Requests waiting for space","capacity_waits"),
                                    ("P99 router wait (ms)","shared_ms_p99"),
                                    ("P99 NVLink copy (ms)","copy_ms_p99")]):
        y=553+32*j
        text(32,y,name,11.5,INK)
        for i,(case,label) in enumerate(cases):
            x=487+189*i
            if j==0:text(x,520,label,11,SUB,True,"center")
            v=float(RUN[case,SPLIT][key])
            text(x,y,f"{v:,.0f}" if not j or v>100 else f"{v:.2f}",11.5,D,True,"center")
    finish("capacity")


if __name__=="__main__":
    overview()
    replay()
    for layout in COLORS:
        replay((layout,))
    tails()
    paired_handoff()
    handoffs()
    synthetic()
    public_scenarios()
    pressure()
    capacity_timeline()
    capacity_example()
    capacity_decisions()
