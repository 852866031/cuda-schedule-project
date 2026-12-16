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
    board(943,"PART 3     /     BAILIAN CODER     /     DYNAMIC ROUTING",
          "How the two layouts compare over 30 minutes",
          "Qwen3-8B on four A100s   ·   2,866 scheduled arrivals per layout   ·   Each pair of bars starts at zero and has its own scale.")
    legend(171,"↓   Lower is better          ↑   Higher is better")
    metrics=[
        ("Median TTFT","Request sent to token 1","ttft_p50_ms","ms",1),
        ("Median first gap","Token 1 to token 2","first_gap_p50_ms","ms",1),
        ("Median time to token 2","Request sent to token 2","token2_p50_ms","ms",1),
        ("P90 TPOT","90th percentile of later gaps","tpot_p90_ms","ms",1),
        ("P99 TPOT","99th percentile of later gaps","tpot_p99_ms","ms",1),
        ("Avg TPOT per reply","Includes the first gap","avg_tpot_mean_ms","ms",2),
        ("Median time to last token","Request sent to final token","e2e_p50_ms","s",2),
        ("Output rate","Tokens delivered during replay","output_s","tokens/s",0),
        ("Time to finish remaining work","After minute 30","drain_s","s",0)]
    for i,(title,subtitle,key,unit,precision) in enumerate(metrics):
        row,col=divmod(i,3)
        x,y=212+388*col,238+238*row
        if not col:
            line(32,y-36,1168,y-36)
        else:
            line(x-194,y-17,x-194,y+181)
        arrow="↑" if key=="output_s" else "↓"
        text(x,y,f"{arrow}  {title}",13,INK,True,"center")
        text(x,y+27,subtitle,11,SUB,False,"center")
        values=[float(RUN["main",l][key])/(1000 if key=="e2e_p50_ms" else 1) for l in COLORS]
        base=y+181
        line(x-151,base,x+151,base,LINE,1.3)
        for center,v,c in zip([x-78,x+78],values,COLORS.values()):
            h=107*v/max(values)
            box(center-49,base-h,98,h,c,2)
            text(center,base-h-16,f"{v:,.{precision}f} {unit}",12,c,True,"center")
    line(32,916,1168,916)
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


def handoffs():
    board(837,"3.3     /     DISAGGREGATE 1P3D     /     BAILIAN CODER",
          "The longest first gaps cluster near the end of the replay",
          "Each dot is one of 2,848 handoffs. A request waits for capacity when no decode GPU can reserve enough KV space.")
    data=read("handoff_times")
    demand=[r for r in read("replay") if r["layout"]==SPLIT]
    t=art.vals(data,"trace_s")/60
    waits=art.vals(data,"capacity_wait").astype(bool)
    assert waits.sum()==45 and waits[t>=26].sum()==40
    for x,c,s in [(193,D,"Space available immediately"),(531,OLD,"Waited for capacity")]:
        box(x,165,16,12,c,2)
        text(x+24,171,s,11,c,True)
    text(1168,171,"40 of 45 waits in the last four minutes",11,OLD,True,"right")
    for j,(label,unit,key,y,h,lim,ticks) in enumerate([
        ("Workload","requests / s","requests",205,93,(0,2.6),[0,1,2]),
        ("First gap","ms  ·  log scale","gap_ms",334,132,(60,8000),[100,1000,5000]),
        ("Router wait","ms  ·  log scale","router_ms",493,132,(.01,10000),[.1,10,1000]),
        ("NVLink copy","ms","copy_ms",651,92,(0,14),[0,6,12])]):
        text(30,y+h/2-12,label,12,INK,True)
        text(30,y+h/2+11,unit,10.5,SUB)
        a=art.fig.add_axes([193/1200,1-(y+h)/art.height,970/1200,h/art.height])
        if j in (1,2):
            a.set_yscale("log")
            a.minorticks_off()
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
            v=art.vals(data,key)
            for mask,c in [(~waits,D),(waits,OLD)]:
                a.scatter(t[mask],v[mask],s=15 if c==OLD else 5,color=c,alpha=.9 if c==OLD else .33,lw=0)
    text(678,788,"Scheduled arrival (minutes into replay)",12,SUB,False,"center")
    text(32,819,"Router wait and copy time both contribute to the first gap. The 18 replies that ended at token 1 appear only in the workload.",11,SUB)
    finish("handoffs")


def scenarios(public=False):
    if public:
        cases=[("window45","45–50 min","415 requests"),("window84","84–89 min","431 requests"),
               ("half","0.5×","600 seconds"),("reference","1×","300 seconds"),
               ("fast","1.5×","200 seconds"),("fast_repeat","1.5× repeat","Order reversed")]
        board(965,"4.2     /     PUBLIC TRACE     /     BAILIAN CODER",
              "At higher load the first token also arrives later on 1P3D",
              "The first two rows replay different five-minute windows. The last four replay the same 472 requests from minutes 62–67.")
    else:
        cases=[("prompt","Long prompts","8,192 in · 128 out"),("generation","Long replies","512 in · 1,024 out"),
               ("even","Mixed · even","15 every 10 s"),("burst","Mixed · bursts","15 in the first second")]
        board(729,"4.1     /     SYNTHETIC WORKLOADS",
              "Bursts change which layout starts replies sooner",
              "Each run has 270 arrivals in three minutes. The two mixed runs use identical requests with different arrival times.")
    legend(167)
    cols=[("ttft_p50_ms","Median TTFT","ms",600 if public else 2400),
          ("token2_p50_ms","Median token 2","ms since send",800 if public else 2500),
          ("tpot_p99_ms","P99 TPOT","ms per token",90 if public else 60),
          ("e2e_p50_ms","Median finish","seconds since send",18 if public else 15)]
    text(32,221,"Workload",13,INK,True)
    for i,(_,title,unit,_) in enumerate(cols):
        text(259+232*i,209,title,12,INK,True)
        text(259+232*i,234,unit,10.5,SUB)
    for j,(case,name,detail) in enumerate(cases):
        y=301+98*j+(40 if public and j>=2 else 0)
        if public and j==2:
            box(32,y-89,1136,37,PALE[HOST],4)
            text(48,y-70,"Minutes 62–67    /    Same requests at three arrival rates, with a second 1.5× run",11.5,INK,True)
        line(32,y-48,1168,y-48)
        text(32,y-13,name,13,INK,True)
        text(32,y+15,detail,11,SUB)
        for i,(key,_,_,limit) in enumerate(cols):
            x=259+i*232
            for k,l in enumerate(COLORS):
                v=float(RUN[case,l][key])/(1000 if key=="e2e_p50_ms" else 1)
                assert 0<=v<=limit
                yy=y-16+32*k
                box(x,yy-8,140,16,"#edf3f6",2)
                box(x,yy-8,140*v/limit,16,COLORS[l],2)
                fmt=[".0f",".0f",".1f",".2f"][i]
                text(x+202,yy,format(v,fmt),11.5,COLORS[l],True,"right")
    line(32,y+49,1168,y+49)
    if public:
        note="Each row uses one run per layout. At 1.5× we ran the pair again in reverse order. Both runs include late completions."
    else:
        note="Mixed requests alternate 8,192 and 512 input tokens with 576 output tokens. Bursts repeat every ten seconds."
    text(32,y+77,note,11,SUB)
    text(32,y+105,"Compare bars within a column. P99 TPOT measures gaps after token 2. All other columns show medians across requests.",11,SUB)
    finish("public" if public else "synthetic")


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
    handoffs()
    scenarios()
    scenarios(public=True)
    pressure()
