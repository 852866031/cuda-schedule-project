"""Render the figures beside this script using only the included CSVs, NumPy and Matplotlib."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
INK, SUB, LINE = "#162f49", "#435e74", "#d4e0e8"
P, D, U = "#2266ae", "#007666", "#694e9b"
OLD, HOST, GOLD = "#b34723", "#536d83", "#ac6713"
PALE = {P:"#e7f1fd", D:"#def4ed", OLD:"#fff0e6", U:"#f1edfb", HOST:"#eff4f7", GOLD:"#fcf0d9"}
PIN, DYN = "Session Pin Routing", "Dynamic Routing"
plt.rcParams.update({"font.family":"Lato" if any(x.name=="Lato" for x in font_manager.fontManager.ttflist) else "DejaVu Sans",
                     "text.color":INK, "axes.labelcolor":SUB, "xtick.color":SUB, "ytick.color":SUB})

def rows(name, **where):
    with (HERE / (name+".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k,v in where.items())]

def vals(data, key):
    return np.array([float(r[key]) for r in data])

def board(h, label, title, sub):
    global ax, fig, height
    height = h
    fig = plt.figure(figsize=(12,h/100))
    ax = fig.add_axes([0,0,1,1], xlim=(0,1200), ylim=(h,0))
    ax.axis("off")
    text(32,28,label,10,D,True)
    text(32,70,title,20,INK,True)
    text(32,109,sub,12,SUB)
    line(32,137,1168,137)

def text(x,y,s,size=12,c=INK,bold=False,ha="left"):
    return ax.text(x,y,s,fontsize=size,color=c,weight="bold" if bold else "normal",
                   ha=ha,va="center",linespacing=1.3)

def line(x,y,xx,yy,c=LINE,w=1):
    ax.plot([x,xx],[y,yy],color=c,lw=w,solid_capstyle="round",zorder=0)

def box(x,y,w,h,c,r=8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=c,edgecolor="none"))

def node(x,y,w,h,title,desc,c):
    box(x,y,w,h,PALE[c])
    text(x+w/2,y+h*.33,title,13,c,True,"center")
    text(x+w/2,y+h*.69,desc,11,INK,False,"center")

def flow(x,xx,y,c=SUB):
    ax.annotate("",xy=(xx,y),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",lw=1.55,
                color=c,mutation_scale=14,shrinkA=0,shrinkB=0))

def finish(name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for t in ax.texts:
        bb=t.get_window_extent(renderer)
        if bb.x0<0 or bb.x1>1200 or bb.y0<0 or bb.y1>height:
            print("Check edges", name, t.get_text())
    fig.savefig(HERE / (name+".png"), dpi=165, facecolor="white")
    plt.close(fig)

def roles():
    board(598,"MOTIVATION     /     FOUR FULL MODEL REPLICAS",
          "Which GPU reads the next prompt?",
          "Prefill reads the input and returns token 1. Decode produces token 2 and the rest of the reply.")
    for j,(label,detail,roles) in enumerate([
        ("Uniform","Pick one of four GPUs","UUUU"),
        ("Disaggregate 1P3D","One reader, three generators","PDDD"),
        ("Disaggregate 2P2D","Two readers, two generators","PPDD")]):
        y=170+113*j
        text(32,y+24,label,15,INK,True)
        text(32,y+58,detail,11,SUB)
        for i,r in enumerate(roles):
            color,role={"U":(U,"Prefill + Decode"),"P":(P,"Prefill"),"D":(D,"Decode")}[r]
            x=325+i*214
            box(x,y,201,82,PALE[color])
            text(x+100,y+23,f"GPU {i}",10,SUB,True,"center")
            text(x+100,y+55,role,13,color,True,"center")
    line(32,501,1168,501)
    text(32,529,"Uniform",12,U,True)
    text(220,529,"One GPU keeps the prompt cache and finishes the same reply.",12)
    text(32,567,"Disaggregate",12,D,True)
    text(220,567,"One prefill GPU sends the prompt cache to one decode GPU for each continuing reply.",12)
    finish("roles")

def coverage():
    board(615,"1.1     /     CACHE COVERAGE",
          "Incomplete transfers bring prompt work back to decode",
          "An 8,192-token prompt arrives while eight replies stream on GPU 3. Each small block represents 256 input positions.")
    for j,(name,sub,hit) in enumerate([("Partial handoff","6,144 cached",24),("Full handoff","8,192 cached",32)]):
        y=184+89*j
        text(32,y,name,13,INK,True)
        text(32,y+26,sub,11,SUB)
        for i in range(32):
            box(246+19*i,y-1,16,27,D if i<hit else OLD,2)
        text(884,y,"2,048 recomputed tokens" if j==0 else "0 recomputed tokens",13,OLD if not j else D,True)
        text(884,y+27,"+ token 1 on decode",11,SUB)
    line(32,340,1168,340)
    text(32,378,"Typical longest pause in an existing reply",15,INK,True)
    text(1168,378,"Median across trials   ·   lower is better",11,SUB,False,"right")
    trials=rows("coverage",transfer="Original")
    for j,(count,color) in enumerate([(6144,OLD),(8192,D)]):
        g=[r for r in trials if float(r["cached_positions"])==count]
        ms=np.median(vals(g,"peak_pause_ms"))
        y=436+j*61
        text(32,y,["Partial","Full"][j],13,color,True)
        text(132,y,f"{len(g)} trials",11,SUB)
        box(246,y-13,ms*4.72,26,color,3)
        text(262+ms*4.72,y,f"{ms:.1f} ms",13,color,True)
    line(32,546,1168,546)
    text(32,577,"Original transfer path, grouped by observed coverage. The two groups include different submission delays.",11,SUB)
    finish("coverage")

def handoff():
    board(515,"1.1     /     PAGE OWNERSHIP",
          "What does decode need before it can start?",
          "A 4,138-token example. The original host cache stores groups of 256. The direct copy uses 16-token GPU pages.")
    for y,name,c in [(177,"Original path",OLD),(337,"Full transfer",D)]:
        text(32,y,name,14,c,True)
        settings=([("Store whole chunks","16 × 256 positions"),("Look up on decode","At most 4,096 from this store"),("Compute the rest","At least 42 prompt tokens")]
                  if c==OLD else [("Hold source pages","258 full pages + 10 positions"),("Copy and confirm","259 pages, 4,138 valid tokens"),("Allow decode","Process token 1 only")])
        for j,(a,b) in enumerate(settings):
            x=32+397*j
            node(x,y+26,340,85,a,b,c)
            if j<2:flow(x+350,x+386,y+69)
    line(32,311,1168,311)
    text(32,484,"Illustration for a fresh prompt. The original lookup can return fewer positions if a write is still in progress.",11,SUB)
    finish("handoff")

def paths():
    board(633,"1.2     /     TRANSFER SETUPS",
          "Three ways to deliver the same prompt cache",
          "One new request moves from GPU 0 to GPU 3. Eight other replies are already running on GPU 3.")
    for x,s in [(32,"METHOD"),(307,"CACHE PATH"),(889,"EIGHT EXISTING REPLIES")]:
        text(x,174,s,10,SUB,True)
    for i,(name,detail,c) in enumerate([("Host staging","Two copies",HOST),("Async NVLink","Direct GPU read",D),
                                        ("Paused NVLink","Direct GPU read",OLD)]):
        y=208+116*i
        text(32,y+24,name,14,c,True)
        text(32,y+56,detail,11,SUB)
        node(307,y,124,78,"GPU 0","Prefill",P)
        node(721,y,124,78,"GPU 3","Decode",D)
        if not i:
            node(478,y,196,78,"Host RAM","Pinned buffer",HOST)
            flow(438,470,y+39)
            flow(680,714,y+39)
        else:
            flow(446,705,y+43,c)
            text(575,y+20,"NVLink",12,c,True,"center")
            text(575,y+65,"Paged copy kernel",10,SUB,False,"center")
        text(889,y+23,"Keep generating" if i!=2 else "Wait for the copy",13,D if i!=2 else OLD,True)
        text(889,y+55,["Host worker copies KV","Separate CUDA stream","Pause at a step boundary"][i],11,SUB)
    line(32,553,1168,553)
    text(32,591,"New reply in every setup",12,INK,True)
    text(305,591,"GPU 3 waits for the full cache before it processes token 1 to produce token 2.",12,SUB)
    finish("paths")

def transfer():
    board(775,"1.2     /     TRANSFER UNDER LOAD",
          "Pausing decode helps the new reply at a cost to ongoing replies",
          "Medians of five trials per cell. Each column has its own scale in milliseconds. Shorter bars are better.")
    xcols=[328,615,902]
    for x,label,sub in zip(xcols,["Device copy","New reply","Existing replies"],
                           ["GPU work to move KV","Token 1 to token 2","Typical longest pause"]):
        text(x,178,label,14,INK,True)
        text(x,205,sub,11,SUB)
    text(32,178,"Input size",14,INK,True)
    text(32,205,"Tokens",11,SUB)
    for j,n in enumerate([4138,8192,16384]):
        y=257+151*j
        text(32,y+42,f"{n:,}",14,INK,True)
        for i,(r,c) in enumerate(zip(rows("transfer",series="Paged kernel",input_tokens=n),[HOST,D,OLD])):
            yy=y+i*42
            text(121,yy,r["mode"],12,c,True)
            for x,k,m in zip(xcols,["copy_ms","first_gap_ms","peak_pause_ms"],[430,560,38]):
                v=float(r[k])
                box(x,yy-8,180,16,"#eff3f6",2)
                box(x,yy-8,max(1.5,180*v/m),16,c,1)
                text(x+256,yy,f"{v:.2f}" if k=="copy_ms" else f"{v:.1f}",12,c,True,"right")
        line(32,y+117,1168,y+117)
    text(32,708,"Each trial uses the median of eight streams’ longest gaps, measured from 200 ms before token 1 to 1 s after it.",11,SUB)
    text(32,742,"Device copy is part of the new reply’s gap. Host staging includes both transfers. NVLink uses a single paged kernel.",11,SUB)
    finish("transfer")


def routing():
    board(634,"1.3     /     ROUTING SETUPS",
          "When is the decode GPU chosen?",
          "Example for Disaggregate 1P3D. GPU 0 always handles prefill. GPUs 1, 2 and 3 can all continue a reply.")
    for i,(name,c) in enumerate([(PIN,OLD),(DYN,D)]):
        y=177+i*185
        text(32,y,name,15,c,True)
        if not i:
            steps=[("At arrival","Session fixes GPU 2"),("GPU 0 reads input","Returns token 1"),
                   ("Join GPU 2’s queue","Wait there if full"),("Transfer to GPU 2","Continue generation")]
        else:
            steps=[("At arrival","Send to GPU 0"),("GPU 0 reads input","Returns token 1"),
                   ("Check GPUs 1, 2, 3","Reserve a GPU that fits"),("Transfer to that GPU","Continue generation")]
        for j,(title,desc) in enumerate(steps):
            x=32+j*292
            node(x,y+30,258,90,title,desc,P if j==1 else c)
            if j!=3:flow(x+263,x+286,y+75)
        text(32,y+148,["GPU 2 is illustrative. Later turns of that session use the same destination even if another GPU has room.",
                       "If none fits, a shared queue holds the request. The oldest request that fits gets the next available space."][i],11,SUB)
    line(32,545,1168,545)
    text(32,575,"Uniform and prefill selection",12,INK,True)
    text(340,575,"Session Pin fixes a replica. Dynamic Routing estimates prefix reuse, prompt work and load.",11,SUB)
    text(32,607,"Both split policies",12,INK,True)
    text(340,607,"Decode waits for the full KV copy. Existing streams keep running.",11,SUB)
    finish("routing")

def route_results():
    board(788,"1.3     /     DISAGGREGATE 1P3D     /     BAILIAN CODER",
          "Where did the wait go?",
          "Matched 30-minute replays. The first panel counts requests waiting inside each engine. The second follows each handoff.")
    text(32,180,"Mean number of requests waiting per GPU",15,INK,True)
    for j,(policy,c) in enumerate([(PIN,OLD),(DYN,D)]):
        x=304+445*j
        text(x,222,policy,13,c,True)
        for i,r in enumerate(rows("devices",layout="1P3D",routing=policy)):
            y=264+i*44
            if not j:text(32,y,"GPU "+str(i)+"   /   "+("Prefill" if not i else "Decode"),12,INK,True)
            v=float(r["mean_waiting"])
            box(x,y-9,302,18,"#edf3f6",2)
            box(x,y-9,max(1.3,302*v/8),18,c,1)
            text(x+367,y,f"{v:.2f}",12,c,True,"right")
    text(32,444,"The shared queue outside the engines averaged 0.044 requests under Dynamic Routing.",11,SUB)
    line(32,474,1168,474)
    text(32,514,"Prompt ready to decode space reserved",15,INK,True)
    text(1168,514,"2,848 handoffs per policy   ·   milliseconds",11,SUB,False,"right")
    for j,(title,key) in enumerate([("Median","p50"),("Mean","mean"),("90th percentile","p90"),("99th percentile","p99"),("Mean copy¹","copy")]):
        x=425+j*182
        text(x,566,title,11,SUB,True,"right")
        for i,r in enumerate(rows("replays",layout="1P3D")):
            y=611+i*49
            c=[OLD,D][i]
            if not j:text(32,y,r["routing"],13,c,True)
            v=float(r["copy_mean_ms" if key=="copy" else "ready_to_reserved_"+key+"_ms"])
            text(x,y,f"{v:,.2f}" if key=="copy" else f"{v:,.1f}",14,c,True,"right")
    line(32,698,1168,698)
    text(32,728,"The reservation interval includes dispatch and waiting for space. Each request is followed through completion.",11,SUB)
    text(32,760,"¹ The copy starts after space is reserved and is measured separately. Engine queues above average 1,800 one-second samples.",11,SUB)
    finish("routing_results")

def balance():
    board(707,"1.4     /     GPU ALLOCATION     /     DYNAMIC ROUTING",
          "Two decode GPUs left little room for new handoffs",
          "30-minute Bailian replay. Each bar averages all 1,800 one-second samples for one GPU. Blue is prefill and green is decode.")
    for x,title,sub in [(32,"Assignment","GPU and role"),(282,"Busy time","Kernel active, %"),(580,"Active KV","GiB of roughly 19.4 GiB"),(893,"Waiting","Requests in the engine")]:
        text(x,173,title,13,INK,True)
        text(x,200,sub,11,SUB)
    for a,layout in enumerate(["1P3D","2P2D"]):
        y=245+a*214
        text(32,y,"Disaggregate "+layout,13,INK,True)
        for i,r in enumerate(rows("devices",layout=layout,routing=DYN)):
            yy=y+39+i*39
            c=P if r['role']=='P' else D
            text(32,yy,"GPU "+str(i)+"   /   "+("Prefill" if c==P else "Decode"),12,c,True)
            for x,key,scale in [(282,"busy_pct",100),(580,"kv_gib",20),(893,"waiting",55)]:
                val=float(r["mean_"+key])
                box(x,yy-8,176,16,"#ecf1f5",2)
                box(x,yy-8,max(val/scale*176,1),16,c,1)
                text(x+248,yy,f"{val:.1f}%" if scale==100 else f"{val:.2f}",12,c,True,"right")
        line(32,y+187,1168,y+187)
    text(32,678,"A prompt can stay on prefill while it waits for a decode destination. The separate shared queue is shown in the timelines.",11,SUB)
    finish("balance")

def timeline(layout):
    data=rows("timeline",layout=layout)
    sec=vals(data,"start_s")/60+1/6
    dev=rows("devices",layout=layout,routing=DYN)
    board(1530,"1.4     /     BAILIAN CODER     /     DYNAMIC ROUTING",
          "Disaggregate "+layout+"     /     "+("One prefill GPU, three decode GPUs" if layout=="1P3D" else "Two prefill GPUs, two decode GPUs"),
          "20-second bins over the same 2,866 scheduled requests. Each GPU has its own cache row. Time zero follows warm-up.")
    def panel(y,key,label,unit,c,top,marks,marknames=None,bars=False,log=False,h=66):
        a=fig.add_axes([.223,1-(y+h)/height,.737,h/height])
        v=vals(data,key)
        if key=="ttft_median_ms":v/=1000
        if log:a.set_yscale("log")
        a.set(xlim=(0,30),ylim=(0 if not log else .05,top))
        a.set_axisbelow(True)
        for s in a.spines.values():s.set_visible(False)
        text(32,y+h/2-11,label,11.7,c,True)
        text(32,y+h/2+12,unit,10.2,SUB)
        a.tick_params(length=0,labelsize=10,pad=5)
        a.set_xticks(range(0,31,5))
        a.set_yticks(marks,marknames or [str(m) for m in marks])
        a.grid(color="#d8e3eb",lw=.7)
        a.tick_params(labelbottom=log)
        if bars:a.bar(sec,v,width=.31,color=c,linewidth=0)
        else:
            a.plot(sec,v,c=c,lw=1.7)
            if not log:a.fill_between(sec,0,v,color=c,alpha=.11)
        if log:
            a.minorticks_off()
            a.set_xlabel("Minutes into the measured replay",fontsize=11,labelpad=9)
    text(32,169,"Scheduled workload",14,INK,True)
    panel(195,"arrivals_s","Requests","arrivals / s",HOST,2.5,[0,2],bars=True)
    panel(279,"input_tokens_s","Input demand","tokens / s",P,16000,[0,15000],["0","15k"],True)
    panel(363,"requested_output_tokens_s","Output demand","tokens / s",D,3000,[0,2500],["0","2.5k"],True)
    text(32,473,"Active KV cache on each GPU",14,INK,True)
    text(1150,473,"Each pool holds 19.3–19.4 GiB",11,SUB,False,"right")
    for i,r in enumerate(dev):
        p=r['role']=='P'
        panel(505+i*86,f"gpu{i}_kv_gib",f"GPU {i}   /   "+("Prefill" if p else "Decode"),"GiB",P if p else D,20,[0,10,20])
    text(32,877,"Where work accumulates",14,INK,True)
    text(1150,877,"These counts can overlap. Read each row separately.",11,SUB,False,"right")
    for i,(key,title,scale,c) in enumerate([("waiting_for_decode","Awaiting decode",50,OLD),
                 ("held_by_prefill","Held on prefill",50,P),("prefill_engine_queue","Prefill queue",360,HOST)]):
        panel(906+89*i,key,title,"requests",c,scale,[0,scale])
    text(32,1200,"Client wait by scheduled arrival",14,INK,True)
    panel(1230,"ttft_median_ms","Median first token","seconds, log scale",U,620,[.1,1,10,100,500],log=True,h=132)
    text(32,1457,"Demand uses requested lengths. The decode queue counts requests still waiting for a destination, outside vLLM.",11,SUB)
    text(32,1490,"Held requests still have KV on prefill. First-token delay starts at actual send and includes replies that finished after minute 30.",11,SUB)
    finish("timeline_"+layout.lower())

def budgets():
    board(465,"1.5     /     UNIFORM     /     DYNAMIC ROUTING",
          "Smaller chunks reduce long pauses but delay the first token",
          "Bailian Coder, four mixed GPUs. The budget covers all prompt and decode tokens in one scheduling step.")
    for x,s in [(32,"Latency, ms"),(471,"2,048 tokens per step"),(830,"512 tokens per step")]:
        text(x,176,s,13,INK,True)
    for j,(title,k,m) in enumerate([("Median time to first token","ttft_p50_ms",350),("99th percentile to first token","ttft_p99_ms",2100),
                                  ("Median time to second token","token2_p50_ms",350),("99th percentile of later gaps","later_p99_ms",135)]):
        y=227+j*49
        text(32,y,title,12,INK)
        for i,(lay,c) in enumerate([("Uniform 2048",HOST),("Uniform 512",U)]):
            v=float(rows("replays",layout=lay,routing=DYN)[0][k])
            x=471+i*359
            box(x,y-9,200,18,PALE[c],1)
            box(x,y-9,200*v/m,18,c,1)
            text(x+289,y,f"{v:,.1f}",12,c,True,"right")
    line(32,408,1168,408)
    text(32,437,"Compare bars within each row. Later gaps start at token 2 to token 3. Both configurations delivered about 1,277 tokens/s.",11,SUB)
    finish("uniform")

if __name__ == "__main__":
    roles()
    handoff()
    coverage()
    paths()
    transfer()
    routing()
    route_results()
    balance()
    for config in ["1P3D","2P2D"]:
        timeline(config)
    budgets()
