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

def contents():
    board(586,"TABLE OF CONTENTS     /     QWEN3-8B     /     FOUR A100 GPUs",
          "When does disaggregation help the user?",
          "Start with nine requests, choose a setup, replay a real workload and test how the answer changes with demand.")
    sections=[
        (P,"Motivation","Demonstration   ·   Why disaggregate prefill and decode?",
         "Eight replies, one new prompt and the wait between tokens 1 and 2."),
        (D,"Choose the best PD setup","How do we keep decode running during a handoff?",
         "Complete KV transfers, NVLink, routing and the split of four GPUs."),
        (U,"Full workload replay\nand measurement","How do Uniform 512 and Disaggregate 1P3D compare?",
         "30 minutes of Bailian Coder   ·   Startup, streaming pauses and throughput."),
        (OLD,"Explore workload shape\nfor Uniform/Disaggregate","What changes with prompt length, bursts and arrival rate?",
         "Synthetic workloads and public trace windows   ·   The same two setups.")]
    for i,(c,title,question,detail) in enumerate(sections):
        y=155+107*i
        box(32,y,1136,93,PALE[c])
        box(48,y+20,53,53,c,8)
        text(74.5,y+46.5,f"{i+1:02}",15,"white",True,"center")
        text(122,y+46.5,title,15,c,True)
        text(450,y+31,question,13,INK,True)
        text(450,y+63,detail,11.5,SUB)
    finish("contents")


def first_gap():
    data=rows("first_gap")
    events={r["event"]:float(r["ms_since_token_1"]) for r in data}
    keys=["token_1","send_decode","reserved","submitted","copy_done","received","admitted","token_2"]
    times=[events[k] for k in keys]
    gap=times[-1]
    copy=float(next(r for r in data if r["event"]=="peer_copy")["gpu_duration_ms"])
    steps=[r for r in data if r["event"]=="schedule"]
    admitted=next(r for r in steps if int(r["batch_size"])==9)
    assert np.isclose(gap,interference_median("1P3D",8192,"first_gap_ms"))
    board(1036,"WHY DISAGGREGATE?     /     DISAGGREGATE 1P3D     /     8,192 INPUT TOKENS",
          f"Why a {copy:.2f} ms NVLink copy comes with a {gap:.1f} ms first gap",
          "The clock starts when request 9 receives token 1 from GPU 0. GPU 3 is already generating eight replies.")
    x=lambda ms: 224+898*ms/gap
    text(32,171,"Workload",13,INK,True)
    text(224,171,"Token 1 received",11,P,True)
    text(1122,171,"Token 2 received",11,P,True,"right")
    text(32,198,"Request 9",11,P,True)
    line(x(0),198,x(gap),198,P,2)
    ax.scatter([x(0),x(gap)],[198,198],s=54,color=P)
    text(32,243,"Requests 1–8",11,D,True)
    text(32,264,"Tokens received",10,SUB)
    for i in range(8):
        tokens=[float(r["ms_since_token_1"]) for r in data if r["event"]=="ongoing_token" and int(r["detail"])==i+1]
        y=222+i*8
        line(x(0),y,x(gap),y,"#e6eef1")
        ax.vlines([x(t) for t in tokens],y-3,y+3,color=D,lw=2.5)
    text(32,313,"GPU 3 batches",11,INK,True)
    text(32,336,"Start time (ms)",10,SUB)
    for i,r in enumerate(steps):
        t=float(r["ms_since_token_1"])
        c=D if int(r["batch_size"])==8 else U
        box(x(t)-28,297,56,28,c,4)
        text(x(t),311,f"#{i+1}",11,"white",True,"center")
        text(x(t),340,f"{t:.1f}",11,c,True,"center")
        line(x(t),350,x(t),373,LINE)
    text(32,390,"Request 9",11,INK,True)
    text(32,411,"Elapsed time (ms)",10,SUB)
    colors=[HOST,P,HOST,GOLD,OLD,U,D]
    for i,(a,b,c) in enumerate(zip(times,times[1:],colors)):
        box(x(a),373,x(b)-x(a)-1,33,c,1)
        text((x(a)+x(b))/2,389,chr(65+i),10,"white",True,"center")
    for t in [0,10,20,30,40,50,60,70,80,gap]:
        text(x(t),424,f"{t:g}" if t!=gap else f"{t:.1f}",10,SUB,False,"center")
    text(221,459,"Batches 1–4   ·   Eight ongoing replies",11,D,True)
    text(1122,459,"Batches 5–7   ·   Request 9 joins the eight",11,U,True,"right")
    line(32,483,1168,483)
    for xx,s in [(32,"Stage"),(330,"Duration"),(474,"Ends at"),(600,"What happens on the way to token 2")]:
        text(xx,512,s,12,INK,True)
    descriptions=[
        ("Submit request","The client sends token 1 and the prompt to the decode server."),
        ("Reserve KV pages","Batch 1 is already set. GPU 3 reserves pages during batch 2 scheduling."),
        ("Start the transfer","The worker submits the copy to a background thread."),
        ("Copy KV",f"NVLink takes {copy:.2f} ms of this interval. The rest is software overhead."),
        ("Notice completion","The worker checks the copy after batch 3 has been scheduled."),
        ("Join a batch","Batch 4 is scheduled before the result is processed. Batch 5 adds request 9."),
        ("Return token 2",f"The forward pass takes {float(admitted['gpu_duration_ms']):.1f} ms. The client also waits for the result.")]
    for i,((title,desc),c) in enumerate(zip(descriptions,colors)):
        y=555+i*47
        line(32,y-23,1168,y-23)
        box(32,y-14,28,28,c,4)
        text(46,y,chr(65+i),11,"white",True,"center")
        text(74,y,title,12,INK,True)
        text(330,y,f"{times[i+1]-times[i]:.1f} ms",12,c,True)
        text(474,y,f"{times[i+1]:.1f} ms",11,SUB)
        text(600,y,desc,10.5,INK)
    box(32,880,1136,83,PALE[U])
    text(53,904,"Why the extra scheduling cycles?",13,U,True)
    text(53,936,"vLLM can schedule the next batch before it reads the previous result. The scheduler learns that KV is ready through that result.",11,INK)
    text(32,994,"Trial 1 of 3, the median first gap. Batch times mark scheduling starts. The scheduler records admission during batch 5.",10.5,SUB)
    text(32,1017,"GPU durations overlap the intervals above. Time after admission includes processing and delivery, which the logs cannot fully separate.",10.5,SUB)
    finish("first_gap")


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

def slo_metrics():
    board(493,"MOTIVATION     /     SLO METRICS",
          "How long does the user wait between tokens?",
          "Example workload   ·   One request, five output tokens. Each dot marks a client send or receive event.")
    stamps=[0,100,160,190,230,260]
    points=[80+4*t for t in stamps]
    for i,(left,right) in enumerate(zip(points,points[1:])):
        c=[P,OLD,D,D,D][i]
        line(left,242,right,242,c,3)
        text((left+right)/2,218,f"{stamps[i+1]-stamps[i]} ms",12,c,True,"center")
    for i,x in enumerate(points):
        text(x,168,f"Token {i}" if i else "Send",13,INK,True,"center")
        ax.scatter(x,242,s=92,facecolor=INK,edgecolor="white",lw=1.5,zorder=3)
        text(x,268,f"{stamps[i]} ms",11,SUB,False,"center")
    for i,(x,xx) in enumerate(zip(points,points[1:])):
        c=[P,OLD,D,D,D][i]
        left,right=x+3,xx-3
        ax.plot([left,left,right,right],[288,298,298,288],color=c,lw=1.6)
    text(280,321,"Time to first token (TTFT)",13,P,True,"center")
    text(600,321,"First gap",13,OLD,True,"center")
    text(920,321,"TPOT",13,D,True,"center")
    text(460,366,"Avg TPOT",14,U,True,"right")
    ax.plot([480,480,1120,1120],[356,367,367,356],color=U,lw=1.6)
    text(800,394,"(60 + 30 + 40 + 30) ÷ 4 = 40 ms per token",14,U,True,"center")
    box(32,427,1136,48,PALE[D])
    text(55,451,"Focus   ·   P90 and P99 TPOT",13,D,True)
    text(364,451,"We pool the green gaps across replies, starting with token 2 to token 3.",12,INK)
    finish("slo_metrics")


def mixed_batch():
    board(516,"WHY DISAGGREGATE?     /     UNIFORM     /     GPU 3",
          "How chunked prefill fits a new prompt into a running batch",
          "The scheduler splits the new prompt into chunks. Each step combines one chunk with eight ongoing replies.")
    steps=rows("prefill_steps")
    budget=int(steps[0]["layout"].split()[-1])
    total=int(steps[0]["prompt_tokens"])
    decode=int(steps[0]["decode_tokens"])
    assert len(steps)==5 and sum(int(r["prefill_tokens"]) for r in steps)==total
    box(32,155,307,50,PALE[P])
    text(185,180,f"Prompt size   {total:,} tokens",14,P,True,"center")
    box(349,155,819,50,PALE[HOST])
    text(758,180,f"{budget:,} tokens per step   −   {decode} decode tokens   =   up to {budget-decode:,} prompt tokens per chunk",14,INK,True,"center")
    text(32,277,"Requests 1–8",13,D,True)
    text(32,302,"Decode",11,SUB)
    text(32,361,"Request 9",13,P,True)
    text(32,386,"Prefill",11,SUB)
    text(32,433,"New reply",12,INK,True)
    for i,step in enumerate(steps):
        x=205+194*i
        n=int(step["prefill_tokens"])
        assert int(step["decode_tokens"])==decode and int(step["batch_requests"])==9
        text(x+91,235,f"Step {i+1}",12,INK,True,"center")
        box(x,258,182,56,PALE[D],6)
        for j in range(decode):
            box(x+12+j*20,269,17,15,D,2)
        text(x+91,299,"1 token each",10.5,D,True,"center")
        text(x+91,329,"+",15,SUB,True,"center")
        box(x,344,182,57,PALE[P],6)
        text(x+91,360,f"Chunk {i+1}",10.5,P,False,"center")
        text(x+91,383,f"{n:,} tokens",12,P,True,"center")
        text(x+91,433,"Token 1" if i==4 else "Waiting",12,P if i==4 else SUB,i==4,"center")
    line(32,460,1168,460)
    full,tail=divmod(total,budget-decode)
    text(32,488,f"{total:,} input tokens = {full} × {budget-decode:,} + {tail}",13,P,True)
    text(1168,488,"Each column is one batch. Request 9 gets its first token after the last chunk.",12,SUB,False,"right")
    finish("mixed_batch")


def stream_pause():
    board(747,"WHY DISAGGREGATE?     /     UNIFORM     /     2,048 TOKENS PER STEP",
          "One new prompt makes eight replies pause together",
          "Each green mark is a token the client received. The eight requests already in the batch share GPU 3 with request 9.")
    arrivals=rows("token_arrivals")
    steps=rows("prefill_steps")
    def xpos(ms):
        return 160+(ms+200)*.8
    text(32,178,"Workload",12,INK,True)
    line(160,178,xpos(0),178,LINE,2)
    line(701,178,1120,178,LINE,2)
    text(240,162,"8 replies streaming",10,SUB,False,"center")
    ax.scatter(xpos(0),178,marker="D",s=54,color=OLD)
    text(xpos(0)+18,176,"Request 9 arrives with 8,192 input tokens",12,OLD,True)
    for tick in range(-200,1001,200):
        x=xpos(tick)
        line(x,202,x,618,LINE)
        text(x,638,f"{tick:,}",11,SUB,False,"center")
    ax.plot([xpos(0)]*2,[185,618],color=OLD,lw=1.3,ls="--",zorder=1)
    text(32,215,"Decode batch",12,D,True)
    for j in range(8):
        y=249+33*j
        ts=vals([r for r in arrivals if int(r["reply"])==j+1],"relative_ms")
        k=np.argmax(np.diff(ts))
        left,right=xpos(ts[k]),xpos(ts[k+1])
        if not j:
            text((left+right)/2,214,f"{ts[k+1]-ts[k]:.0f} ms pause",12,OLD,True,"center")
            ax.annotate("",xy=(left,230),xytext=(right,230),
                        arrowprops=dict(arrowstyle="<->",lw=1.2,color=OLD,shrinkA=0,shrinkB=0))
        box(left,y-13,right-left,26,PALE[OLD],0)
        text(32,y,f"Request {j+1}",11,INK,True)
        line(160,y,1120,y,"#edf2f5")
        ax.vlines(xpos(ts),y-10,y+10,color=D,lw=1.9,zorder=3)

    # The first mixed schedule and first client receipt bound the interval.
    # Subsequent schedules can overlap in-flight work, so they are not GPU boundaries.
    start=float(steps[0]["schedule_start_ms"])
    ts=vals([r for r in arrivals if r["reply"]=="9"],"relative_ms")
    left,right=xpos(start),xpos(ts[0])
    line(32,509,1168,509)
    text(32,545,"New request",12,P,True)
    text(32,581,"Request 9",11,INK,True)
    box(left,565,right-left,32,PALE[P],3)
    ax.vlines(left,554,601,color=P,lw=2)
    text(left+8,540,f"First prefill step scheduled   +{start:.1f} ms",11,P,True)
    text((left+right)/2,581,f"Waiting for token 1   ·   {len(steps)} prefill chunks",12,P,True,"center")
    ax.vlines(xpos(ts),568,594,color=D,lw=2.3,zorder=3)
    ax.vlines(right,554,568,color=D,lw=1.5)
    text(right,540,f"Token 1 received   +{ts[0]:.1f} ms",11,D,True,"center")
    text(640,668,"Milliseconds relative to the arrival of request 9",12,SUB,False,"center")
    line(32,686,1168,686)
    text(32,713,"GPU 3   ·   Qwen3-8B   ·   Trial 3 of 3. Orange marks the longest pause. Blue spans the first prefill scheduling decision to token 1.",11,SUB)
    finish("stream_pause")


def interference_median(layout,n,key):
    data=rows("interference",layout=layout,prompt_tokens=str(n))
    assert len(data)==3
    return np.median(vals(data,key))


def chunking():
    board(525,"WHY DISAGGREGATE?     /     CHUNKED PREFILL",
          "A smaller step gives each reply more chances to advance",
          "The same 8,192 input tokens share a GPU with eight replies. Each step spends eight tokens on decode, one per reply.")
    for j,(budget,c) in enumerate([(2048,P),(512,U)]):
        y=179+158*j
        layout=f"Uniform {budget}"
        data=rows("interference",layout=layout,prompt_tokens="8192")
        schedule,={r["gpu3_prompt_tokens_by_step"] for r in data}
        chunks=list(map(int,schedule.split()))
        assert sum(chunks)==8192 and max(chunks)==budget-8
        text(32,y,f"Uniform {budget:,}",14,c,True)
        text(261,y,f"{budget:,} − 8 = {chunks[0]:,} prompt tokens per full step",12,INK,True)
        text(1168,y,f"{len(chunks)} steps",14,c,True,"right")
        width=(1136-5*(len(chunks)-1))/len(chunks)
        for i,n in enumerate(chunks):
            x=32+i*(width+5)
            box(x,y+24,width,40,c if i<len(chunks)-1 else PALE[c],4)
            text(x+width/2,y+44,f"{n:,}",11,"white" if i<len(chunks)-1 else c,True,"center")
        peak=interference_median(layout,8192,"peak_ms")
        ttft=interference_median(layout,8192,"ttft_ms")
        text(32,y+94,f"Existing replies     Peak pause   {peak:.1f} ms",12,D,True)
        text(625,y+94,f"New request     Time to first token   {ttft:.1f} ms",12,OLD,True)
        line(32,y+124,1168,y+124)
    text(32,491,"Each box is one scheduling step. Numbers count prompt tokens, including the smaller final chunk. Box width does not show time.",11,SUB)
    finish("chunking")


def isolation():
    board(1360,"WHY DISAGGREGATE?     /     FIXED GPU PLACEMENT",
          "Moving prefill off GPU 3 keeps the eight replies flowing",
          "GPU 3 generates all eight replies. Uniform reads the new prompt on GPU 3. Both Disaggregate layouts read it on another GPU.")
    layouts=[("Uniform 2048","Uniform 2,048",P),("Uniform 512","Uniform 512",U),
             ("1P3D","Disaggregate 1P3D",D),("2P2D","Disaggregate 2P2D",GOLD)]
    for x,(_,name,c) in zip([118,354,580,861],layouts):
        box(x,162,19,12,c,2)
        text(x+28,168,name,11,c,True)
    sizes=[0,512,2048,4096,8192,16384]
    panels=[
        ("peak_ms","Requests 1–8    /    Peak pause (ms)","Longest gap in each ongoing reply",250,50),
        ("ttft_ms","Request 9    /    Time to first token (ms)","From sending the request to receiving token 1",2000,500),
        ("first_gap_ms","Request 9    /    First gap (ms)","From receiving token 1 to receiving token 2",120,30),
        ("time_to_token_2_ms","Request 9    /    Total time to second token (ms)","From sending the request to receiving token 2    ·    TTFT + first gap",2000,500)]
    for row,(key,title,desc,limit,step) in enumerate(panels):
        top=216+264*row
        base=top+195
        text(32,top,title,14,INK,True)
        text(1168,top,desc,11,SUB,False,"right")
        for tick in range(0,limit+1,step):
            y=base-148*tick/limit
            text(86,y,f"{tick:,}",10,SUB,False,"right")
            line(96,y,1168,y)
        for i,n in enumerate(sizes):
            center=185+i*178
            if not n and row:
                box(center-67,base-86,134,24,"white",3)
                text(center,base-74,"No new request",10,SUB,False,"center")
                continue
            text(center,base+21,f"{n:,}" if n else "No arrival",11,INK,True,"center")
            for j,(layout,_,c) in enumerate(layouts):
                value=interference_median(layout,n,key)
                h=148*value/limit
                x=center+(j-1.5)*38
                box(x-15,base-h,30,h,c,1)
                label=f"{value:.1f}" if value<1000 else f"{value:.0f}"
                text(x,base-h-11,label,9,c,True,"center")
        if row<3:line(32,base+39,1168,base+39)
    text(632,1252,"New prompt length (input tokens)   ·   Lower bars mean shorter waits",12,SUB,False,"center")
    line(32,1278,1168,1278)
    text(32,1301,"Peak pause uses the median across eight replies over two seconds. Each bar shows the median of three trials.",11,SUB)
    text(32,1331,"We add TTFT and the first gap within each trial. The median total can differ from the sum of the two medians.",11,SUB)
    finish("isolation")


def storage():
    board(764,"2.1     /     ORIGINAL STORAGE PATH",
          "How vLLM and LMCache store a 4,138-token prompt",
          "4,138 tokens = 16 full chunks of 256 tokens + 42 tokens left over")
    for i,(title,sub,c) in enumerate([("Input prompt","4,138 tokens",INK),("Prefill GPU","vLLM pages",P),
                                      ("Host RAM","LMCache MP chunks",HOST),("Decode GPU","Original lookup",D)]):
        y=189+137*i
        text(32,y,title,14,c,True)
        text(32,y+30,sub,12,SUB)
        line(32,y+87,1168,y+87)

    # Chunk numbers run left to right. The final slot shows its actual fill fraction.
    text(285,170,"Tokens 1–4,096",12,P,True)
    text(780,170,"Tokens 4,097–4,138",12,OLD,True)
    for i in range(16):
        box(285+27*i,190,24,32,P,3)
        text(297+27*i,206,str(i+1),10,"white",True,"center")
    text(285,246,"16 complete chunks, 256 tokens each",11,SUB)
    text(747,205,"+",18,INK,True,"center")
    box(780,190,350,32,PALE[OLD],3)
    box(780,190,350*42/256,32,OLD,3)
    text(809,206,"42",11,"white",True,"center")
    text(984,206,"214 unused positions",10.5,OLD,True,"center")
    text(780,246,"42 of 256 tokens in the last chunk",11,OLD,True)

    text(285,309,"Each full chunk uses 16 GPU pages",11,P,True)
    for i in range(16):box(285+21*i,332,18,25,P,2)
    text(285,382,"16 pages × 16 positions = 256 tokens",11,SUB)
    text(643,345,"× 16",15,INK,True)
    text(747,345,"+",18,INK,True,"center")
    text(780,309,"The last 42 tokens use three pages",11,OLD,True)
    for i,n in enumerate([16,16,10]):
        x=780+i*120
        box(x,330,110,30,PALE[OLD],3)
        box(x,330,110*n/16,30,OLD,3)
        text(x+55,382,f"{n} of 16 valid",10,SUB,False,"center")
    for i in range(16):
        box(285+27*i,447,24,28,HOST,2)
        box(285+27*i,584,24,28,D,2)
    text(285,502,"16 complete chunks stored in host RAM",11,INK,True)
    text(780,461,"42 tokens do not fill a chunk",12,OLD,True)
    text(780,495,"No host entry for the tail",11,SUB)
    text(285,639,"Up to 4,096 tokens available from this store",11,INK,True)
    text(780,598,"Recompute at least 42 tokens",12,OLD,True)
    text(780,632,"A pending write can leave a larger gap",11,SUB)
    text(32,725,"Fresh prompt, no local decode hit. The final chunk is enlarged to show how the 42 remaining tokens fit into GPU pages.",11,SUB)
    finish("storage")

def handoff():
    board(754,"2.1     /     FULL CACHE DELIVERY",
          "How all 4,138 prompt tokens reach decode",
          "The original host store left out the last 42 tokens. The new path copies the GPU pages containing them too.")

    def step(y,n,label,sub):
        box(32,y,36,36,INK,18)
        text(50,y+18,str(n),13,"white",True,"center")
        text(85,y+17,label,15,INK,True)
        text(85,y+49,sub,11.5,SUB)

    def pages(y):
        box(377,y,408,51,P,6)
        text(581,y+25,"KV for the first 4,096 tokens",14,"white",True,"center")
        text(813,y+25,"+",18,INK,True,"center")
        for i,n in enumerate([16,16,10]):
            x=841+i*111
            box(x,y,105,51,PALE[OLD],5)
            box(x,y,105*n/16,51,OLD,5)
            text(x+52.5*n/16,y+25,str(n),14,"white",True,"center")
        text(581,y+75,"256 full GPU pages",11.5,P,True,"center")
        text(1004,y+75,"3 more pages for the last 42 tokens",11.5,OLD,True,"center")

    step(185,1,"Prefill GPU","Returns output token 1")
    pages(176)
    line(32,288,1168,288)
    step(338,2,"Async NVLink","Copy all 259 pages")
    for x,c in [(581,P),(1004,OLD)]:
        ax.annotate("",xy=(x,414),xytext=(x,303),
                    arrowprops=dict(arrowstyle="-|>",lw=3,color=c,mutation_scale=20))
    text(793,339,"New request waits",13,INK,True,"center")
    text(793,378,"Other replies keep streaming",12,D,True,"center")
    line(32,429,1168,429)
    step(473,3,"Decode GPU","Starts after copy completes")
    pages(464)
    line(32,584,1168,584)
    box(32,607,1136,80,PALE[D])
    text(55,647,"0 prompt tokens recomputed",15,D,True)
    text(470,647,"Full prompt KV  +  output token 1",13,INK,True)
    flow(828,912,647,D)
    text(948,647,"Output token 2",14,D,True)
    text(32,722,"Orange shows valid positions in the last three pages. The final page has 10 valid positions and 6 unused slots.",11,SUB)
    finish("handoff")


def coverage():
    board(653,"2.1     /     BEFORE AND AFTER THE FIX",
          "Complete delivery avoids recomputation and long pauses",
          "An 8,192-token prompt arrives while eight replies stream on GPU 3. Each bar summarizes the existing replies.")
    for x,s in [(32,"Transfer path"),(339,"Cached tokens"),(531,"Recomputed"),(733,"Peak pause per reply (ms)")]:
        text(x,178,s,12,INK,True)
    trials=rows("coverage")
    for i,(run,hit,color,desc) in enumerate([
        ("Original",6144,OLD,"Original, partial hit"),("Original",8192,HOST,"Original, full hit"),
        ("Full transfer, first run",8192,D,"Full transfer"),("Full transfer, repeat",8192,D,"Full transfer, repeat")]):
        a=[r for r in trials if r["transfer"]==run and int(r["cached_positions"])==hit]
        v=np.median(vals(a,"peak_pause_ms"))
        y=236+i*77
        text(32,y,desc,13,color,True)
        text(32,y+25,f"{len(a)} trials",10.5,SUB)
        text(405,y+9,f"{hit:,}",13,INK,True,"center")
        text(595,y+9,f"{8192-hit:,} tokens",12,color,True,"center")
        box(733,y-2,v*2.12,22,color,2)
        text(749+v*2.12,y+9,f"{v:.1f} ms",12,color,True)
        if i==1:line(32,y+46,1168,y+46)
    line(32,536,1168,536)
    text(32,572,"Each trial takes the longest gap per reply in the next two seconds, then the median across eight replies. Bars show trial medians.",10.9,SUB)
    text(32,611,"The original trials are grouped by the cache coverage observed. All 28 trials after the fix received the complete prompt.",11,SUB)
    finish("coverage")

def history():
    board(692,"2.2     /     WHERE THE KV COMES FROM",
          "Prefill assembles the prompt. Decode gets the whole cache.",
          "The same page transfer handles new and returning sessions. A cache hit on prefill still consumes space and bandwidth on decode.")
    text(32,177,"Measured replay path",14,INK,True)
    node(32,212,314,91,"Earlier prefix","Use local GPU pages if available",P)
    node(32,324,314,91,"Host cache hit","Restore missing chunks to prefill",HOST)
    node(32,436,314,91,"New or uncached input","Compute KV on prefill",U)
    box(458,235,282,266,PALE[P])
    text(599,272,"Prefill GPU",15,P,True,"center")
    for i,(label,c) in enumerate([("Reused prefix KV",P),("Newly computed KV",U)]):
        box(479,305+64*i,240,53,c,5)
        text(599,331+64*i,label,12,"white",True,"center")
    text(599,461,"Hold all source pages",11,INK,False,"center")
    for y,yy,c in [(258,323,P),(369,344,HOST),(482,395,U)]:
        ax.annotate("",xy=(450,yy),xytext=(353,y),arrowprops=dict(arrowstyle="-|>",color=c,mutation_scale=14,lw=1.6))
    flow(749,880,363,D)
    text(815,326,"NVLink",11,D,True,"center")
    text(815,394,"Full prompt",10.5,SUB,False,"center")
    box(888,235,279,266,PALE[D])
    text(1027,272,"Decode GPU",15,D,True,"center")
    for i,(label,c) in enumerate([("Reused prefix KV",P),("Newly computed KV",U)]):
        box(907,305+64*i,240,53,c,5)
        text(1027,331+64*i,label,12,"white",True,"center")
    text(1027,461,"Private to this request",11,INK,False,"center")
    line(32,561,1168,561)
    text(32,598,"Alternative path",12,OLD,True)
    text(232,598,"Earlier KV from host RAM directly to decode, with only new KV copied from prefill.",12,INK)
    text(232,642,"Only the isolated host read was timed. The combined path was never used in the replay.",11,SUB)
    finish("history")

def paths():
    board(633,"2.2     /     TRANSFER SETUPS",
          "How each method moves the full cache from GPU 0 to GPU 3",
          "Transfer test with fresh inputs. The host method stages a new copy in pinned memory. Both NVLink methods bypass host RAM.")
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
    board(892,"2.2     /     TRANSFER UNDER LOAD",
          "We chose Async NVLink to keep existing replies moving",
          "Paused NVLink gave the new user the shortest first gap at all three input sizes. It also caused the longest pauses.")
    box(32,156,1136,86,PALE[D])
    text(53,182,"SELECTED",10,D,True)
    text(53,214,"Async NVLink",16,D,True)
    r8192={r["mode"]:r for r in rows("transfer",series="Paged kernel",input_tokens=8192)}
    def delta(key,first,second):
        return float(r8192[first][key])-float(r8192[second][key])
    text(297,182,"At 8,192 tokens, compared with Paused NVLink",11.5,SUB,True)
    text(297,214,f"Peak pause is {delta('peak_pause_ms','Paused NVLink','Async NVLink'):.1f} ms shorter",14,D,True)
    text(741,214,f"New user waits {delta('first_gap_ms','Async NVLink','Paused NVLink'):.1f} ms longer",14,INK,True)
    xcols=[362,632,902]
    for x,label,sub in zip(xcols,["KV copy (ms)","First gap (ms)","Peak pause (ms)"],
                           ["Time on the copy stream","New reply, token 1 to 2","Eight ongoing replies"]):
        text(x,280,label,14,INK,True)
        text(x,307,sub,11,SUB)
    text(32,280,"Input",14,INK,True)
    text(127,280,"Method",14,INK,True)
    text(32,307,"Tokens",11,SUB)
    text(127,307,"Full KV transfer",11,SUB)
    for j,n in enumerate([4138,8192,16384]):
        y=356+151*j
        text(32,y+42,f"{n:,}",14,INK,True)
        data=rows("transfer",series="Paged kernel",input_tokens=n)
        for i,r in enumerate(data):
            yy=y+i*42
            selected=r["mode"]=="Async NVLink"
            c={"Async NVLink":D,"Host":HOST,"Paused NVLink":OLD}[r["mode"]]
            if selected:
                box(114,yy-20,1054,40,PALE[D],5)
                box(257,yy-12,84,24,D,4)
                text(299,yy,"SELECTED",9,"white",True,"center")
            text(127,yy,r["mode"],12,c,True)
            for x,k,m in zip(xcols,["copy_ms","first_gap_ms","peak_pause_ms"],[430,560,38]):
                v=float(r[k])
                box(x,yy-8,146,16,"#e7edf2" if not selected else "#c9e7df",2)
                box(x,yy-8,max(1.5,146*v/m),16,c,1)
                if v==min(vals(data,k)):
                    ax.scatter(x+165,yy,marker="D",s=29,c=INK,zorder=3)
                text(x+251,yy,f"{v:.2f}" if k=="copy_ms" else f"{v:.1f}",12,c,True,"right")
        line(32,y+117,1168,y+117)
    ax.scatter(40,808,marker="D",s=29,c=INK)
    text(60,808,"Lowest median for that input size and metric",11,INK,True)
    text(1168,808,"Five trials per cell. Compare bar lengths within each column.",11,SUB,False,"right")
    text(32,851,"Peak pause is the median of eight replies’ longest gaps from 200 ms before the new reply’s first token to 1 s after it.",11,SUB)
    finish("transfer")


def route_examples(layout,policy,y,color):
    turns=rows("routing_example",layout=layout,routing=policy)
    assert len(turns)==3 and len({r["session"] for r in turns})==1
    for i,r in enumerate(turns):
        x=739+150*i
        p,d=r["prefill_gpu"],r["decode_gpu"]
        box(x,y-20,128,40,PALE[color],5)
        if layout.startswith("Uniform"):
            assert p==d
            label=f"GPU {p}"
        else:
            label=f"P{p}  →  D{d}"
        text(x+64,y,label,12,color,True,"center")


def uniform_policies():
    board(812,"2.3     /     UNIFORM 512     /     HOW ROUTING WORKS",
          "Which GPU gets the next turn of a conversation?",
          "Each request stays on one GPU from prefill through decode. The three columns on the right follow the same turns of session 18376.")
    text(32,173,"Policy",12,SUB,True)
    text(256,173,"How the GPU is chosen",12,SUB,True)
    for j,r in enumerate(rows("routing_example",layout="Uniform 512",routing=PIN)):
        text(803+150*j,173,"Request "+r["request"],11,SUB,True,"center")
    policies=[(PIN,OLD,"The client maps the session to one GPU.","Later turns return there even if it has a queue."),
              ("vLLM Default",P,"The API process compares four replicas.","It checks running and waiting requests and KV use."),
              (DYN,D,"The client also estimates prefix reuse per GPU.","It balances the remaining prompt work against load.")]
    for i,(name,c,main,detail) in enumerate(policies):
        y=235+i*88
        line(32,y-44,1168,y-44)
        text(32,y,name,13,c,True)
        text(256,y-13,main,11.5,INK,True)
        text(256,y+13,detail,11,SUB)
        route_examples("Uniform 512",name,y,c)
    line(32,455,1168,455)
    text(32,489,"Why did Dynamic Routing switch from GPU 3 to GPU 1?",15,INK,True)
    text(1168,489,"Lowest score wins",11,D,True,"right")
    for x,c,label in [(32,P,"New prompt work after reuse"),(352,HOST,"Load and KV pressure"),(613,GOLD,"Unfinished prompt work")]:
        box(x,517,16,11,c,2)
        text(x+24,523,label,10.5,c,True)
    text(1168,523,"Score in relative units",10.5,SUB,False,"right")
    for i,req in enumerate(("18864","19015")):
        x=32+580*i
        candidates=rows("uniform_scores",request=req)
        selected,=[r for r in candidates if r["chosen"]=="1"]
        assert float(selected["score"])==min(vals(candidates,"score"))
        text(x,565,f"Request {req}   ·   {int(selected['prompt_tokens']):,} input tokens",12,INK,True)
        text(x+535,565,"GPU "+selected["gpu"]+" selected",11,D,True,"right")
        for r in candidates:
            y=601+32*int(r["gpu"])
            if r["chosen"]=="1":box(x-5,y-15,550,30,PALE[D],3)
            text(x+3,y,"GPU "+r["gpu"],11,INK,True)
            start=x+75
            for key,c in [("new_work",P),("load_penalty",HOST),("pending_work",GOLD)]:
                w=float(r[key])*378/11000
                if w:box(start,y-8,w,16,c,0)
                start+=w
            text(x+532,y,f"{float(r['score']):,.0f}",11,INK,True,"right")
        text(x,738,["GPU 3 could reuse an estimated 992 tokens.","GPU 3 had 1,440 estimated hits but a large backlog."][i],11,SUB)
    line(32,763,1168,763)
    text(32,788,"The destinations and scores come from the replay. Estimated prefix hits can differ from the tokens the engine actually reuses.",11,SUB)
    finish("uniform_policies")


def native_routing():
    board(817,"2.3     /     UNIFORM     /     vLLM DEFAULT     /     v0.30.0",
          "How does vLLM choose one of four GPUs?",
          "One endpoint accepts every request. The API process that receives it scores all four replicas and sends it to one GPU.")
    for x,label in [(32,"Benchmark client"),(332,"Inside vLLM"),(820,"Four independent replicas")]:
        text(x,171,label,13,INK,True)
    node(32,218,235,108,"Send one request","No GPU specified",HOST)
    flow(274,322,272,P)
    box(332,199,370,146,PALE[P])
    text(517,224,"One endpoint, four API processes",13,P,True,"center")
    for i in range(4):
        x=351+i*85
        box(x,247,76,40,P if i==1 else "white",4)
        text(x+38,267,f"API {i}",11.5,"white" if i==1 else P,True,"center")
    text(517,316,"API 1 picks the lowest score",11.5,INK,False,"center")
    for i in range(4):
        y=194+i*46
        box(820,y,348,39,P if i==2 else PALE[HOST],5)
        text(838,y+19.5,f"GPU {i}",11.5,"white" if i==2 else HOST,True)
        text(930,y+19.5,"Prefill + decode",11.5,"white" if i==2 else HOST)
        if i==2:text(1154,y+19.5,"Selected",11,"white",True,"right")
    flow(710,811,305.5,P)
    text(760,282,"Request",10.5,P,True,"center")
    box(332,388,370,46,PALE[HOST])
    text(517,411,"Coordinator shares engine load",11.5,HOST,True,"center")
    for start,end in [((993,378),(993,411)),((993,411),(712,411)),((517,382),(517,352))]:
        ax.annotate("",xy=end,xytext=start,arrowprops=dict(
            arrowstyle="-" if start[1]==378 else "-|>",lw=1.35,color=HOST,
            linestyle="--",mutation_scale=13,shrinkA=0,shrinkB=0))
    text(842,394,"All four report load",10.5,HOST,False,"center")
    text(32,389,"Solid arrow   ·   Request",11,P,True)
    text(32,419,"Dashed line   ·   Load updates",11,HOST,True)
    line(32,460,1168,460)
    text(32,495,"Why GPU 2 wins this example",15,INK,True)
    text(1168,495,"Illustrative counts and KV usage   ·   Lower score wins",11,SUB,False,"right")
    xs=[103,255,406,579,754,920,1087]
    for x,label in zip(xs,["Replica","Running","Waiting","API 1 in flight","KV used","KV penalty","Score ↓"]):
        text(x,539,label,11.5,SUB,True,"center")
    # The in-flight count belongs to the API process handling this request.
    example=[(6,0,2,0.40),(4,1,1,0.50),(2,1,1,0.50),(2,1,0,1.00)]
    for i,(running,waiting,local,kv) in enumerate(example):
        penalty=waiting*6*max(0,kv-.5)
        score=max(running+waiting,4*local)+penalty
        y=578+i*38
        if i==2:box(32,y-18,1136,36,PALE[P],4)
        for x,v in zip(xs,[f"GPU {i}",running,waiting,local,f"{kv:.0%}",f"+{penalty:g}",f"{score:g}"]):
            text(x,y,str(v),12,P if i==2 else INK,i==2 or x==xs[-1],"center")
    line(32,720,1168,720)
    text(32,749,"Base score",11.5,INK,True)
    text(188,749,"Take the larger of running + waiting and 4 × this API process’s unfinished requests on the GPU.",11,SUB)
    text(32,784,"KV penalty",11.5,INK,True)
    text(188,784,"A queue costs extra above 50% KV usage. GPU 3 has the same queue as GPU 2 but a full KV pool adds 3 points.",11,SUB)
    finish("native_routing")


def uniform_routing_results():
    board(782,"2.3     /     UNIFORM     /     BAILIAN CODER     /     30-MINUTE REPLAY",
          "Dynamic Routing cuts the wait for token 1 at both budgets",
          "Each row uses the same 2,866 arrivals. Compare the three policies within each step budget. Lower is better in every column.")
    cols=[("Mean queue time","ms, incl. warm-up","front_queue_ms",450,0),
          ("Mean TTFT","ms","ttft_mean_ms",950,0),
          ("P99 first gap","ms, token 1 to 2","gap_p99_ms",135,1),
          ("P99 TPOT","ms, after token 2","later_p99_ms",150,1),
          ("Mean total time","s, send to last token","e2e_mean_ms",22,2)]
    text(32,184,"Routing policy",12,INK,True)
    for i,(name,unit,*_) in enumerate(cols):
        x=239+i*189
        text(x,172,"↓ "+name,11.5,INK,True)
        text(x,198,unit,10.5,SUB)
    for j,budget in enumerate((512,2048)):
        y=221+j*224
        box(32,y,1136,43,PALE[HOST],5)
        text(48,y+21,f"Uniform   ·   {budget:,} tokens per scheduling step",12,INK,True)
        layout=f"Uniform {budget}"
        data=rows("replays",layout=layout)+rows("native_uniform",layout=layout)
        for k,(policy,c) in enumerate([(PIN,OLD),("vLLM Default",P),(DYN,D)]):
            r,=[row for row in data if row["routing"]==policy]
            yy=y+76+54*k
            text(32,yy,policy,11.5,c,True)
            for i,(_,_,key,limit,decimals) in enumerate(cols):
                x=239+i*189
                value=float(r[key])/(1000 if key=="e2e_mean_ms" else 1)
                assert 0<=value<=limit
                box(x,yy-8,105,16,"#edf3f6",2)
                box(x,yy-8,105*value/limit,16,c,2)
                text(x+165,yy,f"{value:.{decimals}f}",11.5,c,True,"right")
    line(32,671,1168,671)
    text(32,701,"At 512 tokens, Dynamic Routing reduced mean TTFT by 16% versus vLLM Default. P99 TPOT differed by only 0.5 ms.",11.5,INK,True)
    text(32,732,"At 2,048 tokens, vLLM Default had the shortest mean total time. Each column has its own scale starting at zero.",11,SUB)
    text(32,760,"Engine queue means include 859 warm-up requests. Client metrics exclude warm-up and follow replies through completion.",11,SUB)
    finish("uniform_routing_results")


SPLIT_POLICIES=[(PIN,OLD),("vLLM Default",P),(DYN,D)]


def routing():
    board(1040,"2.3     /     DISAGGREGATE     /     HOW ROUTING WORKS",
          "Does the router check KV space before it picks a decode GPU?",
          "Prefill returns token 1. Decode needs the full prompt KV on one GPU before it can generate token 2.")
    for x,label in zip([32,245,552,861],["Policy","Prefill at arrival","Decode placement","If capacity is tight"]):
        text(x,175,label,12,SUB,True)
    steps=[
        [("Pin by session","Keep the same prefill GPU"),("Pin at arrival","Fix a decode GPU too"),("Wait on that GPU","Other GPUs cannot take over")],
        [("Prefill endpoint","vLLM balances this pool"),("After token 1","vLLM picks by load first"),("Check that GPU only","Wait there if KV will not fit")],
        [("Score each GPU","Estimate reuse and load"),("After token 1","Filter by space, then rank"),("Wait in a shared queue","Recheck all decode GPUs")]]
    for i,(name,c) in enumerate(SPLIT_POLICIES):
        y=244+107*i
        text(32,y,name,13,c,True)
        for j,(title,desc) in enumerate(steps[i]):
            x=245+j*307
            node(x,y-42,276,84,title,desc,c)
            if j<2:flow(x+281,x+302,y)
    text(32,537,"Each policy copies the complete KV over NVLink asynchronously. Existing replies can continue while the new request waits.",11.5,INK)
    line(32,567,1168,567)
    text(32,597,"Three consecutive turns per layout",14,INK,True)
    text(1168,597,"P0 → D2 means prefill on GPU 0, then decode on GPU 2.",11,SUB,False,"right")
    for i,(layout,pool) in enumerate([("1P3D","P  0     /     D  1, 2, 3"),("2P2D","P  0, 1     /     D  2, 3")]):
        y=645+197*i
        box(32,y-20,1136,40,PALE[HOST],4)
        turns=rows("routing_example",layout=layout,routing=PIN)
        text(44,y,layout,12,INK,True)
        text(175,y,pool,11,INK,True)
        text(422,y,"Session "+turns[0]["session"],11,INK,True)
        for j,r in enumerate(turns):
            text(803+j*150,y,"Request "+r["request"],11,INK,True,"center")
        for k,(name,c) in enumerate(SPLIT_POLICIES):
            yy=y+48+k*47
            text(44,yy,name,12,c,True)
            route_examples(layout,name,yy,c)
    finish("routing")


def split_routing_results():
    board(810,"2.3     /     DISAGGREGATE     /     BAILIAN CODER     /     THREE POLICIES",
          "Dynamic Routing has the lowest P99 first gap on 1P3D",
          "Compare policies within a panel. The two layouts use different replay windows. Each step allows up to 2,048 tokens.")
    cols=[("Mean TTFT","ms, send to token 1","ttft_mean_ms",0),
          ("Mean first gap","s, token 1 to 2","first_gap_mean_ms",3),
          ("P99 first gap","s, token 1 to 2","first_gap_p99_ms",2),
          ("P99 TPOT","ms, after token 2","later_interval_p99_ms",1),
          ("Mean total time","s, send to last token","end_to_end_mean_ms",2)]
    text(32,184,"Routing policy",12,INK,True)
    for i,(title,unit,*_) in enumerate(cols):
        x=239+i*189
        text(x,172,"↓ "+title,11.5,INK,True)
        text(x,198,unit,10.5,SUB)
    for j,(layout,window,limits) in enumerate([
            ("1P3D","30 minutes   ·   Minutes 52–82   ·   2,866 requests",[7000,5,100,55,32]),
            ("2P2D","5 minutes   ·   Minutes 62–67   ·   472 requests",[2100,16,100,55,45])]):
        y=221+j*224
        box(32,y,1136,43,PALE[HOST],5)
        text(48,y+21,"Disaggregate "+layout,12,INK,True)
        text(1152,y+21,window,11,INK,True,"right")
        for k,(policy,c) in enumerate(SPLIT_POLICIES):
            r,=rows("split_routing",layout=layout,policy=policy)
            yy=y+76+54*k
            text(32,yy,policy,11.5,c,True)
            for i,(_,_,key,decimals) in enumerate(cols):
                x=239+i*189
                value=float(r[key])/(1 if i in (0,3) else 1000)
                assert 0<=value<=limits[i]
                box(x,yy-8,95,16,"#edf3f6",2)
                box(x,yy-8,95*value/limits[i],16,c,0)
                text(x+167,yy,f"{value:,.{decimals}f}",11.5,c,True,"right")
    line(32,673,1168,673)
    text(32,705,"1P3D",12,D,True)
    text(112,705,"Dynamic reduced the P99 first gap by 63% versus vLLM Default. Default had shorter P99 pauses after token 2.",11.5,INK)
    text(32,741,"2P2D",12,P,True)
    text(112,741,"Dynamic returned token 1 soonest on average. All three policies had a P99 first gap above 70 seconds.",11.5,INK)
    text(32,784,"Lower is better. Each metric has its own zero-based scale within each panel. A reply ending at token 1 has no first gap.",11,SUB)
    finish("split_routing_results")


def route_results():
    board(846,"2.3     /     DISAGGREGATE 1P3D     /     BAILIAN CODER",
          "Where did the wait go?",
          "Matched 30-minute replays. The first panel counts requests waiting inside each engine. The second follows each handoff.")
    text(32,180,"Mean number of requests waiting per GPU",15,INK,True)
    for j,(policy,c) in enumerate(SPLIT_POLICIES):
        x=215+321*j
        text(x,222,policy,13,c,True)
        r,=rows("split_routing",layout="1P3D",policy=policy)
        for i in range(4):
            y=264+i*44
            if not j:text(32,y,"GPU "+str(i)+"   /   "+("Prefill" if not i else "Decode"),12,INK,True)
            v=float(r[f"gpu{i}_mean_waiting"])
            box(x,y-9,207,18,"#edf3f6",2)
            box(x,y-9,207*v/8,18,c,0)
            text(x+268,y,f"{v:.3f}",12,c,True,"right")
    text(32,444,"Default waits inside the selected engine. Dynamic also has a shared queue outside these bars, averaging 0.044 requests.",11,SUB)
    line(32,474,1168,474)
    text(32,514,"Prompt ready to decode space reserved",15,INK,True)
    text(1168,514,"2,848 handoffs per policy   ·   milliseconds",11,SUB,False,"right")
    for j,(title,key) in enumerate([("Median","p50"),("Mean","mean"),("90th percentile","p90"),("99th percentile","p99"),("Mean copy","copy")]):
        x=425+j*182
        text(x,566,title,11,SUB,True,"right")
        for i,(policy,c) in enumerate(SPLIT_POLICIES):
            r,=rows("split_routing",layout="1P3D",policy=policy)
            y=611+i*49
            if not j:text(32,y,policy,13,c,True)
            v=float(r["copy_mean_ms" if key=="copy" else "ready_to_reserved_"+key+"_ms"])
            text(x,y,f"{v:,.2f}" if key=="copy" else f"{v:,.1f}",14,c,True,"right")
    line(32,751,1168,751)
    text(32,781,"Use the ready-to-reserved interval to compare all three policies. It covers dispatch and waiting for space, wherever the request waits.",11,SUB)
    text(32,813,"The copy starts after space is reserved and is timed separately. Engine queues above average 1,800 one-second samples.",11,SUB)
    finish("routing_results")

def balance():
    board(707,"2.4     /     GPU ALLOCATION     /     DYNAMIC ROUTING",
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

def backpressure():
    board(1024,"2.4     /     DECODE BACKPRESSURE     /     BAILIAN CODER",
          "Why two prefill GPUs took longer to return the first token",
          "Moving from 1P3D to 2P2D leaves two GPUs to finish replies. When both run low on KV space, new prompts can stall.")
    steps=[(32,D,"A waits for decode","A already has token 1.","A waits longer for token 2."),
           (429,P,"Prefill keeps A’s KV","Prefill holds the pages until","the copy to decode finishes."),
           (826,OLD,"B waits for prefill","B queues before prefill starts.","B waits longer for token 1.")]
    for i,(x,c,title,first,second) in enumerate(steps):
        box(x,169,342,237,PALE[c])
        box(x+18,188,32,32,c,16)
        text(x+34,204,str(i+1),12,"white",True,"center")
        text(x+63,204,title,14,c,True)
        text(x+171,339,first,12,INK,False,"center")
        text(x+171,372,second,12,INK,True,"center")
        if i<2:flow(x+351,x+388,286)
    for i in range(2):
        x=52+i*156
        box(x,244,146,33,D,5)
        text(x+73,260,f"GPU {i+2}",11.5,"white",True,"center")
    text(203,299,"Neither has room for A’s KV",11,D,True,"center")
    # Schematic pages show a capacity constraint rather than measured occupancy.
    for i in range(10):
        x=452+30*i
        box(x,244,26,33,P if i<9 else "white",3)
        if i<3:text(x+13,260,"A",11,"white",True,"center")
    text(600,299,"Only one page free",11,P,True,"center")
    for i in range(3):
        x=906+36*i
        box(x,244,31,33,OLD,3)
        text(x+15.5,260,"B",11,"white",True,"center")
    flow(1023,1065,260,OLD)
    box(1073,244,6,33,OLD,2)
    text(997,299,"B needs three pages",11,OLD,True,"center")
    # This branch buffers KV before decode has reserved space. It has no measured bars.
    dash = (0,(5,3))
    for start,end in [((203,406),(203,466)),((383,535),(420,535)),((780,535),(817,535))]:
        ax.annotate("",xy=end,xytext=start,arrowprops=dict(arrowstyle="-|>",lw=1.5,
                    linestyle=dash,color=U,mutation_scale=14,shrinkA=0,shrinkB=0))
    text(234,437,"Alternative   ·   Offload to host RAM while waiting for decode   ·   Untested",13,U,True)
    for x,title,caption in [
        (32,"Copy A’s KV to host RAM","Host RAM holds A’s three pages."),
        (429,"Release A’s pages on prefill","Four pages are now free."),
        (826,"B can start prefill","B uses three of the free pages.")]:
        ax.add_patch(FancyBboxPatch((x,470),342,130,boxstyle="round,pad=0,rounding_size=8",
                                     facecolor=PALE[U],edgecolor=U,linestyle=dash,lw=1.3))
        text(x+171,496,title,13,U,True,"center")
        text(x+171,573,caption,11,INK,False,"center")
    for i in range(3):
        box(151+36*i,518,31,33,P,3)
        text(166.5+36*i,534,"A",11,"white",True,"center")
    for i in range(10):
        free = i<3 or i==9
        box(452+30*i,518,26,33,"white" if free else P,3)
        box(849+30*i,518,26,33,OLD if i<3 else ("white" if free else P),3)
        if i<3:text(862+30*i,534,"B",11,"white",True,"center")
    text(600,630,"A still waits for free KV memory on a decode GPU before it can get token 2.",14,"#ba202c",True,"center")
    text(600,662,"Page counts are illustrative. The measurements below cover only the original path without host offload.",11,SUB,False,"center")
    line(32,689,1168,689)
    text(32,724,"Measured time on the prefill servers",15,INK,True)
    text(1168,724,"Mean per request   ·   3,725 requests per run, including warm-up",11,SUB,False,"right")
    runs={r["layout"]:r for r in rows("prefill_wait")}
    for x,key,title,scale,c in [
        (32,"mean_queue_to_first_schedule_s","Waiting for the first prefill step",75,OLD),
        (635,"mean_first_schedule_to_token_1_s","From the first step to token 1",.32,P)]:
        text(x,775,title,13,c,True)
        a,b=[float(runs[k][key]) for k in ("1P3D","2P2D")]
        for i,(layout,v) in enumerate([("1P3D",a),("2P2D",b)]):
            y=822+i*49
            text(x,y,layout,12,INK,True)
            box(x+78,y-10,340,20,"#edf3f6",2)
            box(x+78,y-10,max(1.5,340*v/scale),20,c,1)
            text(x+527,y,f"{v:.3f} s",13,c,True,"right")
        delta = f"{b-a:.0f} s" if b-a>1 else f"{(b-a)*1000:.0f} ms"
        text(x,922,f"+{delta} in 2P2D",16,c,True)
    line(600,765,600,940)
    line(32,958,1168,958)
    text(32,991,"Compare bar lengths within each panel. The scales differ. Almost all of the additional wait came before prefill started.",11,SUB)
    finish("backpressure")


def timeline(layouts=("1P3D", "2P2D")):
    paired=len(layouts)==2
    title="Why did the second prefill GPU increase time to first token?" if paired else "Disaggregate "+layouts[0]+" on the 30-minute replay"
    explain="2P2D" in layouts
    board(1688+126*explain,"2.4     /     BAILIAN CODER     /     DYNAMIC ROUTING",title,
          "Qwen3-8B on four A100s. Each run uses 2,866 arrivals and 20-second bins. Time zero follows ten minutes of warm-up.")
    x0=[198,714] if paired else [198]
    w=450 if paired else 970
    data=[rows('timeline',layout=layout) for layout in layouts]
    def panel(y,key,label,unit,c,limits,ticks,labels=None,bar=False,log=False,h=70):
        text(32,y+h/2-12,label,11.7,c,True)
        text(32,y+h/2+12,unit,10.5,SUB)
        for j,(layout,points) in enumerate(zip(layouts,data)):
            a=fig.add_axes([x0[j]/1200,1-(y+h)/height,w/1200,h/height])
            mid=vals(points,"start_s")/60+1/6
            v=vals(points,key)
            if log:
                a.set_yscale("log")
                a.minorticks_off()
            a.set(xlim=(0,30),ylim=limits)
            a.set_axisbelow(True)
            for sp in a.spines.values():sp.set_visible(False)
            a.set_xticks(range(0,31,5))
            a.set_yticks(ticks,labels or [str(t) for t in ticks])
            a.tick_params(length=0,labelsize=10,pad=5,labelbottom=(bar or key=="tpot_mean_ms"))
            a.grid(color="#d8e3eb",lw=.68)
            if bar:
                reused=vals(points,"arrivals_with_reuse_s")
                a.bar(mid,reused,width=.30,color="#257de0")
                a.bar(mid,v-reused,bottom=reused,width=.30,color="#b9d6f5")
            else:
                color=c
                if key.endswith("kv_gib"):
                    i=int(key[3])
                    color=P if i<int(layout[0]) else D
                a.plot(mid,v,c=color,lw=1.65)
                if not log:a.fill_between(mid,0,v,color=color,alpha=.12)
            if layout=="2P2D" and key in ("prefill_engine_queue","ttft_median_ms"):
                a.axvline(13,color=OLD,ls="--",lw=1.15)
                if key=="prefill_engine_queue":
                    a.text(12.3,290,"~13 min",fontsize=10,weight="bold",color=OLD,ha="right",va="center")
            if key=="tpot_mean_ms":a.set_xlabel("Minutes into replay",fontsize=11,labelpad=7)
    for x,l,points in zip(x0,layouts,data):
        n=round(sum(vals(points,'arrivals_with_reuse_s'))*20)
        text(x,175,"Disaggregate "+l,15,INK,True)
        text(x+w,175,f"{n:,} with earlier KV",11,SUB,False,"right")
    box(198,208,21,12,"#257de0",1)
    text(228,214,"Prefill reused ≥256 previously seen prefix tokens",11,SUB)
    box(728,208,21,12,"#b9d6f5",1)
    text(758,214,"Other arrivals",11,SUB)
    panel(245,"arrivals_s","Workload","requests / s",INK,(0,2.6),[0,1,2],bar=True,h=114)
    text(32,421,"Active KV cache",14,INK,True)
    text(220,421,"GPU memory in use, per device",11,SUB)
    for x,l in zip(x0,layouts):
        for i in range(4):
            role="P" if i<int(l[0]) else "D"
            c=P if role=="P" else D
            box(x+i*w/4,449,w/4-4,32,PALE[c],3)
            text(x+i*w/4+w/8-2,465,f"GPU {i}   {role}",10.5,c,True,"center")
    for i in range(4):
        panel(501+i*90,f"gpu{i}_kv_gib",f"GPU {i}","GiB",INK,(0,20),[0,10,20])
    text(32,884,"Queue and cache pressure",14,INK,True)
    text(1167,884,"A request may appear in more than one row.",11,SUB,False,"right")
    for i,(key,entry,m,c) in enumerate([("waiting_for_decode","Awaiting decode",50,OLD),
              ("held_by_prefill","Held on prefill",50,P),("prefill_engine_queue","Prefill queue",360,HOST)]):
        panel(911+87*i,key,entry,"requests",c,(0,m),[0,m])
    text(32,1203,"Client latency",14,INK,True)
    text(1167,1203,"Grouped by scheduled arrival  ·  logarithmic scales  ·  lower is better",11,SUB,False,"right")
    panel(1235,"ttft_median_ms","Median TTFT","ms",U,(50,550000),[100,1000,10000,100000],["100","1k","10k","100k"],log=True,h=86)
    panel(1344,"first_gap_median_ms","Median first gap","ms",OLD,(50,80000),[100,1000,10000],["100","1k","10k"],log=True,h=86)
    panel(1453,"tpot_mean_ms","Avg TPOT","ms / token",U,(10,1000),[10,100,1000],log=True,h=86)
    text(32,1621,"P = prefill. D = decode. Avg TPOT includes the first gap from token 1 to token 2. Each reply with at least two tokens counts once.",11,SUB)
    text(32,1655,"Latencies include replies that finish after minute 30. KV and queue rows show means over 20 one-second samples.",11,SUB)
    if explain:
        box(32,1690,1136,102,PALE[OLD])
        text(52,1721,"2P2D",13,OLD,True)
        text(156,1721,"Two decode GPUs fall behind. Prefill keeps earlier requests’ KV, so new prompts wait for free pages.",12,INK,True)
        text(156,1760,"Around minute 13, the prefill queue grows and the first token takes longer to arrive.",12,INK)
    finish("timeline_compare" if paired else "timeline_"+layouts[0].lower())

def budgets():
    board(514,"UNIFORM BASELINE     /     DYNAMIC ROUTING",
          "Smaller chunks reduce long pauses but delay the first token",
          "Bailian Coder, four mixed GPUs. The budget covers all prompt and decode tokens in one scheduling step.")
    for x,s in [(32,"Latency, ms"),(471,"2,048 tokens per step"),(830,"512 tokens per step")]:
        text(x,176,s,13,INK,True)
    for j,(title,k,m) in enumerate([("Median time to first token","ttft_p50_ms",350),("99th percentile to first token","ttft_p99_ms",2100),
                                  ("Median time to second token","token2_p50_ms",350),
                                  ("P90 TPOT","later_p90_ms",30),("P99 TPOT","later_p99_ms",135)]):
        y=227+j*49
        text(32,y,title,12,INK)
        for i,(lay,c) in enumerate([("Uniform 2048",HOST),("Uniform 512",U)]):
            v=float(rows("replays",layout=lay,routing=DYN)[0][k])
            x=471+i*359
            box(x,y-9,200,18,PALE[c],1)
            box(x,y-9,200*v/m,18,c,1)
            text(x+289,y,f"{v:,.1f}",12,c,True,"right")
    line(32,457,1168,457)
    text(32,486,"Compare bars within each row. P90 and P99 TPOT pool individual gaps across replies, starting with token 2 to token 3.",11,SUB)
    finish("uniform")

if __name__ == "__main__":
    contents()
    roles()
    slo_metrics()
    mixed_batch()
    stream_pause()
    chunking()
    isolation()
    first_gap()
    storage()
    handoff()
    history()
    coverage()
    paths()
    transfer()
    uniform_policies()
    native_routing()
    uniform_routing_results()
    routing()
    split_routing_results()
    route_results()
    balance()
    backpressure()
    timeline()
    for config in ["1P3D","2P2D"]:
        timeline((config,))
    budgets()
