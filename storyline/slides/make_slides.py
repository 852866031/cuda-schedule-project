#!/usr/bin/env python3
"""Slide deck for the project storyline (storyline/storyline_zh.md, steps 0-14).

Writes   storyline/slides/storyline_slides.pptx   (16:9, speaker notes in English + Chinese)
and      storyline/slides/storyline_slides.pdf    (see "PDF" below).

Run (python-pptx and Pillow are not in the project environments; uv fetches them into a throwaway one):

    uv run --with python-pptx --with pillow python storyline/slides/make_slides.py

Fonts: the deck names Raleway (titles) and Lato (body), the fonts of the reference decks.  Lato is installed
here, Raleway is not: PowerPoint substitutes a font it has, Google Slides has both.  For the preview and the
PDF, point RALEWAY_TTF at a Raleway .ttf (otherwise titles are drawn in Lato Bold there).

Options:  --no-pdf   only write the .pptx
          --check    print the text-fit report of the preview and exit non-zero on overflow
          --keep-html DIR   keep the HTML preview in DIR

How the file is organised
    1. STYLE        colours, fonts and sizes taken from the reference decks (refer_slides/*.pdf)
    2. ELEMENTS     a small description of what is on a slide (text, picture, table, mark)
    3. LAYOUTS      top / side / tall: place one figure, a few lines of text and the takeaway box
    4. CONTENT      one function per slide, in storyline order.  All numbers come from storyline_zh.md.
                    To add slides later, write a function like the others and add it to LATER_SLIDES.
    5. WRITERS      .pptx (python-pptx) and an HTML preview of the same description
    6. PDF          `soffice` if LibreOffice is installed (a true conversion of the .pptx);
                    otherwise Chrome prints the HTML preview (same geometry, fonts and text; no speaker notes).

Figures are read from storyline/figures/ and are never stretched: every picture keeps its aspect ratio.
"""
from __future__ import annotations

import argparse
import html
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageFont

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
OUT_PPTX = HERE / "storyline_slides.pptx"
OUT_PDF = HERE / "storyline_slides.pdf"

# ============================================================================================
# 1. STYLE  (from the reference decks: grey title band, Raleway Bold title, Lato body,
#            light-blue "Takeaway" box, red numbered marks, no page numbers, no section dividers)
# ============================================================================================
SLIDE_W, SLIDE_H = 12192000 / 914400, 7.5   # inches (13.333 x 7.5), the 16:9 size of PowerPoint
BAND_H = 0.71                           # grey title band (9.4 % of the height, as in the references)
FONT_TITLE, FONT_BODY, FONT_MONO = "Raleway", "Lato", "Courier New"
C_BAND, C_TITLE, C_TEXT, C_GREY = "E9EDEE", "1A1A1A", "0E0E0E", "595959"
C_TAKE, C_RED, C_TEAL, C_ORANGE = "A4C2F4", "FF0000", "1A9988", "EB5600"
C_LINE = "C9CED1"
# card colours, the same families the storyline figures use (blue = decode's KV, orange = tenant)
C_BLUE_BG, C_BLUE = "D2E3FC", "174EA6"
C_ORANGE_BG, C_BROWN = "FDE7C7", "8A4500"
C_GREY_BG = "F1F3F4"

PT_TITLE, PT_BODY, PT_SMALL, PT_TAKE = 30, 18, 14, 18
LINE_H = 1.2                            # single line spacing of Lato
MX = 0.35                               # side margin
BODY_TOP = BAND_H + 0.17
BOTTOM = SLIDE_H - 0.27
SHOW_SLIDE_NUMBERS = False              # the reference decks have none

MARK_CHARS = "❶❷❸❹❺❻❼❽❾①②③④⑤⑥⑦⑧⑨"


# ============================================================================================
# 2. ELEMENTS
# ============================================================================================
@dataclass
class Run:
    text: str
    bold: bool = False
    color: str | None = None
    mono: bool = False


@dataclass
class Para:
    runs: list
    size: float = PT_BODY
    kind: str = "plain"          # plain | dot | mark
    mark: str = ""
    indent: float = 0.0          # inches, hanging
    after: float = 7.0           # points
    align: str = "l"
    color: str = C_TEXT


@dataclass
class Text:
    x: float
    y: float
    w: float
    h: float
    paras: list
    anchor: str = "t"            # t | m
    fill: str | None = None
    line: str | None = None
    rounded: bool = False
    inset: tuple = (0.05, 0.03, 0.05, 0.03)   # l, t, r, b
    title_font: bool = False
    name: str = "text"


@dataclass
class Pic:
    x: float
    y: float
    w: float
    h: float
    path: Path
    crop: tuple | None = None    # (left, top, right, bottom) in pixels of the source
    alt: str = ""


@dataclass
class Mark:                      # red numbered disc placed on a figure
    cx: float
    cy: float
    label: str
    d: float = 0.30


@dataclass
class Table:
    x: float
    y: float
    col_w: list
    rows: list                   # list of rows; a cell is a markup string
    size: float = 15
    header: bool = True
    aligns: list | None = None
    shade: dict = field(default_factory=dict)   # row index -> fill colour
    row_h: list = field(default_factory=list)   # filled in by the layout code


@dataclass
class Slide:
    title: str
    notes: str
    elements: list = field(default_factory=list)
    kind: str = "content"        # content | title
    subtitle: list = field(default_factory=list)


# ---------------------------------------------------------------- text markup and measuring
_UNITS = r"(%|GiB/s|GiB|MiB|GB/s|GB|MB|KB|TB/s|ms|s|req/s|tok/s|SMs|W)(?![A-Za-z])"


def keep_together(s: str) -> str:
    """No line break between a number and its unit, inside 'a / b', or before an arrow or a times sign."""
    s = re.sub(r"(?<=\d) (?=" + _UNITS + ")", "\u00a0", s)
    s = re.sub(r"(?<=[\d%k]) / (?=[+−\d])", "\u00a0/\u00a0", s)
    return re.sub(r" (?=[→×÷=] )", "\u00a0", s)


def runs_of(s: str, color: str | None = None) -> list:
    """'**bold**' and '`code`' markup -> runs."""
    s = keep_together(s)
    out = []
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", s):
        if not part:
            continue
        if part.startswith("**"):
            out.append(Run(part[2:-2], bold=True, color=color))
        elif part.startswith("`"):
            out.append(Run(part[1:-1], mono=True, color=color))
        else:
            out.append(Run(part, color=color))
    return out


def P(spec: str, size: float = PT_BODY, **kw) -> Para:
    """'• x' bullet, '❶ x' numbered mark, '~ x' small grey remark, anything else a plain paragraph."""
    if spec.startswith("• "):
        return Para(runs_of(spec[2:]), size, "dot", indent=0.26, **kw)
    if spec[0] in MARK_CHARS and spec[1] == " ":
        return Para(runs_of(spec[2:]), size, "mark", mark=spec[0], indent=0.36, **kw)
    if spec.startswith("~ "):
        return Para(runs_of(spec[2:], C_GREY), min(size, PT_SMALL), color=C_GREY, **kw)
    return Para(runs_of(spec), size, **kw)


def paras(specs, size: float = PT_BODY, **kw) -> list:
    return [s if isinstance(s, Para) else P(s, size, **kw) for s in specs]


def _find_font(*names):
    for n in names:
        try:
            p = subprocess.run(["fc-match", "-f", "%{file}", n], capture_output=True, text=True, timeout=5).stdout
            if p and Path(p).exists() and n.split(":")[0].lower() in Path(p).name.lower():
                return p
        except Exception:
            pass
    return None


_FONTS: dict = {}


def _font(bold: bool, title: bool = False):
    key = (bold, title)
    if key not in _FONTS:
        f = None
        path = (os.environ.get("RALEWAY_TTF") or _find_font("Raleway:bold")) if title else \
            _find_font("Lato:bold" if bold else "Lato")
        if path:
            try:
                f = ImageFont.truetype(path, 100)
                if title:
                    try:
                        f.set_variation_by_name("Bold")
                    except Exception:
                        pass
            except Exception:
                f = None
        _FONTS[key] = f
    return _FONTS[key]


def text_width(s: str, size: float, bold: bool = False, title: bool = False) -> float:
    """Width in points."""
    f = _font(bold, title) or _font(True if title else bold)
    if f is None:                                    # no font file: a cautious average
        return len(s) * size * (0.60 if (bold or title) else 0.54)
    return f.getlength(s) * size / 100 * (1.06 if title and _font(True, True) is None else 1.0)


def para_lines(p: Para, width_in: float) -> int:
    avail = (width_in - p.indent) * 72 * 0.97        # 3 % slack against other renderers
    lines, cur = 1, 0.0
    for r in p.runs:
        for tok in re.findall(r"[^ ]+ *| +", r.text):
            w_full = text_width(tok, p.size, r.bold)
            w_word = text_width(tok.rstrip(" "), p.size, r.bold)
            if cur + w_word > avail and cur > 0:
                lines, cur = lines + 1, 0.0
            cur += w_full
    return lines


def block_height(ps: list, width_in: float, inset=(0.05, 0.03, 0.05, 0.03)) -> float:
    w = width_in - inset[0] - inset[2]
    h = sum(para_lines(p, w) * p.size * LINE_H + p.after for p in ps) - (ps[-1].after if ps else 0)
    return h / 72 + inset[1] + inset[3]


def fit(ar: float, max_w: float, max_h: float):
    w = min(max_w, max_h * ar)
    return w, w / ar


def aspect(path: Path, crop=None) -> float:
    if crop:
        return (crop[2] - crop[0]) / (crop[3] - crop[1])
    with Image.open(path) as im:
        return im.width / im.height


# ============================================================================================
# 3. LAYOUTS
# ============================================================================================
def takeaway(text: str, label: str = "Takeaway", *, x=None, w=None, bottom=BOTTOM) -> Text:
    """The light-blue box of the reference decks: bold label, colon, one sentence."""
    inset = (0.18, 0.12, 0.18, 0.12)
    para = [Para([Run(label, bold=True)] + runs_of(": " + text), PT_TAKE, after=0)]
    if w is None:
        for w in (9.6, 10.6, 11.6, 12.5):
            if para_lines(para[0], w - inset[0] - inset[2]) <= 2:
                break
    h = block_height(para, w, inset)
    if x is None:
        x = (SLIDE_W - w) / 2
    return Text(x, bottom - h, w, h, para, anchor="m", fill=C_TAKE, inset=inset, name="takeaway")


def marks_on(pic: Pic, marks) -> list:
    return [Mark(pic.x + rx * pic.w, pic.y + ry * pic.h, lab) for rx, ry, lab in marks]


def fig_slide(title, notes, fig, text, take, *, layout="top", text_w=4.0, label="Takeaway",
              marks=(), crop=None, size=PT_BODY, alt="") -> Slide:
    """One figure, a few lines of text, the takeaway box.

    top   figure across the slide, text under it, takeaway at the bottom   (wide figures)
    side  figure on the left, text on the right, takeaway at the bottom
    tall  figure on the left over the full height, text and takeaway in the right column
    """
    s = Slide(title, notes)
    path = FIG / fig
    ar = aspect(path, crop)
    ps = paras(text, size)
    gap = 0.17

    if layout == "top":
        tk = takeaway(take, label)
        tw = SLIDE_W - 2 * 0.6
        th = block_height(ps, tw) if ps else 0
        avail_h = tk.y - gap - BODY_TOP - (th + 0.12 if ps else 0)
        w, h = fit(ar, SLIDE_W - 2 * MX, avail_h)
        spare = avail_h - h
        y = BODY_TOP + spare * 0.4
        pic = Pic((SLIDE_W - w) / 2, y, w, h, path, crop, alt or title)
        s.elements.append(pic)
        if ps:
            s.elements.append(Text(0.6, pic.y + h + 0.12, tw, th + 0.06, ps))
        s.elements.append(tk)

    elif layout == "side":
        tk = takeaway(take, label)
        y0, y1 = BODY_TOP, tk.y - gap
        w, h = fit(ar, SLIDE_W - 2 * MX - text_w - 0.3, y1 - y0)
        x0 = (SLIDE_W - (w + 0.3 + text_w)) / 2
        pic = Pic(x0, y0 + (y1 - y0 - h) / 2, w, h, path, crop, alt or title)
        s.elements += [pic, Text(x0 + w + 0.3, y0, text_w, y1 - y0, ps, anchor="m"), tk]

    elif layout == "tall":
        y0 = BODY_TOP - 0.04
        w, h = fit(ar, SLIDE_W - MX - 0.3 - text_w - MX, BOTTOM - y0)
        pic = Pic(MX, y0 + (BOTTOM - y0 - h) / 2, w, h, path, crop, alt or title)
        cx = MX + w + 0.3
        cw = SLIDE_W - MX - cx
        tk = takeaway(take, label, x=cx, w=cw)
        s.elements += [pic, Text(cx, y0, cw, tk.y - 0.15 - y0, ps, anchor="m"), tk]
    else:
        raise ValueError(layout)

    s.elements += marks_on(pic, marks)
    return s


def table(x, y, col_w, rows, size=15, **kw) -> Table:
    t = Table(x, y, col_w, rows, size, **kw)
    pad_w, pad_h = 0.17, 0.115
    for i, row in enumerate(rows):
        n = 1
        for cw, cell in zip(col_w, row):
            p = Para(runs_of(cell), size)
            if t.header and i == 0:
                for r in p.runs:
                    r.bold = True
            n = max(n, para_lines(p, cw - pad_w))
        t.row_h.append(n * size * LINE_H / 72 + pad_h)
    return t


def table_h(t: Table) -> float:
    return sum(t.row_h)


def card(x, y, w, h, specs, fill, line=None, size=PT_BODY, anchor="m", align="l") -> Text:
    return Text(x, y, w, h, paras(specs, size, align=align), anchor=anchor, fill=fill, line=line,
                rounded=True, inset=(0.16, 0.08, 0.16, 0.08), name="card")


def label(x, y, w, h, s, size=PT_BODY, align="c", color=C_TEXT, bold=False) -> Text:
    return Text(x, y, w, h, [Para([Run(s, bold=bold, color=color)], size, align=align, after=0, color=color)],
                anchor="m", inset=(0, 0, 0, 0), name="label")


def notes(en: str, zh: str) -> str:
    """Speaker notes: English, an empty line, then the same message in Chinese."""
    def wide(c):                                    # CJK ideograph or full-width punctuation
        return "\u2e80" <= c <= "\u9fff" or "\uff00" <= c <= "\uffef" or c in "“”‘’"
    out = ""
    for line in (ln.strip() for ln in zh.strip().splitlines()):
        if out and line:
            out += "" if (wide(out[-1]) and wide(line[0])) or out[-1] in "，。；：？！）" or line[0] in "，。；：？！（" else " "
        out += line
    return " ".join(en.split()) + "\n\n" + out


# ============================================================================================
# 4. CONTENT  (storyline order; every number is from storyline/storyline_zh.md)
# ============================================================================================
def s_title():
    return Slide(
        "Co-locating a Fine-Tuning Tenant with LLM Decode on One GPU",
        notes("""This deck follows the current project storyline, steps 0 to 14: the result we start from,
              the main task with its three questions, and what we have for each question so far.
              Decode is Llama-3-8B on vLLM; the tenant is a LoRA fine-tune of Qwen2.5-0.5B on the same GPU.""",
              """这份幻灯片按现在的故事线第 0–14 步来讲：带进来的结论、主线任务和三个问题、每个问题目前做到哪一步。
              decode 是 vLLM 上的 Llama-3-8B，tenant 是同一张 GPU 上对 Qwen2.5-0.5B 做的 LoRA 微调。"""),
        kind="title",
        subtitle=["GPU memory, compute, and GPU internal bandwidth",
                  "Project storyline, steps 0–14 · working draft, Nov 22 2026"])


def s_outline():
    s = Slide("Outline", notes(
        """The talk goes in the storyline's order. First the inherited result and the tool that makes it usable,
        then the main task and its three questions: GPU memory, compute, and what else the two tasks contend for.
        The last part asks whether that third resource, GPU internal bandwidth, can be scheduled.""",
        """按故事线的顺序讲。先是带进来的结论和让它能用的工具，然后是主线任务和三个问题：显存、算力、还有什么在争用。
        最后一部分讲第三种资源（GPU 内部带宽）能不能调度。"""))
    rows = [
        ("Inherited result: just-enough GPU memory for decode", "step 0"),
        ("kvcached: live resize of the KV limit, same as a static setting", "steps 1–2"),
        ("Main task and three questions", "step 3"),
        ("**Question 1, GPU memory**: prototype, VRAM scheduler, baseline", "steps 4–6"),
        ("**Question 2, compute**: four ways to share the SMs", "step 7"),
        ("**Question 3, what else is contended**: GPU internal bandwidth", "step 8"),
        ("Scheduling GPU internal bandwidth: budget, profile, two changes to the tenant", "steps 9–13"),
        ("Results next to decode; summary and open questions", "step 14"),
    ]
    y, rh = BODY_TOP + 0.35, 0.66
    fills = [C_GREY_BG, C_GREY_BG, C_GREY_BG, C_BLUE_BG, C_ORANGE_BG, C_GREY_BG, C_GREY_BG, C_GREY_BG]
    for i, (txt, step) in enumerate(rows):
        s.elements.append(Text(1.0, y + i * rh, 9.9, rh - 0.12, paras([txt], 20), anchor="m", fill=fills[i],
                               rounded=True, inset=(0.2, 0.02, 0.1, 0.02), name="outline row"))
        s.elements.append(label(11.05, y + i * rh, 1.6, rh - 0.12, step, 16, "l", C_GREY))
    return s


def s_just_enough():
    return fig_slide(
        "Inherited Result: Just-Enough GPU Memory for Decode",
        notes("""This is what we bring in from the earlier studies. At a fixed 2 requests per second we shrink the KV
              budget on the GPU from 13 to 2 GiB: nothing changes down to 4 GiB, and below that requests queue.
              The knee can be computed: in-flight requests are arrival rate times residence time, about 3.7 here,
              the Poisson p95 is 7, each holds 0.766 GiB, so 5.36 GiB; R itself has to be measured, not predicted.""",
              """这是从之前的 study 带进来的结论。固定 2 req/s，把 GPU 上的 KV 预算从 13 GiB 缩到 2 GiB：到 4 GiB 之前都没有变化，
              再往下请求开始排队。拐点可以算：在途请求数 = 到达率 × 停留时间（这里约 3.7 个，Poisson p95 是 7 个，每个 0.766 GiB，
              共 5.36 GiB）；但 R 要实测，不能预测。"""),
        "live_vs_static.png",
        ["• Fixed 2 req/s, KV budget from 13 to 4 GiB: TPOT stays at 13.1 ms, throughput at 257–258 tok/s",
         "• Below the knee requests queue: TTFT p50 is 2.3 s at 3 GiB and 32 s at 2 GiB",
         "• GPU memory needed = p95 of the requests in flight (mean λ × R) × KV per request"],
        "With KV offload to host RAM, decode does not get faster with more GPU memory above a knee; "
        "below the knee requests queue.")


def s_knee_rate():
    return fig_slide(
        "Knee Position: Set by the Arrival Rate",
        notes("""The second inherited figure: a grid of decode budget against arrival rate, from the earlier study 10.
              At 1 to 2 requests per second the three budgets behave the same; the higher the rate, the more budget
              decode needs before it queues. Note that this grid is from an older stack, vLLM 0.15 with LMCache
              and split prefill and decode, so it is not the same system as the previous slide.""",
              """第二张带进来的图：decode 预算 × 到达率的网格，来自之前的 study 10。1–2 req/s 时三个预算完全一样；
              到达率越高，不排队所需的预算越大。注意这张图是旧的软件栈（vLLM 0.15 + LMCache，拆分的 prefill/decode），
              和上一页不是同一个系统。"""),
        "kv_grid_heat.png",
        ["• Decode budget 24 / 26 / 28 GiB × 1–5 req/s: at 1–2 req/s the three budgets behave the same",
         "• The higher the arrival rate, the larger the budget decode needs before requests queue",
         "~ Earlier study 10 (vLLM 0.15 + LMCache, split prefill/decode); the previous slide is vLLM 0.30"],
        "The knee follows the arrival rate: given the rate λ and the measured residence time R, "
        "the GPU memory decode needs can be computed.")


def s_kvcached():
    s = Slide("kvcached: Changing the KV Limit of a Running Engine", notes(
        """kvcached is the plugin that lets us change the KV cache size of a running vLLM engine: one command writes a
        limit, the engine reads it every 100 ms, and physical GPU memory is mapped in 2 MiB pages on demand.
        A new limit takes effect in about 1.3 seconds and running requests are never killed.
        It also works together with LMCache on the main branch, but the prototype that follows uses vLLM's own
        offload to host RAM, not LMCache.""",
        """kvcached 是让我们能在运行中改 vLLM KV cache 大小的插件：一条命令写上限，引擎每 100 ms 读一次，物理显存按 2 MiB 一页按需映射。
        新上限约 1.3 秒生效，正在跑的请求不会被杀。它在 main 分支上也能和 LMCache 一起用，
        但后面的原型用的是 vLLM 自带的主机内存 offload，不是 LMCache。"""))
    # flow: command -> limit -> pages
    y, h = BODY_TOP + 0.3, 1.15
    xs, ws = [0.6, 4.75, 8.9], [3.5, 3.5, 3.85]
    boxes = [["`kvctl limit <size>`", "~ or the Python interface"],
             ["**Limit in shared memory**", "~ the engine reads it every 100 ms"],
             ["**KV cache of vLLM**", "~ GPU memory mapped on demand, 2 MiB pages"]]
    fills = [C_GREY_BG, C_BLUE_BG, C_BLUE_BG]
    for x, w, b, f in zip(xs, ws, boxes, fills):
        ps = paras(b, PT_BODY, align="c")
        ps[0].after = 2
        s.elements.append(Text(x, y, w, h, ps, anchor="m", fill=f, rounded=True, inset=(0.1, 0.05, 0.1, 0.05), name="card"))
    for x in (xs[0] + ws[0], xs[1] + ws[1]):
        s.elements.append(label(x, y, 0.65, h, "→", 30))
    # left: what happens on a change; right: LMCache combinations
    ty = y + h + 0.45
    left = paras(["• A new limit takes effect in about **1.3 s**",
                  "• Shrinking never kills a running request: its pages are freed when it finishes (3–21 s)",
                  "• Fixed limit: no cost per step (decode step p50 14.03 ms with or without kvcached)"])
    s.elements.append(Text(0.6, ty, 5.5, 3.2, left))
    t = table(6.5, ty + 0.05, [3.75, 2.5],
              [["kvcached with LMCache", "Result"],
               ["0.1.6, default mode of LMCache", "does not work"],
               ["0.1.6, `engine_driven`", "light load only; crashes under stress"],
               ["**main branch (2026-11-04),** `engine_driven`",
                "**works**: 341/341, limit changed every 15 s"]], 15)
    s.elements.append(t)
    s.elements.append(takeaway("kvcached changes the KV limit of a running vLLM engine. In the prototype the KV tier "
                               "in host RAM is vLLM's own offload, not LMCache."))
    return s


def s_live_static():
    return fig_slide(
        "Live Resize Against a Static Setting",
        notes("""The same figure as before, read differently: now look at the two sets of points. Blue dots are the limit
              changed in place on a running engine, squares are the engine restarted at that budget without kvcached.
              They coincide at every budget, above the knee and below it.
              The limitation: one card, one model, one workload, one run per budget.""",
              """还是刚才那张图，换一种读法：现在看两组点。蓝点是运行中用 kvctl 改上限，方框是不带 kvcached、重启到这个预算。
              两组点在每个预算上都重合，拐点以上和以下都一样。限制：一张卡、一个模型、一种负载，每个预算点只跑一次。"""),
        "live_vs_static.png",
        ["• Same 300 requests at 2 req/s, twice per budget: limit changed in place (dots), engine restarted (squares)",
         "• From 13 to 4 GiB: TTFT p50 within 1–2 ms, TPOT within 0.1 ms, queue wait within 4 ms",
         "~ One card, one model, one workload (Zipf), one run per budget"],
        "Changing the limit of a running engine gives the same behaviour as restarting the engine at that limit.")


def s_three_questions():
    s = Slide("Main Task and Three Questions", notes(
        """This is the main line of the project. We know decode's GPU memory can be shrunk to just enough without
        hurting it, so the task is to put a second job on the same GPU with the least interference.
        That splits into three questions: how to give decode exactly the GPU memory it needs, how the second job
        shares compute with decode, and what else the two contend for besides compute and GPU memory.""",
        """这是项目的主线。已知 decode 的显存可以缩到正好够而不影响它，所以任务是：在同一张 GPU 上放第二个任务，并让它对 decode 的干扰最小。
        它分成三个问题：怎样正好给 decode 需要的显存；第二个任务怎样和 decode 共用算力；除了算力和显存，两者还在争用什么。"""))
    tk = takeaway("put a second task on the same GPU as decode, with the least interference to decode.", "Main task")
    y0 = BODY_TOP + 0.2
    s.elements.append(Text(0.7, y0, SLIDE_W - 1.4, 0.9, paras(
        ["**Given**: at a given arrival rate, decode's GPU memory can shrink to just enough without hurting it.",
         "~ decode = Llama-3-8B served by vLLM; tenant = the second task, a LoRA fine-tune of Qwen2.5-0.5B"], 19)))
    cw, gap = 3.85, 0.3
    x0 = (SLIDE_W - 3 * cw - 2 * gap) / 2
    cy = y0 + 1.25
    ch = tk.y - 0.3 - cy
    cards = [
        (C_BLUE_BG, "GPU memory", "How to give decode exactly the GPU memory it needs",
         "VRAM scheduler on kvcached"),
        (C_ORANGE_BG, "Compute",
         "How the tenant shares compute with decode, with the least interference",
         "Idle gate, MPS limit, green contexts, latency SLO"),
        (C_GREY_BG, "What else",
         "What the two tasks contend for besides compute and GPU memory",
         "GPU internal bandwidth, and how to schedule it"),
    ]
    for i, (f, head, q, work) in enumerate(cards):
        ps = paras([f"~ Question {i + 1}", f"**{head}**", q, "~ " + work], 20)
        ps[0].size, ps[0].after = 16, 2
        ps[1].size, ps[1].after, ps[2].after = 24, 12, 14
        ps[3].size = 16
        s.elements.append(Text(x0 + i * (cw + gap), cy, cw, ch, ps, anchor="m", fill=f, rounded=True,
                               inset=(0.22, 0.1, 0.22, 0.1), name="card"))
    s.elements.append(tk)
    return s


def s_prototype():
    return fig_slide(
        "Prototype System",
        notes("""The prototype: every request goes through the router, so the VRAM scheduler knows exactly what is
              running and waiting and sets decode's KV limit through kvcached; that is question 1.
              The tenant re-reads its GPU memory budget from a shared file every 50 ms; how it shares compute is question 2.
              The figure only shows how GPU memory is split, not compute, and the KV tier in host RAM is vLLM's own offload.""",
              """原型系统：所有请求都经过 router，所以 VRAM scheduler 精确知道在跑和排队的请求，并通过 kvcached 设 decode 的 KV 上限，这是问题 1。
              tenant 每 50 ms 从共享文件读一次自己的显存预算；它怎么共用算力是问题 2。
              这张图只画了显存怎么分，没有画算力；KV 的主机内存层用的是 vLLM 自带的 offload。"""),
        "story_01_system.png",
        ["• The **router** sees every request, so the **VRAM scheduler** knows what is running and waiting",
         "• It sets decode's KV limit; the **tenant** re-reads its budget every 50 ms",
         "~ Only the split of GPU memory is drawn, not compute. KV tier in host RAM: vLLM's own offload"],
        "One scheduler moves GPU memory between decode's KV cache and the tenant while both keep running.",
        layout="side", text_w=3.4)


def s_scheduler():
    return fig_slide(
        "VRAM Scheduler: One Check Every 100 ms",
        notes("""Every 100 ms the scheduler reads the router's table and computes the KV need: D for the requests running
              and waiting at their final length, A for the arrivals expected in the next second, H a 0.5 GiB headroom.
              Growing happens at the first check: the tenant's budget goes down first, then the limit goes up as far as
              GPU memory is actually free. Shrinking waits for 50 checks in a row and a 1 GiB gap, so the limit does not
              follow every single request.""",
              """每 100 ms 调度器读一次 router 的表，算 KV 需求：D 是在跑和排队的请求长到最终长度要的 KV，A 是未来 1 秒预计到达的请求，H 是 0.5 GiB 余量。
              涨是看到的第一次检查就动手：先降 tenant 的预算，再把上限涨到真正空着的显存为止。
              缩要连续 50 次检查都满足、并且留 1 GiB 的差，免得上限跟着每个请求来回动。"""),
        "story_03_scheduler.png",
        ["❶ **Need = D + A + H**, rounded up to 0.5 GiB, between 2.0 and 12.65 GiB",
         "❷ **Grow at the first check**: tenant's budget down first, then the limit up as far as GPU memory is free",
         "❸ **Shrink after 50 checks in a row** (5 s) and a gap of 1 GiB; the tenant's budget goes up once "
         "the memory is really back"],
        "Growing protects decode, so one check is enough. Shrinking only helps the tenant, so it waits 5 s.",
        layout="tall", text_w=3.9,
        marks=[(0.312, 0.085, "1"), (0.312, 0.328, "2"), (0.312, 0.711, "3")])


def s_tiers():
    s = Slide("Tenant: Fitting the GPU Memory Budget", notes(
        """The tenant adapts to whatever GPU memory it is given. Before every step it reads the budget and picks the
        fastest configuration that fits: the full batch, smaller batches, then activations and part of the weights
        kept in host RAM, and finally paused.
        It steps down at once and steps up only after 3 seconds; its own GPU memory cap follows the budget, so a wrong
        estimate fails the tenant and not the decode engine.""",
        """tenant 给多少显存就用多少。每一步之前读预算，选放得下的最快配置：整批、分小批、再把中间结果和部分权重放到主机内存，最后是暂停。
        降档立刻降，升档等 3 秒；tenant 自己的显存上限跟着预算走，所以估错时出错的是 tenant，不是 decode 引擎。"""))
    path = FIG / "story_02_tenant_tiers.png"
    w = SLIDE_W - 2 * 0.5
    h = w / aspect(path)
    y = BODY_TOP + 0.1
    s.elements.append(Pic(0.5, y, w, h, path, alt="Tenant configurations, from most to least GPU memory"))
    cols = [1.2, 5.6, 2.3, 2.3]
    t = table((SLIDE_W - sum(cols)) / 2, y + h + 0.28, cols,
              [["Config", "How one step of 8 sequences runs", "GPU memory", "Speed, alone"],
               ["0", "all 8 at once", "15.9 GiB", "44.8k tok/s"],
               ["1", "2 batches of 4", "8.7 GiB", "38.7k"],
               ["2", "4 batches of 2", "5.0 GiB", "29.6k"],
               ["3", "8 batches of 1", "3.2 GiB", "19.5k"],
               ["4–6", "activations, then part of the weights, in host RAM", "2.5 → 1.9 GiB", "3.9k → 2.8k"],
               ["7", "paused, state kept in host RAM", "0.4 GiB", "0"]], 16)
    s.elements.append(t)
    s.elements.append(takeaway("Before every step the tenant picks the fastest configuration that fits: down at once, "
                               "up after 3 s. A wrong estimate fails the tenant, not decode."))
    return s


def s_workload():
    return fig_slide(
        "Reference Workload: 11 Minutes at 0.5–4 req/s",
        notes("""This is the workload behind every co-location result on vLLM that follows: an 11-minute request sequence
              whose arrival rate changes by phase between 0.5 and 4 requests per second, 1,185 requests over 32 sessions.
              For the baseline of question 1 we run it twice with no tenant: once with the KV limit fixed at 13 GiB,
              once with the VRAM scheduler moving the limit and nobody using the freed GPU memory.""",
              """后面所有 vLLM 上一起跑的结果都用这条负载：11 分钟的请求序列，到达率在 0.5–4 req/s 之间分段变化，共 1,185 个请求、32 个 session。
              问题 1 的基线是不带 tenant 跑两次：一次 KV 上限固定 13 GiB，一次由 VRAM scheduler 跟着负载调、腾出来的显存没人用。"""),
        "workload.png",
        ["• Arrival rate by phase: 1 → 2 → 3 → 1 → 4 → 0.5 → 2 → 3 → 2 → 1 → 1 req/s; 1,185 requests over 32 sessions",
         "• Baseline for question 1, two runs with no tenant: **full memory** (KV limit fixed at 13 GiB) and "
         "**follows the load** (VRAM scheduler on)"],
        "One 11-minute request sequence is the workload of every co-location result on vLLM that follows.")


def s_baseline():
    return fig_slide(
        "Baseline: KV Limit Following the Load, No Tenant",
        notes("""Two runs on the same request sequence, both without a tenant: in run A the KV limit is flat at 13 GiB,
              in run B the scheduler moves it with the load, and the orange area is GPU memory no longer reserved for
              decode. The TPOT lines of the two runs lie on top of each other: 21.85 against 21.86 ms over all 1,185
              requests. So following the load costs decode nothing measurable, and it frees 8 to 10 GiB at 1 request
              per second and below, about 5 GiB at 2, and nothing from 3 upward. This is round 1, one run each.""",
              """同一条请求序列跑两次，都没有 tenant：Run A 的 KV 上限是 13 GiB 的平线，Run B 由调度器跟着负载调，浅橙色是不再留给 decode 的显存。
              两次的 TPOT 曲线重合：1,185 个请求平均 21.85 ms 对 21.86 ms。
              所以跟着负载调对 decode 没有可测的代价；1 req/s 及以下能腾出 8–10 GiB，2 req/s 约 5 GiB，3 req/s 以上腾不出来。
              这是第 1 轮的数据，各跑一次。"""),
        "baseline_compare_timeline.png",
        ["❶ **Run A, full memory**: KV limit fixed at 13 GiB",
         "❷ **Run B, follows the load**: orange = GPU memory not reserved for decode",
         "❸ **TPOT, queue wait included**: 21.85 against 21.86 ms, B +0.04 % against A; "
         "at most 0.35 % apart in any phase",
         "• Freed: 8–10 GiB at 1 req/s and below, about 5 GiB at 2 req/s, none from 3 req/s",
         "~ Round 1 (Nov 5, GPU 1, 600 W), one run each; no failures, no preemptions"],
        "Letting the KV limit follow the load has no measurable cost for decode.",
        layout="tall", text_w=4.3,
        marks=[(0.048, 0.183, "1"), (0.048, 0.459, "2"), (0.048, 0.735, "3")])


def s_sms_vllm():
    return fig_slide(
        "Question 2: Decode's Idle SMs",
        notes("""Before comparing ways to share compute, one measurement: how fast is decode on vLLM when it may use only
              some of the card's 170 SMs. At 64 SMs it already has 93 to 97 percent of its full speed, and from 80 SMs it is
              at full speed, so about half of the SMs are compute it cannot use.
              Question 2 is how to give that idle compute to the tenant without slowing decode.
              The engine runs in eager mode here, because in default mode with CUDA graphs a green context does not confine it.""",
              """比较共用算力的方式之前先看一个测量：vLLM 上的 decode 只能用整卡 170 个 SM 中的一部分时有多快。64 个 SM 就有全速的 93–97 %，
              80 个以上就是全速，所以大约一半的 SM 是它用不上的算力。问题 2 就是怎么把这部分空闲算力给 tenant，同时不拖慢 decode。
              这里引擎用 eager 模式，因为默认模式（CUDA graph）下 green context 限制不住引擎。"""),
        "decode_vs_sms_vllm.png",
        ["• 93–97 % of full speed on 64 SMs; full speed (within 1 %) from 80 SMs",
         "• About half of the 170 SMs are compute decode cannot use",
         "• 4 or more requests: 128 SMs are about 3.5 % faster than all 170 (cause not looked into)",
         "~ vLLM alone, eager mode; speed against the same engine on all 170 SMs"],
        "Decode reaches full speed on about 80 of 170 SMs. Question 2: how to give the idle compute to the tenant "
        "without slowing decode.",
        layout="side", text_w=3.7)


def s_sms_sim():
    return fig_slide(
        "Simulated Decode Step: The Same Shape",
        notes("""The same measurement on the simulated decode step: one decode step with the shape of Llama-3-8B and random
              weights. The shape is the same as on vLLM: it first reaches 90 percent of full speed at 56, 72 and 80 SMs for
              1, 4 and 8 or 14 requests. This matters because two later checks, the ones on GPU internal bandwidth,
              were done on this simulated step and not on vLLM.""",
              """同样的测量放在模拟的 decode 步上（和 Llama-3-8B 同样形状的一步 decode，随机权重）。形状和 vLLM 上一样：
              第一次到全速 90 % 以上的 SM 数是 56（1 个请求）、72（4 个）、80（8 和 14 个）。
              这一点要紧，因为后面关于 GPU 内部带宽的两个验证是在这个模拟步上做的，不是在 vLLM 上。"""),
        "decode_vs_sms.png",
        ["• One decode step with the shape of Llama-3-8B, random weights",
         "• First at 90 % of full speed or more: 56 SMs (1 request), 72 (4), 80 (8 and 14)",
         "~ Vertical line by the same rule as on vLLM: at 128 SMs because the 8-request line is at 95 % and "
         "91 % at 96 and 112 SMs"],
        "The simulated decode step has the same shape as vLLM; the slides that use it later say so.",
        layout="side", text_w=3.7)


def s_four_methods():
    s = Slide("Four Ways to Share Compute", notes(
        """Of the many ways we tried, these four are the useful ones; GPU memory is handled by the VRAM scheduler in all of them.
        The idle gate lets the tenant compute only in the gaps between decode steps. MPS with a 20 percent limit and the
        dynamic green context give the tenant fewer SMs, fixed or following the arrival rate.
        The latency SLO gives the tenant all SMs but makes it sleep after each step, longer when decode is slower than the target.""",
        """试过很多种方式，这里只讲有用的四种；四种里显存那一半都一样，由 VRAM scheduler 管。
        空闲门让 tenant 只在两步 decode 之间的空隙里算。MPS 限 20 % 和动态 green context 是少给 SM，一个固定、一个跟着到达率变。
        延迟 SLO 是 SM 全给，但 tenant 每一步之后歇一会儿，decode 比目标慢就多歇。"""))
    tk = takeaway("wait for gaps (idle gate), give the tenant fewer SMs (fixed, or following the load), "
                  "or give it less time (latency SLO).", "Four ways")
    names = ["q2_gate.png", "q2_mps20.png", "q2_green.png", "q2_slo.png"]
    alts = ["Idle gate", "MPS limit of 20 %", "Dynamic green context", "Latency SLO"]
    gx, gy = 0.25, 0.12
    cw = (SLIDE_W - 2 * 0.3 - gx) / 2
    h1 = cw / aspect(FIG / names[0])
    h2 = cw / aspect(FIG / names[2])
    avail = tk.y - 0.15 - BODY_TOP
    scale = min(1.0, (avail - gy) / (h1 + h2))
    cw, h1, h2 = cw * scale, h1 * scale, h2 * scale
    x0 = (SLIDE_W - 2 * cw - gx) / 2
    y0 = BODY_TOP + (avail - (h1 + h2 + gy)) / 2
    pos = [(x0, y0, h1), (x0 + cw + gx, y0, h1), (x0, y0 + h1 + gy, h2), (x0 + cw + gx, y0 + h1 + gy, h2)]
    for n, a, (x, y, h) in zip(names, alts, pos):
        s.elements.append(Pic(x, y, cw, h, FIG / n, alt=a + " (schematic)"))
    s.elements.append(tk)
    return s


def s_idle_gate():
    s = Slide("Idle Gate: No Gaps to Use", notes(
        """The idle gate protects decode, its TPOT is only 1 percent worse than with no tenant, but the tenant finished
        2 training steps in 11 minutes. The reason is in the table: whenever a request is running, decode steps follow
        one another with no time in between, so the GPU has a decode step on it 93 to 100 percent of the time.
        The engine is idle only when there is no request at all. So on a decode-only node the two tasks have to run at the same time.""",
        """空闲门保护了 decode（TPOT 只比没有 tenant 时慢 1 %），但 tenant 在 11 分钟里只完成了 2 步训练。原因在表里：只要有请求在跑，
        decode 的步就是一步接一步，GPU 上有 decode 步在跑的时间占 93–100 %。引擎只有在一个请求都没有时才空闲。
        所以在 decode 专用的节点上，两个任务只能同时跑。"""))
    tk = takeaway("On a decode-only node an optimised decode leaves no usable gaps: "
                  "the two tasks have to run at the same time.")
    path = FIG / "q2_gate.png"
    w = 7.3
    h = w / aspect(path)
    y = BODY_TOP + 0.12
    s.elements.append(Pic(MX, y, w, h, path, alt="Idle gate (schematic)"))
    cols = [1.45, 1.75, 1.95]
    t = table(MX + w + 0.3, y + 0.1, cols,
              [["Arrival rate", "Decode steps per second", "Time with a decode step on the GPU"],
               ["0.5 req/s", "49", "about 100 %"],
               ["1 req/s", "72", "93 %"],
               ["2 req/s", "75", "about 100 %"],
               ["3 req/s", "66", "100 %"]], 15, aligns=["l", "c", "c"])
    s.elements.append(t)
    ty = max(y + h, y + 0.1 + table_h(t)) + 0.22
    s.elements.append(Text(0.6, ty, SLIDE_W - 1.2, tk.y - 0.1 - ty, paras(
        ["• **Decode**: TPOT +1 % against no tenant. **Tenant**: 2 training steps finished in 11 minutes",
         "• With a request running, decode steps follow one another; the engine is idle only with no request at all"]),
        anchor="m"))
    s.elements.append(tk)
    return s


def s_compare():
    return fig_slide(
        "Sharing Compute: The Other Three Methods",
        notes("""Each bar is decode's TPOT with the queue wait in it, against the same statistic with no tenant in the same round.
              At low load, where the tenant runs, giving it fewer SMs slows decode evenly, so the tail equals the average;
              the latency SLO keeps the average at plus 10 percent but the tail is plus 26 to 28, because it only shortens
              the time the tenant works. At 3 requests per second everything is near the baseline because the tenant is almost paused.
              At 4 the tenant is fully paused and decode is still 17 to 40 percent slower: that is the next slide.""",
              """每根柱子是含排队的 decode TPOT，和同一轮没有 tenant 时的同一个统计量比。低负载、tenant 在跑时，少给 SM 的两种让 decode 均匀变慢，
              尾部和平均差不多；延迟 SLO 平均是 +10 %，尾部却是 +26–28 %，因为它只缩短 tenant 干活的时间。
              3 req/s 时都接近基线，因为 tenant 基本暂停。4 req/s 时 tenant 完全暂停，decode 却还慢 17–40 %，这是下一页的事。"""),
        "q2_compare.png",
        ["❶ **0.5–2 req/s**, tenant running. Fewer SMs: p90 about equal to the average. "
         "Latency SLO at 0.5 req/s: average +10 %, p90 +26 to +28 %",
         "❷ **3 req/s**: all within +1 to +5 %; the tenant is almost paused",
         "❸ **4 req/s**: tenant paused, decode still +17 to +40 %",
         "❹ **Tenant**: the green context trains 40–70 % more than MPS 20 %, for 3–4 points more slowdown",
         "~ Against the same round with no tenant (Nov 9, one run each)"],
        "Fewer SMs for the tenant is cheaper than less time: 1.5–1.7 % decode slowdown per 1k tenant tok/s, "
        "against 2.4 % for the latency SLO (at 1 req/s).",
        layout="side", text_w=3.9, size=17,
        marks=[(0.192, 0.110, "1"), (0.180, 0.556, "2"), (0.510, 0.556, "3"), (0.846, 0.556, "4")])


def s_four_rps():
    s = Slide("4 req/s: The GPU Memory Cost of a Paused Tenant", notes("""At 4 requests per second the tenant is paused and uses no compute, but it still holds 0.3 to 1.3 GiB, so
              decode's KV limit cannot reach the baseline's 12.65 GiB. At this rate the baseline itself is already
              queuing and only just keeps up, so one or two fewer requests in flight is enough for the queue to build
              up. This is the knee from the start of the talk: below it a little GPU memory more or less does not
              matter, at the knee every bit counts. The size of the number depends on how long the phase lasts, 60
              seconds here, so it shows a direction, not a fixed cost.""",
              """4 req/s 时 tenant 已经暂停、不占算力，但它还占着 0.3–1.3 GiB 显存，所以 decode 的 KV 上限到不了基线的 12.65 GiB。
              这一档基线自己已经在排队、刚好跟得上，少放一两个请求就会越排越长。
              这正是开头讲的拐点：拐点以下显存多一点少一点没区别，到了拐点每一点都算数。
              这个数和这一档持续多久有关（这里 60 秒），只说明方向，不是固定的代价。"""))
    tk = takeaway("At the knee even the GPU memory a paused tenant keeps slows decode. At high load the tenant has to "
                  "give all of it back, which the prototype cannot do yet.")
    crop = (672, 648, 1310, 1124)
    path = FIG / "q2_compare.png"
    y0 = BODY_TOP + 0.05
    h = 3.55
    w = h * aspect(path, crop)
    s.elements.append(Pic(MX + 0.1, y0, w, h, path, crop, "Decode at 4 req/s (panel of the comparison figure)"))
    tx = MX + 0.1 + w + 0.35
    cols = [1.45, 2.6, 2.0, 1.75]
    scale = (SLIDE_W - MX - tx) / sum(cols)
    cols = [c * scale for c in cols]
    t = table(tx, y0 + 0.12, cols,
              [["Arrival rate", "Tenant", "What decode pays", "Decode, average"],
               ["0.5–1 req/s", "runs all the time", "compute", "+9 to +14 %"],
               ["2 req/s", "paused about half the time", "compute, less of it", "+4 to +9 %"],
               ["3 req/s", "almost paused", "almost nothing", "+1 to +3 %"],
               ["**4 req/s**", "**paused**", "**GPU memory**", "**+17 to +40 %**"]], 15,
              shade={4: C_ORANGE_BG})
    s.elements.append(t)
    s.elements.append(Text(tx, y0 + 0.12 + table_h(t) + 0.08, sum(cols), 0.4, paras(
        ["~ TPOT with queue wait, against the same phase with no tenant"])))
    ty = y0 + h + 0.15
    s.elements.append(Text(0.6, ty, SLIDE_W - 1.2, tk.y - 0.1 - ty, paras(
        ["• The paused tenant still holds 0.3–1.3 GiB: decode's KV limit stays at 12.0–12.5 GiB "
         "instead of 12.65 GiB",
         "• The baseline is already queuing (1.3 s wait) and only just keeps up; a little less KV and "
         "the queue builds up"]), anchor="m"))
    s.elements.append(tk)
    return s


def s_observation():
    return fig_slide(
        "Question 3: A Slowdown Neither SMs nor GPU Memory Explains",
        notes("""By the two things we know, decode should not slow down here. The tenant has 32 SMs and decode the other
              138, while decode is at full speed from 80; and decode's KV limit is the same as with no tenant, far
              above what it uses. Yet next to the tenant decode runs at 91 to 93 percent of its full speed. So the two
              tasks contend for something that is neither SMs nor GPU memory capacity.""",
              """按我们已经知道的两件事，decode 在这里不应该变慢。
              tenant 只拿 32 个 SM，其余 138 个归 decode，而 decode 到 80 个就是全速；它的 KV 上限也和没有 tenant 时一样，离实际用量还很远。
              可是和 tenant 一起跑时 decode 只有全速的 91–93 %。
              所以两个任务在争用的既不是 SM，也不是显存的容量。"""),
        "q3_observation.png",
        ["• **By SMs, no slowdown**: the tenant has 32, decode the other 138, and decode is at full speed from 80",
         "• **By GPU memory, none either**: same KV limit as with no tenant, far above what decode uses",
         "• **Measured**: 91 / 91 / 93 % of full speed at 0.5 / 1 / 2 req/s, against the same round with no tenant"],
        "With idle SMs and idle GPU memory, decode still loses 7–9 % of its speed next to the tenant: "
        "what are the two tasks contending for?")


def s_host_link():
    return fig_slide(
        "Ruled Out First: The Link Between Host RAM and the GPU",
        notes("""The first suspect is the link between host RAM and the GPU, because decode loads its KV over it and the tenant
              copies over it too. The link can carry 13.5 GiB per second and on average 1.9 was used, 14 percent.
              A KV load of decode takes 55.7 ms alone and 59.6 ms when it meets a tenant copy, and that happened in only
              89 of 1,176 loads. So this link is empty most of the time and cannot explain the slowdown.""",
              """第一个怀疑对象是主机内存和 GPU 之间的链路，因为 decode 从这里取 KV，tenant 也在这里拷贝。链路能传 13.5 GiB/s，平均只用了 1.9 GiB/s（14 %）。
              decode 取一次 KV 单独是 55.7 ms，和 tenant 的拷贝撞上时是 59.6 ms，而 1,176 次里只撞上 89 次。
              所以这条链路大部分时间是空的，解释不了 decode 的变慢。"""),
        "q3_host_copy.png",
        ["• The link can carry 13.5 GiB/s; 1.9 GiB/s (14 %) was used on average, "
         "with a copy in progress about 12 % of the time",
         "• One KV load of decode (768 MiB): 55.7 ms alone, 59.6 ms (+7 %) when it meets a tenant copy, "
         "which happened in 89 of 1,176 loads",
         "~ Round 2, the run with the most tenant copies (MPS with no limit); every copy was logged"],
        "The link between host RAM and the GPU is idle most of the time; it cannot explain decode's slowdown.")


def s_internal_bw():
    return fig_slide(
        "One Level Down: GPU Internal Bandwidth",
        notes("""So we go one level down, inside the GPU. GPU internal bandwidth is the bandwidth between the SMs and GPU
              memory, through the L2 cache and the memory interface that the whole card shares, nominally 1.78 TB per
              second on this card; it is not the host link of the previous slide. SMs can be given to one task or the
              other, but this bandwidth exists once; this picture is inferred from the numbers, not observed inside
              the chip. The question is whether it is the bottleneck and the cause of the contention.""",
              """所以往下一层，看 GPU 内部。
              GPU 内部带宽指 SM 和显存之间每秒能传多少数据，经过整卡共用的 L2 缓存和显存接口，这张卡标称 1.78 TB/s；它和上一页的主机链路不是一回事。
              SM 可以分给这个或那个任务，但这份带宽整卡只有一份；这个结构是从数字推断的，不是在芯片内部看到的。
              问题是：它是不是瓶颈，是不是争用的原因。"""),
        "q3_shared_path.png",
        ["**GPU internal bandwidth**: the bandwidth between the SMs and GPU memory",
         "• Through the L2 cache and the memory interface, shared by the whole card; nominal 1.78 TB/s here",
         "• Inside the GPU: not the link to host RAM",
         "• SMs can be split between tasks; this bandwidth exists once",
         "~ Inferred from the numbers, not observed inside the chip"],
        "Is GPU internal bandwidth the bottleneck, and the cause of the contention?",
        layout="side", text_w=4.2, label="Question")


def s_check1():
    return fig_slide(
        "Check 1: Decode Alone and GPU Internal Bandwidth",
        notes("""First check: is decode on its own limited by GPU internal bandwidth? The data decode reads from GPU
              memory per second grows with its SMs and flattens at about 80 SMs, at 75 to 79 percent of the nominal
              bandwidth, exactly where its speed tops out. One caution: traffic is bytes per step divided by step
              time, so the two curves are the same curve by construction. The real evidence is that three loads with
              different bytes per step stop at the same GB per second, that the hardware counter agrees, and that a
              prefill segment shows no plateau.""",
              """验证一：decode 自己是不是卡在 GPU 内部带宽上？
              decode 每秒从显存读的数据随 SM 数增长，到约 80 个 SM 就平了，停在标称带宽的 75–79 %，正好是它的速度到顶的地方。
              要小心：流量 = 每步字节数 ÷ 步长，两条曲线本来就是同一条。
              真正的证据是：三种每步字节数不同的负载停在同一个 GB/s 上，硬件计数器对得上，对照的 prefill 没有平台。"""),
        "q3_bandwidth.png",
        ["• Decode's traffic flattens at about 80 SMs (75–79 % of the nominal 1.78 TB/s), where its speed tops out",
         "• Three loads with different bytes per step (15.8 / 18.3 / 21.6 GB) stop at the same GB/s",
         "~ Left: simulated decode step; right: vLLM. The hardware counter agrees with the left panel (median error "
         "0.5 %); a prefill segment, measured the same way, has no plateau"],
        "Three different loads level off at the same traffic: past about 80 SMs the limit on decode is "
        "GPU internal bandwidth, not SM compute.")


def s_check2():
    return fig_slide(
        "Check 2: A Bandwidth Workload Next to Decode",
        notes("""Second check: we build a task that does nothing but move data in GPU memory at a rate we set, the
              bandwidth workload, and run it on SMs decode does not need. Present but idle, it leaves decode
              unaffected; then decode slows by about 6 percent for every 100 GB per second it moves, almost a straight
              line. The red point is the real tenant: at the same traffic it costs 1.5 to 1.9 times as much, so moving
              data explains most of its cost but not all. All of this is on the simulated decode step.""",
              """验证二：构造一个只在显存上搬数据、速率可以设定的任务（bandwidth workload），放在 decode 用不上的 SM 上。
              它在场但不搬数据时 decode 不受影响；之后它每秒多搬 100 GB，decode 就慢约 6 %，接近直线。
              红点是真实的 tenant：同样的流量，它的代价是这条线的 1.5–1.9 倍，所以搬数据能解释它代价的一大半，不是全部。
              这些都是在模拟 decode 上测的。"""),
        "q3_aggressor.png",
        ["• **Bandwidth workload**: a constructed task that only moves data in GPU memory, at a set rate",
         "• Present but idle: decode −0.9 to +0.6 %. Then about +6 % per 100 GB/s, close to a straight line",
         "• The real tenant (red) costs 1.5–1.9 times the line at the same traffic",
         "~ Simulated decode step with more SMs than the 80 it needs; slowdown against the same decode with "
         "no second task"],
        "Decode slows in proportion to the data a neighbour moves, with SMs to spare. "
        "Moving data explains most of the real tenant's cost, not all of it.")


def s_two_directions():
    s = Slide("Scheduling GPU Internal Bandwidth: Two Directions", notes(
        """SMs and GPU memory we can already move between the two tasks; can we do the same with GPU internal bandwidth?
        The only tool that splits it is MIG, and a MIG partition cannot be changed while tasks run; this card does not
        even support MIG, so this is from NVIDIA's documentation. So it has to be managed in software, from the tenant's side.
        The tenant's traffic is tokens trained per second times data moved per token, which gives two directions:
        limit the first factor with a budget, or shrink the second by changing the tenant's code.""",
        """SM 和显存我们已经能在两个任务之间让来让去，GPU 内部带宽能不能也这样？能直接切带宽的工具只有 MIG，而 MIG 的划分不能在运行中改；
        这张卡也不支持 MIG，所以这一条来自 NVIDIA 的文档。因此只能从 tenant 这一侧用软件来管。
        tenant 占用的带宽 = 每秒训练的 token 数 × 每个 token 搬的数据量，由此有两个方向：给额度管住前一项，或者改 tenant 的代码减小后一项。"""))
    tk = takeaway("No hardware control can be adjusted while the tasks run, so GPU internal bandwidth has to be "
                  "managed from the tenant's side, in software.")
    y = BODY_TOP + 0.15
    s.elements.append(Text(0.6, y, SLIDE_W - 1.2, 1.2, paras(
        ["• SMs and GPU memory can already be moved between the two tasks as the load changes",
         "• **MIG** is the only tool that splits this bandwidth: fixed sizes, and tasks must stop before a change "
         "(NVIDIA's documentation; no MIG on the RTX 5090)"])))
    # the equation
    ey, eh = y + 1.62, 1.0
    bx = [0.75, 5.05, 9.25]
    bw = [3.6, 3.5, 3.5]
    texts = ["**Tenant's use of GPU internal bandwidth**", "**Tokens trained per second**", "**Data moved per token**"]
    fills = [C_GREY_BG, C_BLUE_BG, C_ORANGE_BG]
    for x, w, tx, f in zip(bx, bw, texts, fills):
        s.elements.append(card(x, ey, w, eh, [tx], f, size=20, align="c"))
    s.elements.append(label(bx[0] + bw[0], ey, bx[1] - bx[0] - bw[0], eh, "=", 32))
    s.elements.append(label(bx[1] + bw[1], ey, bx[2] - bx[1] - bw[1], eh, "×", 32))
    dy = ey + eh + 0.12
    dh = tk.y - 0.2 - dy
    d1 = paras(["**Direction 1**", "limit it in software", "~ a budget: the tenant works, then pauses"], 20, align="c")
    d2 = paras(["**Direction 2**", "change the tenant's code", "~ the same training, less data moved"], 20, align="c")
    for d in (d1, d2):
        d[0].after, d[1].after, d[2].size = 2, 4, 16
    s.elements.append(Text(bx[1] - 0.3, dy, bw[1] + 0.6, dh, [Para([Run("↑")], 22, align="c", after=2)] + d1, anchor="t"))
    s.elements.append(Text(bx[2] - 0.3, dy, bw[2] + 0.6, dh, [Para([Run("↑")], 22, align="c", after=2)] + d2, anchor="t"))
    s.elements.append(tk)
    return s


def s_simple_budget():
    return fig_slide(
        "Direction 1: A Simple Bandwidth Budget",
        notes("""The simplest version of direction 1. What is known is one number: the tenant moves 13.95 MB per token,
              measured once beforehand with the hardware counter; at run time the tenant cannot tell its own traffic from
              decode's. What is assumed is that every layer moves the same amount, 57 GB per step over 197 checkpoints,
              0.29 GB each. With a budget of 50 GB per second, a number we picked by hand, each layer gets a slot of
              5.8 ms, and the tenant sleeps until the end of its slot.""",
              """方向一最简单的做法。已知的只有一个数：tenant 每训练一个 token 搬 13.95 MB，事先用硬件计数器量一次；运行时它分不出自己和 decode 的流量。
              假设的是每一层搬的一样多：一步 57 GB 摊到 197 个检查点上，每段 0.29 GB。
              额度取每秒 50 GB（人定的数），于是每一层分到 5.8 毫秒的时间格，tenant 算完一层就睡到这一格结束。"""),
        "bws_naive.png",
        ["❶ **Known**: 13.95 MB moved per token, measured once with the tenant alone; an average over the step",
         "❷ **Assumed**: every layer moves the same, 57 GB per step ÷ 197 checkpoints = 0.29 GB",
         "❸ **Schedule**: a budget of 50 GB/s (about 3 % of the nominal bandwidth, picked by hand) gives each "
         "layer a slot of 5.8 ms",
         "~ Tenant on a 32-SM green context; decode not limited"],
        "The simplest budget: one measured number, spread evenly over the layers.",
        layout="tall", text_w=4.0)


def s_budget_result():
    return fig_slide(
        "The Simple Budget Next to Decode on vLLM",
        notes("""Next to decode on vLLM the budget works as a trade: the tenant gives up about half of its progress, and
              decode's slowdown goes from about 9.7 to about 5.7 percent, each against decode alone in its own round.
              But the dashed line is what the bandwidth workload costs at a steady 50 GB per second, 3 to 3.5 percent:
              the real tenant costs 1.6 to 2 times that. So the question is whether the tenant really moves 50 GB per
              second all the time. Caveat: the two bars are from different nights, one run each.""",
              """在 vLLM 上和 decode 一起跑时，额度是在拿训练进度换：tenant 让出约一半的进度，decode 的变慢从约 +9.7 % 降到约 +5.7 %（各自和自己那一轮里单独跑的 decode 比）。
              但虚线是 bandwidth workload 稳定在每秒 50 GB 时的代价（3.0–3.5 %），真实 tenant 是它的 1.6–2.0 倍。
              所以要问：这每秒 50 GB 是不是真的一直按 50 GB 在搬。注意两根柱子不是同一晚测的，各一次运行。"""),
        "bws_naive_result.png",
        ["• The tenant gives up about half its progress; decode's slowdown goes from about +9.7 % to about +5.7 %",
         "• Steady traffic of 50 GB/s costs +3.0 to +3.5 % (dashed line): the real tenant costs 1.6–2.0 times that",
         "~ Each bar against decode alone of its own round (Nov 5 and Nov 16, one run each); dashed line measured "
         "on the simulated decode step"],
        "The budget buys decode speed with tenant progress, but the real tenant costs more than steady traffic "
        "of the same 50 GB/s.")


def s_budget_trace():
    return fig_slide(
        "Budget Kept on Average, Not at the Peaks",
        notes("""This is the tenant's actual traffic over time, without the budget on top and with it below. The average
              is roughly kept at 56 GB per second, but the peaks are untouched: over 12 ms, about one decode step, the
              highest window is still 609 GB per second, twelve times the budget. The budget only makes the peaks
              fewer, and almost half of the data moves while the traffic is above twice the budget. So the budget is
              an average, not an upper bound; the peaks come four per step, always at the same place.""",
              """这是 tenant 实际占用的带宽随时间的变化，上面不给额度，下面给额度。
              平均值大体守住了（每秒 56 GB），但峰值一点没降：在 12 毫秒（约 decode 的一步）里最高还是每秒 609 GB，是额度的 12 倍。
              额度只是让尖峰变稀了，将近一半的数据是在流量超过额度两倍时搬的。
              所以额度是平均值，不是上限；尖峰每一步四个，位置固定。"""),
        "bws_naive_trace.png",
        ["• Mean 56 GB/s with the budget (12 % over it): roughly kept",
         "• The peaks are untouched: the highest 12 ms window is still 609 GB/s, 12 times the budget",
         "• They only become fewer: 12 → 4 per second",
         "• 47 % of the data moves above twice the budget",
         "~ Tenant alone on 32 SMs; 12 ms is about one decode step"],
        "The simple budget is an average, not an upper bound. Four peaks per step pass straight through "
        "the per-layer checks.",
        layout="side", text_w=3.7)


def s_profile():
    return fig_slide(
        "Profile: Where the Tenant Moves Its Data",
        notes("""To see where the peaks come from we profile one step of the tenant segment by segment. More than half of
              the data, 31.4 of 57.2 GB per step, is moved by the output layer and the loss, as one piece of 7.96 GB
              with no checkpoint inside: these are the four peaks of a step. The even split was far off: it booked
              0.29 GB for every segment, while a real layer moves 0.11 to 0.15 GB and this piece 27 times the booked
              amount. So first change that piece, then do the accounting by measured segments.""",
              """要知道尖峰从哪来，就把 tenant 的一步按段拆开量。
              一半以上的数据（一步 57.2 GB 中的 31.4 GB）在输出层和 loss 上，而且是一整块 7.96 GB、中间没有检查点：这就是每一步的四个尖峰。
              平均摊的假设差得很远：每段记 0.29 GB，实际一层只有 0.11–0.15 GB，而这一块是所记的 27 倍。
              所以先改这一块，再按实测的分段记账。"""),
        "prof_trace.png",
        ["• **Output layer and loss: 31.4 of 57.2 GB per step (55 %)**, in about 21 % of the time",
         "• One piece of 7.96 GB with no checkpoint inside: the four peaks of a step",
         "• The even split booked 0.29 GB per segment; a layer moves 0.11–0.15 GB, this piece 27 times the "
         "booked amount",
         "~ Tenant alone on 32 SMs. In the figure: micro-batch = batch, block = layer"],
        "More than half of the data moves in one piece that cannot be paused: change that piece first "
        "(direction 2), then budget by measured segments.",
        layout="tall", text_w=4.6)


def s_change1():
    return fig_slide(
        "Change ①: Output Layer and Loss in Vocabulary Blocks",
        notes("""Change 1 replaces the algorithm of the output layer and loss. Before, the scores of every position over
              all 151,936 words were one large tensor that every operator read and rewrote; now the vocabulary is cut
              into blocks and processed in two passes, so the large tensor never exists and the tenant can pause
              between blocks. With blocks of 4,096 words the tenant moves 39 percent less data per step than the usual
              tenant, and the largest piece without a pause drops from 7.97 to 0.18 GB. The price is a third matrix
              product, 13 percent slower when alone, and the output weights must be frozen, which holds for LoRA.""",
              """改动一换掉输出层和 loss 的算法。
              原来每个位置在全部 151,936 个词上的分数是一个大张量，每个操作都读一遍、再写一遍；现在把词表切成块、分两遍算，大张量从头到尾不存在，块与块之间可以停。
              每块 4,096 个词时，一步搬的数据比普通 tenant 少 39 %，停不下来的最大一块从 7.97 GB 降到 0.18 GB。
              代价是多一次矩阵乘法，单独跑慢 13 %；它要求输出层权重不参与训练，LoRA 满足。"""),
        "prof_variants.png",
        ["• **Before**: the scores of all 151,936 words are one large tensor; every operator reads and rewrites it",
         "• **Now**: the vocabulary in blocks, two passes; the large tensor never exists; a pause fits between blocks",
         "~ Chosen block: 4,096 words; 13 % slower alone (a third matrix product); needs frozen output weights, "
         "as in LoRA. In the legend, blocks = layers"],
        "Change ① moves 39 % less data per step than the usual tenant (57.2 → 35.0 GB); the largest piece "
        "without a pause goes from 7.97 GB to 0.18 GB.")


def s_change2_layers():
    return fig_slide(
        "Change ②: torch.compile on the Transformer Layers",
        notes("""Change 2 uses PyTorch's own torch.compile. Without it PyTorch launches each operator as it meets it, so
              every intermediate result is written to GPU memory and read back; torch.compile turns a run of element-
              wise operators into one kernel that reads the input once and keeps the values in between inside the SMs.
              In this example 8 operators become one and 14.7 MB written becomes 1.84 MB. Each layer is compiled on
              its own so the checkpoints between layers stay; matrix products are not merged.""",
              """改动二用 PyTorch 自带的 torch.compile。
              不编译时 PyTorch 执行到哪就发一个 GPU 计算，每个中间结果都先写进显存、再读出来；torch.compile 把一串逐元素的操作生成一个 kernel，输入只读一次，中间的值留在 SM 里。
              图里的例子是 8 个操作变成 1 个，写出的数据从 14.7 MB 变成 1.84 MB。
              每层单独编译，层与层之间的检查点都留着；矩阵乘法不会被合并。"""),
        "bwr_compile_layer.png",
        ["• A run of element-wise operators becomes one kernel: here 8 operators → 1, 14.7 MB written → 1.84 MB",
         "• Each layer is compiled on its own, so the checkpoints between layers stay",
         "~ Schematic; operators and sizes as recorded on the CPU. Matrix products are library calls and are not merged"],
        "Change ② removes the trips to GPU memory between small operators, not the matrix products.")


def s_change2_head():
    return fig_slide(
        "Change ②: torch.compile on the Output Layer",
        notes("""The same tool on the output layer. After change 1, every vocabulary block still has six small operators
              between its two matrix products, each rewriting the block's scores, and a step has 4 batches times 2 passes
              times 38 blocks of them. We write the per-block computation of each pass as one function and compile it,
              so the six operators become one kernel. This needed a rewrite first: the code of change 1 used in-place
              updates and indexed writes, which the compiler does not merge easily.""",
              """同一个工具用在输出层上。改动一之后，每个词表块的两次矩阵乘法之间还有 6 个小操作，每个都把这一块的分数读出来再写回去；
              一步里有 4 批 × 2 遍 × 38 块。把一个词表块在每一遍里的计算各写成一个函数再编译，6 个操作就合成一个 kernel。
              这里要先改写代码：改动一的写法里有原地修改和按下标读写，编译器不容易并到一起。"""),
        "bwr_fuse_block.png",
        ["• After change ①, 6 small operators sit between the two matrix products of every vocabulary block",
         "• Compiled as one function per pass they become one kernel; the code first had to be rewritten element-wise",
         "~ Schematic; sizes follow from the tensor shapes; a step has 4 batches × 2 passes × 38 blocks"],
        "The same tool on the output layer: between the two matrix products of a block, "
        "the scores are read once and written once.")


def s_bytes():
    return fig_slide(
        "Both Changes: Data Moved per Step",
        notes("""Adding the changes one after another, each one removes exactly the part it targets: change 1 the output layer
              and loss, change 2 on the layers the 24 layers, change 2 on the output layer the output layer again.
              With both, the tenant moves 62 percent less data per step, trains as fast as the usual tenant when alone,
              and can pause after every layer and every vocabulary block. This is the tenant alone; the result next to
              decode comes later. The training itself is unchanged within numerical error.""",
              """改动依次叠加，每一步减的正好是它针对的那一部分：改动一减输出层和 loss，改动二用在 24 层上减 24 层，用在输出层上再减输出层。
              两处都做之后，一步搬的数据少 62 %，单独跑的速度和普通 tenant 一样，每一层、每一个词表块之后都能停。
              这是 tenant 单独跑的数据，和 decode 一起跑的结果在后面。训练内容在数值误差范围内不变。"""),
        "bwr_bytes.png",
        ["• Each change removes the part it targets: ① output layer and loss, ② the 24 layers, then the output layer",
         "• Same speed alone (11.6k against 11.5k tok/s); a pause fits after every layer and every vocabulary block",
         "~ Tenant alone on 32 SMs; percentages against the usual tenant; training unchanged within numerical error"],
        "With both changes the tenant moves 62 % less data per step (57.2 → 21.9 GB) at the same training speed.")


def s_chunks():
    return fig_slide(
        "Back to Direction 1: Pauses by the Profile's Table",
        notes("""Back to direction 1, now with correct accounting. The profile gives a table of every segment of a batch
              and the data it moves, 127 segments and 5.56 GB for the changed tenant, and we cut it into chunks of
              budget times a 12 ms window, 0.6 GB; the chunks are equal in data, not in layers. After each chunk the
              tenant sleeps until data moved so far divided by the budget; a chunk that was late gets no pause and the
              time is made up later. One pause after the whole step is the special case of an infinite window.""",
              """回到方向一，这次把账记对。
              profile 给出一张表：一批里每一段搬多少数据（改过的 tenant 是 127 段、共 5.56 GB），再按“额度 × 12 毫秒时间窗 = 0.6 GB”切成块；块是按数据量切的，不是按层数。
              每搬完一块，tenant 睡到“已搬的数据量 ÷ 额度”这个时刻；迟到的块不睡，欠的时间后面补。
              整步算完再歇一次是时间窗取无穷大的特例。"""),
        "bwr_chunks_detail.png",
        ["❶ **Table**: the 127 segments of a batch and the data each one moves (5.56 GB); a pause is possible "
         "between any two",
         "❷ **Chunks**: budget × window = 50 GB/s × 12 ms = 0.6 GB",
         "❸ Equal in data, not in layers: 7, 41 and 5 segments",
         "❹ After each chunk, sleep until data moved ÷ budget; a late chunk gets no pause and the time is "
         "made up later"],
        "The accounting uses the data measured for each segment, not an assumption.",
        layout="tall", text_w=4.2)


def s_usual_chunks():
    return fig_slide(
        "Usual Tenant: One Piece the Chunks Cannot Cut",
        notes("""The same cutting on the usual tenant shows why the order matters. Its output layer and loss are one segment
              of 7.96 GB, so one chunk comes out at 8.07 GB among chunks of about 0.6 GB.
              That chunk moves in about 20 ms where the budget would allow about 160, and a pause of about 140 ms follows:
              right on average, but for those 20 ms the budget has no control.
              So pausing by the table has to come after changing the tenant.""",
              """同样的切法用在普通 tenant 上，就能看出顺序为什么重要。它的输出层和 loss 是一整段 7.96 GB，所以切出来一块 8.07 GB，别的块只有约 0.6 GB。
              这一块约 20 毫秒就搬完了，而按额度应该用约 160 毫秒，所以后面跟着约 140 毫秒的停顿：平均是对的，但那 20 毫秒里额度管不到。
              所以按表切块必须排在改 tenant 之后。"""),
        "bws_chunks.png",
        ["• Same cutting on the usual tenant: one chunk of 8.07 GB among chunks of about 0.6 GB",
         "• It moves in about 20 ms where the budget allows about 160 ms; a pause of about 140 ms follows",
         "• Right on average, out of control for those 20 ms"],
        "The table gets the accounting right, but the chunks are even only when every segment is small: "
        "pauses by the table come after the changes to the tenant.",
        layout="side", text_w=3.7)


def s_pacing():
    return fig_slide(
        "Traffic Against the Budget, Tenant Alone",
        notes("""Does the budget hold now? This is the measured traffic of the tenant alone, usual tenant on the left and
              tenant with both changes on the right: the average is kept everywhere, but for the usual tenant the four
              peaks stay at 610 GB per second. For the changed tenant the median 12 ms window is at the budget, yet
              the highest window is still 96, as with no budget, because the slow output layer falls behind and the
              backward pass then catches up at full speed. So the current rule guarantees the average, not an upper
              bound; a bound needs accounting without catch-up, which is on the to-do list.""",
              """现在额度守住了吗？
              这是 tenant 单独跑时实测的流量，左列普通 tenant，右列两处都改的 tenant：平均值都守住了，但普通 tenant 的四个尖峰原样留着，最高的 12 毫秒还是每秒 610 GB。
              改过的 tenant 中位数到了额度，但最高的窗口仍是 96，和不给额度时一样，因为输出层那一段比额度还慢、落后了，到反向那一段就全速追。
              所以现在的规则保证的是平均值，不是上限；要做成上限，记账得改成迟到不补，这在待办里。"""),
        "bws_pacing.png",
        ["• Average kept for both tenants: 50–53 GB/s",
         "• **Usual tenant**: the four peaks stay; highest 12 ms window 610 GB/s",
         "• **Both changes**, pauses inside the step: median window at the budget (51 GB/s), highest still "
         "96 GB/s. The slow output layer falls behind; the backward pass catches up at full speed",
         "• Same 50 GB/s: 9.3k against 3.58k tok/s"],
        "The current rule guarantees the average, not an upper bound. A bound needs accounting with no "
        "catch-up (to do).",
        layout="side", text_w=3.7)


def s_same_budget():
    return fig_slide(
        "Result 1: The Same Budget for Both Tenants",
        notes("""Next to decode on vLLM, both tenants get the same budget of 50 GB per second. Decode's average did not
              get faster: plus 5.4 and 6.8 percent with the usual tenant, plus 6.7 and 7.8 with the changed one, and
              since that is one run we can only say not faster, not slower. What improved is the tail, the per-step
              p99 goes from plus 23.7 to plus 7.4 percent, and the tenant trains 2.5 times as much because the budget
              counts data and it moves less per token. Why less data did not make decode faster we do not know yet;
              that is the main open question.""",
              """在 vLLM 上和 decode 一起跑，两种 tenant 用同样的额度，每秒 50 GB。
              decode 的平均没有变快：普通 tenant 是 +5.4 % / +6.8 %，改过的是 +6.7 % / +7.8 %，后者只有一次运行，所以只能说“没有更快”，不能说“更慢”。
              改善的是尾部（单步时间的 p99 从 +23.7 % 降到 +7.4 %），tenant 的训练进度是原来的 2.5 倍，因为额度按数据量算，而它每个 token 搬得少。
              搬的数据少了 decode 为什么没有变快，现在还不知道，这是最主要的未解问题。"""),
        "bwr_same_budget.png",
        ["• **Decode's average is not faster**: +5.4 / +6.8 % with the usual tenant, +6.7 / +7.8 % with both changes",
         "• **Its tail is better**: per-step p99 from +23.7 % to +7.4 %. **The tenant trains 2.5 times as much**",
         "~ 0.5 / 1 req/s; each against decode alone on its own night (Nov 21; Nov 22, one run: \"not faster\", "
         "not \"slower\"); one pause after each step"],
        "At the same budget decode's average does not improve, only its tail, while the tenant trains 2.5 times "
        "as much. Why less data does not make decode faster is open.")


def s_same_progress():
    return fig_slide(
        "Result 2: The Same Training Progress for Both Tenants",
        notes("""The other comparison: both tenants do the same training, about 3,600 tokens per second. The changed
              tenant moves 5.34 instead of 13.95 MB per token, so it needs a budget of 19.2 instead of 50 GB per
              second. Then decode's slowdown drops from plus 5.4 and 6.8 percent to plus 3.5 and 3.8, about 40 percent
              less, and the p90 improves as well; with change 1 alone only the tail improves. These runs are from one
              night, two to three runs each, against decode alone on that night.""",
              """换一种比法：让两种 tenant 做同样多的训练，每秒约 3,600 个 token。
              改过的 tenant 每个 token 搬 5.34 MB 而不是 13.95 MB，所以额度只需要每秒 19.2 GB 而不是 50 GB。
              这时 decode 的变慢从 +5.4 % / +6.8 % 降到 +3.5 % / +3.8 %，少了约四成，p90 也改善；只做改动一时改善的只有尾部。
              这几档都是同一晚测的，每档 2–3 次，和当晚单独跑的 decode 比。"""),
        "bwr_result.png",
        ["• For about 3,600 tok/s the usual tenant needs a budget of 50 GB/s, the tenant with both changes 19.2 GB/s",
         "• **Decode's average: +5.4 / +6.8 % → +3.5 / +3.8 %**; p90: +5.9 / +7.9 % → +4.3 / +5.1 %",
         "~ 0.5 / 1 req/s; against decode alone on the same night (Nov 21), 2–3 runs each. Change ① alone: "
         "only the tail improves"],
        "For the same training progress, the tenant with both changes costs decode about 40 % less.")


def s_knob():
    s = Slide("The Budget as a Continuous Knob", notes(
        """The budget is a continuous knob. For the tenant with both changes, decode's slowdown and the tenant's progress
        rise and fall together as the budget goes from 9.6 to 50 GB per second, close to a straight line.
        So the two results are two readings of the same line: at the same cost to decode the changed tenant trains more,
        and at the same training decode pays less. The number of SMs the tenant has, 16, 32 or 64, makes no difference
        at a fixed budget.""",
        """额度是一个连续的旋钮。两处都改的 tenant，额度从每秒 9.6 GB 到 50 GB，decode 的变慢和 tenant 的进度一起升降，接近一条直线。
        所以前两个结果是同一条线上的两种读法：同样的代价下改过的 tenant 多训练，同样的训练下 decode 少慢。
        额度不变时，tenant 用 16、32 还是 64 个 SM，结果一样。"""))
    tk = takeaway("Results 1 and 2 are two readings of one line: at the same cost to decode the changed tenant "
                  "trains more; at the same training decode pays less.")
    cols = [4.7, 3.4, 3.4]
    y = BODY_TOP + 0.3
    t = table((SLIDE_W - sum(cols)) / 2, y, cols,
              [["Budget, tenant with both changes", "Decode TPOT, average", "Tenant progress"],
               ["9.6 GB/s", "+2.4 % / +2.7 %", "1.80k / 1.88k tok/s"],
               ["19.2 GB/s", "+3.5 % / +3.9 %", "3.69k / 3.84k"],
               ["38.4 GB/s", "+5.5 % / +6.2 %", "6.88k / 7.13k"],
               ["50 GB/s", "+6.2 % / +7.1 %", "8.11k / 8.43k"],
               ["Usual tenant at 50 GB/s, for comparison", "+5.4 % / +6.8 %", "3.52k / 3.60k"]], 18,
              aligns=["l", "c", "c"], shade={5: C_GREY_BG})
    s.elements.append(t)
    ty = y + table_h(t) + 0.25
    s.elements.append(Text(0.9, ty, SLIDE_W - 1.8, tk.y - 0.1 - ty, paras(
        ["• Decode's slowdown and the tenant's progress rise and fall together, close to a straight line",
         "• Budget fixed at 19.2 GB/s, tenant on 16 or 64 SMs instead of 32: decode +3.6 % / +4.1 to +4.2 %, the same",
         "~ Each cell: 0.5 / 1 req/s, against decode alone on the same night (vLLM, TPOT with queue wait); "
         "pauses inside the step; one or three runs per budget"]), anchor="t"))
    s.elements.append(tk)
    return s


def s_summary():
    s = Slide("Summary", notes("""To sum up by question. GPU memory: the VRAM scheduler lets decode's KV limit follow the load at no
              measurable cost. Compute: decode needs only about 80 of 170 SMs, there are no gaps to wait for, and
              fewer SMs for the tenant is cheaper than less time; beyond that the two tasks contend for GPU internal
              bandwidth. A budget on the tenant's traffic plus two changes to the tenant give the same training at
              about 40 percent less cost to decode. The night after the storyline added three things: next to decode
              the tenant moves more data than its table says, and about half of its cost comes from computing, not
              from data; a strict rule makes the budget an upper bound; and feedback on decode's step time holds a
              2 percent target.""",
              """按问题小结。
              显存：VRAM scheduler 让 decode 的 KV 上限跟着负载走，没有可测的代价。
              算力：decode 只需要 170 个 SM 中的约 80 个，没有空隙可等，少给 SM 比少给时间便宜；除此之外两个任务还在争用 GPU 内部带宽。
              给 tenant 的流量一个额度，再加上对 tenant 的两处改动，同样的训练让 decode 少付约四成。
              故事线之后的那一晚补了三点：在 decode 旁边 tenant 搬的数据比它的表上多，而且它的代价约一半来自做运算而不是搬数据；严格规则把额度变成了上限；用 decode 的单步时间做反馈可以守住 2 % 的目标。"""))
    rows = [
        (C_BLUE_BG, "**Question 1 · GPU memory**",
         "The VRAM scheduler moves decode's KV limit with the load: +0.04 % TPOT against a fixed limit, "
         "8–10 GiB freed at 1 req/s and below."),
        (C_ORANGE_BG, "**Question 2 · Compute**",
         "Decode needs about 80 of 170 SMs. No gaps to wait for; fewer SMs for the tenant is cheaper "
         "than less time. At 4 req/s the cost is GPU memory."),
        (C_GREY_BG, "**Question 3 · What else**",
         "GPU internal bandwidth: decode slows by about 6 % per 100 GB/s a neighbour moves "
         "(simulated decode step)."),
        (C_GREY_BG, "**Scheduling it**",
         "A budget and two changes to the tenant: the same training costs decode about 40 % less. After the "
         "storyline: next to decode the tenant moves more than its table says; a strict upper bound and a 2 % "
         "target for decode both work."),
    ]
    y0 = BODY_TOP + 0.2
    rh = (BOTTOM - y0 - 3 * 0.16) / 4
    for i, (f, head, body) in enumerate(rows):
        y = y0 + i * (rh + 0.16)
        s.elements.append(Text(0.6, y, 3.9, rh, paras([head], 20), anchor="m", fill=f, rounded=True,
                               inset=(0.2, 0.05, 0.1, 0.05), name="card"))
        s.elements.append(Text(4.75, y, SLIDE_W - 4.75 - 0.6, rh, paras([body], PT_BODY), anchor="m"))
    return s


def s_open():
    s = Slide("Open Questions and To-Do", notes("""The open points after the night of November 22 to 23. The question of step 14.1 has a first answer: the
              data is not less, and about half of the tenant's cost comes from computing, not from the data it moves.
              What that computing part is we know only in part: shared SMs explain some of it. Second, decode stays
              slower for a few seconds after the tenant stops, and we do not know the mechanism. Third, the tenant's
              table should be measured next to decode. The budget as an upper bound works for the tenant alone and
              keeps its traffic under the budget next to decode, at the price of training. The rest are corrections
              that follow from the CUDA graph finding, repeats, and writing these results into the storyline.""",
              """这是 11 月 22/23 日夜里之后的未解之处。
              14.1 的问题有了初步回答：数据没有少，而且 tenant 的代价约一半来自它做运算，不是它搬的数据。
              “做运算”的这部分是什么，只知道一部分：共用 SM 解释了其中一些。
              第二，tenant 停下之后 decode 还会慢几秒，机制不清楚。第三，tenant 的表应该在 decode 旁边量。
              额度作为上限：tenant 单独跑时有效，在 decode 旁边也把流量压在额度以下，代价是训练进度。
              其余是 CUDA graph 那个发现带来的更正、重复实验，以及把这些结果写进故事线。"""))
    cols = [5.45, 6.9]
    t = table((SLIDE_W - sum(cols)) / 2, BODY_TOP + 0.12, cols,
              [["Open point", "State and what it needs"],
               ["**What the computing part of the tenant's cost is** (about half of the cost)",
                "Shared SMs explain part of it for a compute-only task, not for the real tenant. Cache and power "
                "not yet separated"],
               ["**Why decode stays slower for seconds after the tenant stops**",
                "Measured: about +1 % for 5–6 s. Not the power cap, the GPU clock or the scheduler. Mechanism unknown; the feedback loop should set the pause between two steps"],
               ["The tenant's table is measured alone; next to decode it moves 20–50 % more",
                "Account by the traffic measured next to decode; find which segments move more"],
               ["**The budget as an upper bound** (step 13)",
                "Strict rule done: traffic stays under the budget next to decode, at 35–38 % less training. Not measured: the highest 12 ms window next to decode"],
               ["A green context does not confine a vLLM engine in default mode (CUDA graphs); the engine "
                "shares the tenant's SMs",
                "Correct steps 8.1 and 8.5 and two earlier conclusions; confining needs eager mode (5–6 % slower)"],
               ["One run per setting on most points; the story after step 14",
                "Repeats; write the night's results into the storyline"]], 17)
    s.elements.append(t)
    return s


# -------------------------------------------------------------------------------------------
# Slides added later (tonight's experiments and after): write a function like the ones above,
# e.g. with fig_slide("Title", notes("English ...", "中文 ..."), "new_figure.png", ["• ..."], "takeaway"),
# and list it here.  They are placed after the last result slide, before Summary and Open Questions.
# -------------------------------------------------------------------------------------------
NIGHT = HERE.parent.parent / "coloc_adjust" / "report" / "figures"      # figures of reports/night_2026-11-23


def s_n_traffic():
    return fig_slide(
        "After Step 14 · Is Less Data Really Moved?",
        notes("""This and the next slides are results of the night of November 22 to 23, after the storyline was written;
              the storyline text does not have them yet. Step 14.1 left a question: the changed tenant moves less data,
              so why is decode not faster. We logged the card's bandwidth counter during the vLLM runs and took out
              decode's own traffic. The left panel checks the method with the bandwidth workload. The right panel is
              the answer: at a nominal budget of 50 GB per second the changed tenant adds 61 to 71 GB per second next to
              decode, the usual tenant 58 to 65. The data is not less. The tenant's table was measured alone and is
              too low next to decode.""",
              """这一页和后面几页是 11 月 22/23 日夜里的结果，在故事线写完之后测的，故事线正文里还没有。
              14.1 留下的问题是：改过的 tenant 搬的数据少了，decode 为什么没有变快。
              我们在 vLLM 运行时记录了整卡的带宽计数器，再扣掉 decode 自己的流量。左图用 bandwidth workload 核对这个办法。
              右图是回答：名义额度每秒 50 GB 时，改过的 tenant 在 decode 旁边实际加进来每秒 61–71 GB，普通 tenant 是 58–65 GB。
              数据并没有少。tenant 的表是单独跑时量的，在 decode 旁边偏低。"""),
        NIGHT / "n22_traffic.png",
        ["• New: the bandwidth counter logged during the vLLM runs, decode's own traffic taken out",
         "• At a budget of 50 GB/s: usual tenant **58 / 65 GB/s**, tenant with both changes **61 / 71 GB/s**",
         "~ 0.5 / 1 req/s; night of Nov 22/23, one run each; check with the bandwidth workload: set 20 / 50 / 100, "
         "measured 13–16 / 43–47 / 96–99 GB/s"],
        "Next to decode the changed tenant does not move less data at the same budget. Its table, "
        "measured alone, is too low.")


def s_n_line():
    return fig_slide(
        "After Step 14 · Bandwidth Is One Part of the Cost",
        notes("""Decode's slowdown against the traffic the second task really adds. The grey points are the bandwidth
              workload on vLLM: plus 3 percent at 50 and plus 5 to 6 percent at 100 GB per second, the same line as on
              the simulated decode step in step 8.5, so that check now holds on vLLM. The tenants lie 1 to 3 points
              above the line. The green point is a task that only computes and moves no data to GPU memory: it slows
              decode by 5 to 7 percent. So a tenant's cost has two parts of similar size, the data it moves and the
              computing itself, and the budget only reaches the first.""",
              """横轴是第二个任务实际加进来的流量，纵轴是 decode 的变慢。
              灰点是 vLLM 上的 bandwidth workload：每秒 50 GB 时 +3 %，100 GB 时 +5–6 %，和 8.5 节在模拟 decode 上量的是同一条线，这个核对现在在 vLLM 上也成立。
              tenant 都在这条线上方 1–3 个点。绿点是一个只做运算、不往显存搬数据的任务，它让 decode 慢 5–7 %。
              所以 tenant 的代价有大小相当的两部分：它搬的数据，和它做运算本身；额度只管得到前一部分。"""),
        NIGHT / "n22_line.png",
        ["• Bandwidth workload on vLLM: **+3.0 / +3.4 %** at 50 GB/s, **+5.0 / +5.7 %** at 100 GB/s, as in step 8.5",
         "• The tenants lie 1–3 points above that line; a task that only computes costs decode **+5.2 / +6.7 %**",
         "~ 0.5 / 1 req/s; TPOT against decode alone on the same night; second task on 32 SMs; one run each"],
        "A tenant's cost has two parts of similar size: the data it moves and the computing itself. "
        "The budget reaches only the first.")


def s_n_confined():
    return fig_slide(
        "After Step 14 · Decode Shares the Tenant's SMs",
        notes("""Where does the cost of computing come from. One part is shared SMs: the decode engine was never confined,
              its kernels also run on the tenant's 32 SMs. Confining it needs the engine's eager mode, which alone is
              5 to 6 percent slower, so each group here is compared with the engine alone in the same mode. With decode
              confined to the other 138 SMs, the task that only computes costs 2 percent instead of 4 to 4.5. But the
              real tenant costs the same 6 to 7 percent either way. So shared SMs explain about half of the
              compute-only cost and none of the real tenant's; the rest is not understood yet.""",
              """“做运算”的代价从哪里来。一部分是共用 SM：decode 引擎从来没有被限制住，它的 kernel 也跑在 tenant 的 32 个 SM 上。
              要限制它得用引擎的 eager 模式，这个模式自己就慢 5–6 %，所以这里每一组都和同一模式下单独跑的引擎比。
              把 decode 限制在另外 138 个 SM 上之后，只做运算的任务的代价从 4–4.5 % 降到 2 %。
              但真实 tenant 两种情况下都是 6–7 %。所以共用 SM 解释了只做运算的任务的一半代价，却没有让真实 tenant 变便宜；剩下的原因还不清楚。"""),
        NIGHT / "n22_confined.png",
        ["• The engine was never confined: its kernels also run on the tenant's 32 SMs",
         "• Decode confined to the other 138 SMs: the compute-only task costs **+2.0 %** instead of +3.9 / +4.5 %; "
         "the real tenant still **+6.0 / +6.7 %**",
         "~ 0.5 / 1 req/s; decode step time against the engine alone in the same mode; eager mode alone is 5–6 % slower"],
        "Shared SMs explain about half of the compute-only cost, but confining decode does not make the real "
        "tenant cheaper. The rest is open.")


def s_n_slo():
    return fig_slide(
        "After Step 14 · A Budget Set by Decode's Slowdown",
        notes("""The second question of the night: let a feedback loop set the tenant's budget from decode's measured
              slowdown, with a target of 1 or 2 percent. The loop of step 7.1 cannot do it: its signal, the TPOT of
              requests finished in the last 10 seconds, moves by 7 to 18 percent with no tenant at all, so targets of
              1, 2, 3 and 5 percent all end at the same point, the yellow squares. The new signal is decode's step
              time, which the scheduler sees from the tokens it forwards: 500 to 700 steps in 10 seconds, noise 0.06
              percent. With it the loop holds a 2 percent target, decode is 2.7 percent slower and the tenant trains
              1,750 to 2,460 tokens per second. A 1 percent target is not reached: decode stays about 1.3 to 1.8
              percent slower however small the budget, as long as the tenant pauses inside the step. The next slide
              shows why, and what does reach 1 percent.""",
              """今晚的第二个问题：让反馈环根据 decode 实测的变慢来定 tenant 的额度，目标 1 % 或 2 %。
              7.1 节的环做不到：它的信号是最近 10 秒完成的请求的 TPOT，没有 tenant 时自己就晃 7–18 %，所以目标设成 1、2、3、5 % 结果都落在同一处（黄色方块）。
              新的信号是 decode 的单步时间，调度器从它转发的 token 就能看到：10 秒里有 500–700 步，噪声 0.06 %。
              用它之后环守住了 2 % 的目标：decode 慢 2.7 %，tenant 每秒训练 1,750–2,460 个 token。
              1 % 的目标够不着：只要 tenant 按块停，额度压得再小 decode 也还慢 1.3–1.8 %。下一页说原因，以及怎样能到 1 %。"""),
        NIGHT / "n22_slo.png",
        ["• Loop of step 7.1: its signal moves by 7–18 % with no tenant; targets of 1, 2, 3, 5 % all end at the same point",
         "• New signal, decode's step time (noise 0.06 %). **Target 2 %: decode +2.7 %, tenant 2.46k / 1.75k tok/s**",
         "• Target 1 %: not reached with pauses inside the step, decode stays at **+1.3 / +1.8 %** (next slide)",
         "~ 0.5 / 1 req/s; TPOT against decode alone on the same night; tenant with both changes; one run per point"],
        "With decode's step time as the signal, the loop holds a 2 % target and the tenant keeps training. "
        "A 1 % target needs the tenant's work gathered into one piece (next slide).")


def s_n_after():
    return fig_slide(
        "After Step 14 · Decode Stays Slower After the Tenant Stops",
        notes("""Why small budgets cost more than expected. This is a run where the tenant computes one step of about
              half a second and then pauses, for about 80 seconds in one run and about 8 seconds in the other. While it computes, each decode step is 5 to 6
              percent slower. After it stops, decode does not recover at once: for about one and a half seconds every
              step is still 1.1 to 1.3 percent slower, and it is back to normal only after 5 to 6 seconds. A tenant
              that pauses inside the step computes a little every few tens of milliseconds, so decode never recovers,
              and any small budget costs about 1.3 percent. The same explains why the bandwidth workload's line does
              not start at zero. A test confirms it: at the same budget of 2.5 GB per second and the same tenant
              progress, one pause after each step costs decode 0.7 to 1.0 percent instead of 1.5 to 1.8. What this
              after-effect is we do not know yet; it is not the power cap, not the GPU clock and not the scheduler.""",
              """小额度为什么比预想的贵。这是 tenant 每算一步（约半秒）就歇一次的两次运行，一次歇约 80 秒，一次歇约 8 秒。
              tenant 在算的时候，decode 每一步慢 5–6 %。它算完之后 decode 没有马上恢复：之后约 1.5 秒里每一步仍然慢 1.1–1.3 %，5–6 秒后才回到正常。
              按块停的 tenant 每隔几十毫秒就算一小段，decode 就一直恢复不了，所以再小的额度也要付约 1.3 %。
              bandwidth workload 那条线不从 0 开始，也是这个原因。
              一次对照证实了这一点：同样每秒 2.5 GB 的额度、同样的 tenant 进度，整步算完再歇时 decode 慢 0.7–1.0 %，按块停是 1.5–1.8 %。
              这个“算完之后还慢”是什么，现在不知道；不是功耗上限，不是 GPU 的时钟，也不是调度器自己的动作。"""),
        NIGHT / "n22_after.png",
        ["• While the tenant computes: each decode step **+5 to +6 %**",
         "• After it stops: still **+1.1 to +1.3 %** for about 1.5 s, back to normal after 5–6 s",
         "• A tenant that pauses inside the step computes every few tens of ms: decode never recovers",
         "• Test at the same 2.5 GB/s and the same tenant progress: pauses inside the step **+1.5 / +1.8 %**, one pause after each step **+0.7 / +1.0 %**"],
        "Each time the tenant computes, decode stays about 1 % slower for 5–6 s. At small budgets the tenant should compute in one piece and then pause long. The mechanism is open.",
        layout="side", text_w=4.3)


def s_n_strict():
    return fig_slide(
        "After Step 14 · The Budget as an Upper Bound",
        notes("""The to-do of step 13: the budget should be an upper bound, not an average. The new strict rule: in any
              12 milliseconds the tenant moves at most the budget times 12 milliseconds, and it does not catch up when
              it falls behind. The figure is the tenant alone, the rule of step 13 on the left and the strict rule on
              the right, for three budgets. The 12 millisecond average now follows the budget; the highest window
              drops from 1.9 times the budget to 1.2 times at 50 GB per second, less at smaller budgets, partly
              because the counter reads about 7 GB per second even while the tenant sleeps. The price is 20 to 30
              percent less training. Next to decode the tenant's measured traffic now stays under the budget, 11 to 14 instead
              of 25 to 29 GB per second at a budget of 19.2, and decode is 0.8 to 0.9 points faster, but the tenant
              trains 37 percent less. For the same training progress the cost to decode is the same as with the
              earlier rule at a lower budget.""",
              """第 13 步留下的待办：额度应该是上限，不是平均值。
              新的严格规则：任意 12 毫秒里 tenant 搬的数据不超过 额度 × 12 毫秒，落后了也不补。
              图是 tenant 单独跑，左列是第 13 步的规则，右列是严格规则，三行是三个额度。
              12 毫秒的平均现在贴着额度走；最高的窗口在额度 50 时从额度的 1.9 倍降到 1.2 倍，额度越小降得越少，一部分原因是 tenant 睡着时计数器也读到每秒约 7 GB。
              代价是训练进度少两到三成。
              在 decode 旁边，tenant 实测的流量现在低于额度（额度 19.2 时从每秒 25–29 GB 降到 11–14 GB），decode 少慢 0.8–0.9 个点，但 tenant 的进度少 37 %。
              同样的训练进度下，decode 的代价和原规则把额度调低时一样。"""),
        NIGHT / "n22_strict_alone.png",
        ["• Strict rule: in any 12 ms at most budget × 12 ms; no catch-up",
         "• Highest 12 ms window: **1.9 × → 1.2 × the budget** at 50 GB/s (1.8 × at 19.2 GB/s)",
         "• Tenant progress 20–30 % lower",
         "• Next to decode at 19.2 GB/s: traffic **25–29 → 11–14 GB/s**, decode **+3.4 / +4.0 % → +2.6 / +3.1 %**, tenant 37 % less"],
        "The strict rule makes the budget a real upper bound, also next to decode. It costs training: per unit of progress decode pays the same as with a lower budget.",
        layout="side", text_w=4.3)


LATER_SLIDES: list = [s_n_traffic, s_n_line, s_n_confined, s_n_slo, s_n_after, s_n_strict]


def build_deck() -> list:
    core = [
        s_title, s_outline,
        s_just_enough, s_knee_rate,                     # step 0
        s_kvcached, s_live_static,                      # steps 1-2
        s_three_questions,                              # step 3
        s_prototype, s_scheduler, s_tiers,              # steps 4-5
        s_workload, s_baseline,                         # step 6
        s_sms_vllm, s_sms_sim, s_four_methods,          # 7.0, 7.1
        s_idle_gate, s_compare, s_four_rps,             # 7.2-7.4
        s_observation, s_host_link, s_internal_bw,      # 8.1-8.3
        s_check1, s_check2,                             # 8.4, 8.5
        s_two_directions,                               # step 9
        s_simple_budget, s_budget_result, s_budget_trace,   # step 10
        s_profile,                                      # step 11
        s_change1, s_change2_layers, s_change2_head, s_bytes,   # step 12
        s_chunks, s_usual_chunks, s_pacing,             # step 13
        s_same_budget, s_same_progress, s_knob,         # step 14
    ]
    closing = [s_summary, s_open]
    return [f() for f in core + LATER_SLIDES + closing]


# ============================================================================================
# 5. WRITERS
# ============================================================================================
def write_pptx(slides: list, out: Path) -> None:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    from pptx.oxml import parse_xml
    from pptx.oxml.ns import qn
    from pptx.util import Emu, Inches, Pt

    NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
          'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
    rgb = RGBColor.from_string
    ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}

    prs = Presentation()
    old_w = prs.slide_width
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
    k = prs.slide_width / old_w

    # theme fonts: titles Raleway, body Lato (text on the slides inherits them)
    theme = prs.slide_master.part.part_related_by(RT.THEME)
    xml = theme.blob.decode("utf-8")
    xml = re.sub(r'(<a:majorFont>\s*<a:latin typeface=")[^"]*', r"\g<1>" + FONT_TITLE, xml)
    xml = re.sub(r'(<a:minorFont>\s*<a:latin typeface=")[^"]*', r"\g<1>" + FONT_BODY, xml)
    theme._blob = xml.encode("utf-8")

    # the template is 4:3: widen the placeholders of the master and of every layout
    for holder in [prs.slide_master] + list(prs.slide_layouts):
        for sh in holder.placeholders:
            try:
                sh.left, sh.width = Emu(int(sh.left * k)), Emu(int(sh.width * k))
            except Exception:
                pass

    # layout "Title Only": grey band with the title in it
    lay = prs.slide_layouts[5]
    lay.name = "Title band"
    band = parse_xml(
        f'<p:sp {NS}><p:nvSpPr><p:cNvPr id="90" name="Title band"/><p:cNvSpPr/><p:nvPr userDrawn="1"/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{int(prs.slide_width)}" cy="{int(Inches(BAND_H))}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{C_BAND}"/></a:solidFill>'
        f'<a:ln><a:noFill/></a:ln></p:spPr></p:sp>')
    lay.shapes._spTree.insert(2, band)
    tph = lay.placeholders[0]
    tph.left, tph.top, tph.width, tph.height = Inches(0.13), 0, Inches(SLIDE_W - 0.26), Inches(BAND_H)
    tf = tph.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    lst = tph._element.txBody.find(qn("a:lstStyle"))
    lst.append(parse_xml(
        f'<a:lvl1pPr {NS} algn="l"><a:defRPr sz="{PT_TITLE * 100}" b="1"><a:solidFill><a:srgbClr val="{C_TITLE}"/>'
        f'</a:solidFill><a:latin typeface="+mj-lt"/></a:defRPr></a:lvl1pPr>'))

    def set_runs(p, para: Para):
        p.alignment = ALIGN[para.align]
        p.space_after = Pt(para.after)
        p.space_before = Pt(0)
        pPr = p._p.get_or_add_pPr()
        if para.kind in ("dot", "mark"):
            pPr.set("marL", str(int(Inches(para.indent))))
            pPr.set("indent", str(-int(Inches(para.indent))))
        if para.kind == "dot":
            pPr.append(parse_xml(f'<a:buFont {NS} typeface="Arial"/>'))
            pPr.append(parse_xml(f'<a:buChar {NS} char="•"/>'))
        else:
            pPr.append(parse_xml(f'<a:buNone {NS}/>'))
        runs = list(para.runs)
        if para.kind == "mark":
            pPr.append(parse_xml(f'<a:tabLst {NS}><a:tab pos="{int(Inches(para.indent))}" algn="l"/></a:tabLst>'))
            runs = [Run(para.mark + "\t", color=C_RED)] + runs
        for r in runs:
            run = p.add_run()
            run.text = r.text
            f = run.font
            f.size = Pt(para.size)
            f.bold = bool(r.bold)
            f.color.rgb = rgb(r.color or para.color)
            if r.mono:
                f.name = FONT_MONO

    def fill_frame(tf, el: Text):
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = (Inches(v) for v in el.inset)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE if el.anchor == "m" else MSO_ANCHOR.TOP
        for i, para in enumerate(el.paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            set_runs(p, para)

    def add_text(slide, el: Text):
        box = (Inches(el.x), Inches(el.y), Inches(el.w), Inches(el.h))
        if el.fill or el.line:
            sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if el.rounded else MSO_SHAPE.RECTANGLE, *box)
            style = sh._element.find(qn("p:style"))
            if style is not None:
                sh._element.remove(style)          # no theme shadow, no theme outline
            if el.rounded:
                sh.adjustments[0] = min(0.5, 0.09 / min(el.w, el.h))
            if el.fill:
                sh.fill.solid()
                sh.fill.fore_color.rgb = rgb(el.fill)
            else:
                sh.fill.background()
            if el.line:
                sh.line.color.rgb = rgb(el.line)
                sh.line.width = Pt(1)
            else:
                sh.line.fill.background()
        else:
            sh = slide.shapes.add_textbox(*box)
        sh.name = el.name
        fill_frame(sh.text_frame, el)

    def add_pic(slide, el: Pic):
        src = el.path
        if el.crop:
            buf = io.BytesIO()
            with Image.open(el.path) as im:
                im.crop(el.crop).save(buf, "PNG")
            buf.seek(0)
            src = buf
        pic = slide.shapes.add_picture(src if el.crop else str(src), Inches(el.x), Inches(el.y), Inches(el.w), Inches(el.h))
        pic.name = el.path.name
        pic._element.nvPicPr.cNvPr.set("descr", el.alt or el.path.stem)

    def add_mark(slide, el: Mark):
        sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(el.cx - el.d / 2), Inches(el.cy - el.d / 2),
                                    Inches(el.d), Inches(el.d))
        style = sh._element.find(qn("p:style"))
        if style is not None:
            sh._element.remove(style)
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(C_RED)
        sh.line.color.rgb = rgb("FFFFFF")
        sh.line.width = Pt(1)
        sh.name = "mark " + el.label
        tf = sh.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = el.label
        r.font.size, r.font.bold = Pt(13), True
        r.font.color.rgb = rgb("FFFFFF")

    def add_table(slide, el: Table):
        nrow, ncol = len(el.rows), len(el.col_w)
        gf = slide.shapes.add_table(nrow, ncol, Inches(el.x), Inches(el.y), Inches(sum(el.col_w)),
                                    Inches(table_h(el)))
        tbl = gf.table
        tbl.first_row = el.header
        tbl.horz_banding = False
        for j, w in enumerate(el.col_w):
            tbl.columns[j].width = Inches(w)
        for i, row in enumerate(el.rows):
            tbl.rows[i].height = Inches(el.row_h[i])
            for j, cell_s in enumerate(row):
                c = tbl.cell(i, j)
                c.margin_left = c.margin_right = Inches(0.08)
                c.margin_top = c.margin_bottom = Inches(0.05)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                head = el.header and i == 0
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(C_BAND if head else el.shade.get(i, "FFFFFF"))
                tcPr = c._tc.get_or_add_tcPr()
                for n, side in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
                    tcPr.insert(n, parse_xml(
                        f'<{side} {NS} w="9525" cap="flat" cmpd="sng" algn="ctr"><a:solidFill>'
                        f'<a:srgbClr val="{C_LINE}"/></a:solidFill><a:prstDash val="solid"/></{side}>'))
                para = Para(runs_of(cell_s), el.size, after=0,
                            align=(el.aligns[j] if el.aligns else "l"))
                if head:
                    for r in para.runs:
                        r.bold = True
                set_runs(c.text_frame.paragraphs[0], para)

    blank = prs.slide_layouts[6]
    for n, sd in enumerate(slides, 1):
        if sd.kind == "title":
            slide = prs.slides.add_slide(prs.slide_layouts[0])
            bg = slide.background.fill
            bg.solid()
            bg.fore_color.rgb = rgb(C_BAND)
            for x, y, w, h, col in title_slide_rects():
                sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
                style = sh._element.find(qn("p:style"))
                if style is not None:
                    sh._element.remove(style)
                sh.fill.solid()
                sh.fill.fore_color.rgb = rgb(col)
                sh.line.fill.background()
            (tx, ty, tw, th), (sx, sy, sw, sh_) = title_slide_boxes()
            t = slide.shapes.title
            t.left, t.top, t.width, t.height = Inches(tx), Inches(ty), Inches(tw), Inches(th)
            tf = t.text_frame
            tf.word_wrap = True
            tf.auto_size = MSO_AUTO_SIZE.NONE
            tf.vertical_anchor = MSO_ANCHOR.TOP
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = sd.title
            r.font.size, r.font.bold = Pt(40), True
            r.font.color.rgb = rgb(C_TITLE)
            sub = slide.placeholders[1]
            sub.left, sub.top, sub.width, sub.height = Inches(sx), Inches(sy), Inches(sw), Inches(sh_)
            tf = sub.text_frame
            tf.word_wrap = True
            tf.auto_size = MSO_AUTO_SIZE.NONE
            tf.vertical_anchor = MSO_ANCHOR.TOP
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            for i, line in enumerate(sd.subtitle):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.LEFT
                p.space_after = Pt(6)
                r = p.add_run()
                r.text = line
                r.font.size = Pt(22 if i == 0 else 18)
                r.font.color.rgb = rgb(C_GREY)
        else:
            slide = prs.slides.add_slide(lay)
            slide.shapes.title.text_frame.text = sd.title
            for el in sd.elements:
                {Text: add_text, Pic: add_pic, Mark: add_mark, Table: add_table}[type(el)](slide, el)
            if SHOW_SLIDE_NUMBERS:
                add_text(slide, label(SLIDE_W - 0.9, SLIDE_H - 0.34, 0.7, 0.26, str(n), 11, "r", C_GREY))
        slide.notes_slide.notes_text_frame.text = sd.notes
    prs.core_properties.title = slides[0].title
    prs.core_properties.author = ""
    prs.save(str(out))


def title_slide_rects():
    """White band on top, the short teal + orange line above the title (as on the reference title slides)."""
    return [(0, 0, SLIDE_W, BAND_H, "FFFFFF"),
            (1.21, 1.74, 0.55, 0.065, C_TEAL), (1.76, 1.74, 0.54, 0.065, C_ORANGE)]


def title_slide_boxes():
    return (1.2, 2.05, 11.2, 2.3), (1.2, 4.75, 11.2, 1.3)


# ----------------------------------------------------------------------------- HTML preview
def write_html(slides: list, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ral = os.environ.get("RALEWAY_TTF") or _find_font("Raleway:bold")
    face = (f'@font-face{{font-family:"Raleway";src:url("file://{ral}");font-weight:100 900;}}' if ral else "")
    css = f"""
    {face}
    @page {{ size: {SLIDE_W}in {SLIDE_H}in; margin: 0; }}
    * {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; }}
    body {{ font-family: "{FONT_BODY}", "Carlito", "Liberation Sans", "DejaVu Sans", sans-serif; color: #{C_TEXT};
           -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .slide {{ position: relative; width: {SLIDE_W}in; height: {SLIDE_H}in; overflow: hidden; background: #fff;
             page-break-after: always; break-after: page; }}
    .band {{ position: absolute; left: 0; top: 0; width: 100%; height: {BAND_H}in; background: #{C_BAND}; }}
    .ttl {{ position: absolute; left: 0.18in; top: 0; width: {SLIDE_W - 0.36}in; height: {BAND_H}in; display: flex;
           align-items: center; font-family: "{FONT_TITLE}", "{FONT_BODY}", sans-serif; font-weight: 700;
           font-size: {PT_TITLE}pt; color: #{C_TITLE}; white-space: nowrap; }}
    .tb {{ position: absolute; display: flex; flex-direction: column; }}
    .tb p {{ margin: 0; line-height: {LINE_H}; }}
    .bu {{ display: inline-block; text-indent: 0; }}
    img {{ position: absolute; }}
    .mk {{ position: absolute; border-radius: 50%; background: #{C_RED}; color: #fff; font-weight: 700; font-size: 13pt;
          display: flex; align-items: center; justify-content: center; border: 1px solid #fff; }}
    table {{ position: absolute; border-collapse: collapse; table-layout: fixed; }}
    td {{ border: 1px solid #{C_LINE}; padding: 0.05in 0.08in; line-height: {LINE_H}; vertical-align: middle; }}
    code {{ font-family: "{FONT_MONO}", "Liberation Mono", monospace; }}
    """

    def runs_html(rs, default_color):
        out = []
        for r in rs:
            t = html.escape(r.text)
            if r.mono:
                t = f"<code>{t}</code>"
            if r.bold:
                t = f"<b>{t}</b>"
            if r.color and r.color != default_color:
                t = f'<span style="color:#{r.color}">{t}</span>'
            out.append(t)
        return "".join(out)

    def para_html(p: Para, last: bool):
        st = [f"font-size:{p.size}pt", f"color:#{p.color}", f"text-align:{ {'l': 'left', 'c': 'center', 'r': 'right'}[p.align]}"]
        if not last:
            st.append(f"margin-bottom:{p.after}pt")
        lead = ""
        if p.kind in ("dot", "mark"):
            st += [f"padding-left:{p.indent}in", f"text-indent:-{p.indent}in"]
            ch = "•" if p.kind == "dot" else f'<span style="color:#{C_RED}">{p.mark}</span>'
            lead = f'<span class="bu" style="width:{p.indent}in">{ch}</span>'
        return f'<p style="{";".join(st)}">{lead}{runs_html(p.runs, p.color)}</p>'

    def el_html(el, tmp_i=[0]):
        if isinstance(el, Text):
            l, t, r, b = el.inset
            st = [f"left:{el.x}in", f"top:{el.y}in", f"width:{el.w}in", f"height:{el.h}in",
                  f"padding:{t}in {r}in {b}in {l}in", f"justify-content:{'center' if el.anchor == 'm' else 'flex-start'}"]
            if el.fill:
                st.append(f"background:#{el.fill}")
            if el.line:
                st.append(f"border:1pt solid #{el.line}")
            if el.rounded:
                st.append("border-radius:0.09in")
            inner = "".join(para_html(p, i == len(el.paras) - 1) for i, p in enumerate(el.paras))
            return f'<div class="tb" data-name="{el.name}" style="{";".join(st)}"><div class="in">{inner}</div></div>'
        if isinstance(el, Pic):
            src = el.path
            if el.crop:
                tmp_i[0] += 1
                src = out_dir / f"crop_{tmp_i[0]}.png"
                with Image.open(el.path) as im:
                    im.crop(el.crop).save(src)
            return (f'<img src="file://{src}" alt="{html.escape(el.alt)}" '
                    f'style="left:{el.x}in;top:{el.y}in;width:{el.w}in;height:{el.h}in">')
        if isinstance(el, Mark):
            return (f'<div class="mk" style="left:{el.cx - el.d / 2}in;top:{el.cy - el.d / 2}in;'
                    f'width:{el.d}in;height:{el.d}in">{el.label}</div>')
        if isinstance(el, Table):
            rows = []
            for i, row in enumerate(el.rows):
                head = el.header and i == 0
                tds = []
                for j, c in enumerate(row):
                    al = {"l": "left", "c": "center", "r": "right"}[el.aligns[j] if el.aligns else "l"]
                    bgc = C_BAND if head else el.shade.get(i, "FFFFFF")
                    body = runs_html(runs_of(c), None)
                    tds.append(f'<td style="width:{el.col_w[j]}in;text-align:{al};background:#{bgc};'
                               f'font-weight:{700 if head else 400}">{body}</td>')
                rows.append(f'<tr data-h="{el.row_h[i]}" style="height:{el.row_h[i]}in">{"".join(tds)}</tr>')
            return (f'<table data-h="{table_h(el)}" style="left:{el.x}in;top:{el.y}in;width:{sum(el.col_w)}in;'
                    f'font-size:{el.size}pt">{"".join(rows)}</table>')
        raise TypeError(el)

    body = []
    for n, sd in enumerate(slides, 1):
        if sd.kind == "title":
            parts = [f'<div style="position:absolute;left:{x}in;top:{y}in;width:{w}in;height:{h}in;background:#{c}"></div>'
                     for x, y, w, h, c in title_slide_rects()]
            (tx, ty, tw, th), (sx, sy, sw, sh) = title_slide_boxes()
            parts.append(f'<div class="tb" data-name="title" style="left:{tx}in;top:{ty}in;width:{tw}in;height:{th}in;'
                         f'font-family:\'{FONT_TITLE}\',\'{FONT_BODY}\';font-weight:700;font-size:40pt;color:#{C_TITLE}">'
                         f'<div class="in"><p>{html.escape(sd.title)}</p></div></div>')
            subs = "".join(f'<p style="font-size:{22 if i == 0 else 18}pt;margin-bottom:6pt;color:#{C_GREY}">{html.escape(t)}</p>'
                           for i, t in enumerate(sd.subtitle))
            parts.append(f'<div class="tb" data-name="subtitle" style="left:{sx}in;top:{sy}in;width:{sw}in;height:{sh}in">'
                         f'<div class="in">{subs}</div></div>')
            body.append(f'<section class="slide" data-n="{n}" style="background:#{C_BAND}">{"".join(parts)}</section>')
            continue
        parts = ['<div class="band"></div>', f'<div class="ttl"><span>{html.escape(sd.title)}</span></div>']
        parts += [el_html(el) for el in sd.elements]
        if SHOW_SLIDE_NUMBERS:
            parts.append(el_html(label(SLIDE_W - 0.9, SLIDE_H - 0.34, 0.7, 0.26, str(n), 11, "r", C_GREY)))
        body.append(f'<section class="slide" data-n="{n}">{"".join(parts)}</section>')

    check_js = """
    <script>
    document.fonts.ready.then(() => {
      const out = [];
      document.querySelectorAll('.slide').forEach(s => {
        const n = s.dataset.n;
        const t = s.querySelector('.ttl');
        if (t && t.firstChild.getBoundingClientRect().width > t.clientWidth - 2) out.push(n + ': title too wide');
        s.querySelectorAll('.tb').forEach(b => {
          const cs = getComputedStyle(b);
          const room = b.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
          const need = b.querySelector('.in').getBoundingClientRect().height;
          if (need > room + 1.5) out.push(n + ': text box "' + b.dataset.name + '" needs ' + (need/96).toFixed(2) + 'in, has ' + (room/96).toFixed(2) + 'in: ' + b.innerText.slice(0, 40));
          if (b.getBoundingClientRect().bottom > s.getBoundingClientRect().bottom + 1) out.push(n + ': text box below the slide');
        });
        s.querySelectorAll('table').forEach(tb => {
          const need = tb.getBoundingClientRect().height / 96, plan = parseFloat(tb.dataset.h);
          if (need > plan + 0.04) out.push(n + ': table is ' + need.toFixed(2) + 'in tall, planned ' + plan.toFixed(2) + 'in');
          if (tb.getBoundingClientRect().bottom > s.getBoundingClientRect().bottom - 0.2*96) out.push(n + ': table reaches the bottom margin');
        });
      });
      const pre = document.createElement('pre'); pre.id = 'fitreport';
      pre.textContent = out.length ? out.join('\\n') : 'ALL TEXT FITS';
      document.body.appendChild(pre);
    });
    </script>"""
    page = (f'<!doctype html><html><head><meta charset="utf-8"><title>storyline slides preview</title>'
            f'<style>{css}</style></head><body>{"".join(body)}__CHECK__</body></html>')
    (out_dir / "preview.html").write_text(page.replace("__CHECK__", ""), encoding="utf-8")
    (out_dir / "check.html").write_text(page.replace("__CHECK__", check_js), encoding="utf-8")
    return out_dir / "preview.html"


# ============================================================================================
# 6. PDF
# ============================================================================================
def _chrome():
    for c in ("google-chrome", "chromium", "chromium-browser", "google-chrome-stable"):
        if shutil.which(c):
            return c
    return None


def _run_chrome(args, profile):
    base = [_chrome(), "--headless=new", "--disable-gpu", "--no-first-run", "--disable-background-networking",
            "--disable-component-update", "--disable-sync", "--allow-file-access-from-files",
            f"--user-data-dir={profile}"]
    return subprocess.run(base + args, capture_output=True, text=True, timeout=300)


def fit_report(html_dir: Path) -> str:
    if not _chrome():
        return "no Chrome/Chromium found: text fit not checked"
    with tempfile.TemporaryDirectory() as prof:
        r = _run_chrome(["--virtual-time-budget=8000", "--dump-dom", f"file://{html_dir / 'check.html'}"], prof)
    m = re.search(r'<pre id="fitreport">(.*?)</pre>', r.stdout, re.S)
    return html.unescape(m.group(1)) if m else "fit report not produced\n" + r.stderr[-500:]


def make_pdf(pptx: Path, html_dir: Path, out: Path) -> str:
    if shutil.which("soffice"):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["soffice", "--headless", f"-env:UserInstallation=file://{d}/profile", "--convert-to", "pdf",
                            "--outdir", d, str(pptx)], capture_output=True, timeout=600)
            made = Path(d) / (pptx.stem + ".pdf")
            if made.exists():
                shutil.copy(made, out)
                return "PDF: converted from the .pptx by LibreOffice"
    if _chrome():
        with tempfile.TemporaryDirectory() as prof:
            r = _run_chrome(["--no-pdf-header-footer", f"--print-to-pdf={out}", "--virtual-time-budget=8000",
                             f"file://{html_dir / 'preview.html'}"], prof)
        if out.exists():
            return "PDF: printed by Chrome from the HTML preview (LibreOffice not installed; not a conversion of the .pptx)"
        return "PDF not written: " + r.stderr[-400:]
    return "PDF not written: neither LibreOffice nor Chrome found"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--keep-html", metavar="DIR")
    a = ap.parse_args()

    slides = build_deck()
    write_pptx(slides, OUT_PPTX)
    print(f"wrote {OUT_PPTX}  ({len(slides)} slides)")
    used = sorted({el.path.name for s in slides for el in s.elements if isinstance(el, Pic)})
    unused = sorted(p.name for p in FIG.glob("*.png") if p.name not in used)
    print(f"figures used: {len(used)};  not used: {', '.join(unused) or 'none'}")

    tmp = None
    if a.keep_html:
        html_dir = Path(a.keep_html).resolve()
    else:
        tmp = tempfile.TemporaryDirectory()
        html_dir = Path(tmp.name)
    write_html(slides, html_dir)
    rc = 0
    if not (os.environ.get("RALEWAY_TTF") or _find_font("Raleway:bold")):
        print("preview: Raleway not found (set RALEWAY_TTF); titles are drawn in Lato Bold in the preview and the PDF")
    if not _find_font("Lato"):
        print("preview: Lato not found; text fit in the preview is approximate")
    rep = fit_report(html_dir)
    print(rep)
    if a.check and "ALL TEXT FITS" not in rep:
        rc = 1
    if not a.no_pdf:
        print(make_pdf(OUT_PPTX, html_dir, OUT_PDF))
    if tmp:
        tmp.cleanup()
    return rc


if __name__ == "__main__":
    sys.exit(main())
