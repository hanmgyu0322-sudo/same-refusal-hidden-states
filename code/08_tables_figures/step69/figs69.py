# What this script makes: final Figures 1-4 (17 cm, 600 dpi png + pdf) with the step69 wording; data unchanged (runs step67/figs67.py with patches). Used in the paper: Figures 1-4.
"""step69 그림 1~4: step67 figs67.py를 그대로 불러 쓰고, 글자만 step69 용어 규칙으로 바꾼다(색·선·표식·데이터·17 cm 폭·최소 8 pt는 step67과 같음).
 그림 1: 2번째 상자 'Initial greedy\\nresponse', 3번째 상자 제목 'Initial response type', main comparison 상자 괄호 삭제, 보조 상자 $p_{\\mathrm{correct}}$
 그림 2: (a) y축 'Share of questions (%)', (b) 제목 '(b) JAAS rate by initial response type'
 그림 3: 범례 'DAS vs JAAF(R)'
 그림 4: 바꿀 글자 없음(검색만)
mathtext 글꼴은 본문 글꼴(TeX Gyre Pagella)과 맞춘다. 상자 안 글자가 상자 밖으로 나가는지 렌더러로 잰다(tmp/fig1_overflow.json).
출력: step69/out/figures/fig1~4.png(600 dpi)·.pdf. 사용: python3 step69/figs69.py"""
import os, sys, inspect, json, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ["step63", "step64", "step65", "step66", "step67"]: sys.path.insert(0, os.path.join(ROOT, p))
os.chdir(ROOT)
import figs67 as F67  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
OUT = "step69/out/figures"; TMP = "step69/tmp"; os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
F67.OUT, F67.TMP = OUT, TMP
TEXTS, OVER = {}, {}


def mathfont():
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Pagella", "mathtext.it": "TeX Gyre Pagella:italic", "mathtext.bf": "TeX Gyre Pagella:bold", "mathtext.cal": "TeX Gyre Pagella:italic", "mathtext.sf": "TeX Gyre Pagella"})


def fig1_check(fig):
    """상자(FancyBboxPatch) 안 글자 영역이 상자 영역 안에 있는지(표시 좌표, px)."""
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.text import Text
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    boxes = [p.get_window_extent(r) for p in fig.findobj(FancyBboxPatch)]
    res = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        e = t.get_window_extent(r); cx, cy = (e.x0 + e.x1) / 2, (e.y0 + e.y1) / 2
        inb = [b for b in boxes if b.x0 <= cx <= b.x1 and b.y0 <= cy <= b.y1]
        if not inb: continue
        b = min(inb, key=lambda b: b.width * b.height)
        m = min(e.x0 - b.x0, b.x1 - e.x1, e.y0 - b.y0, b.y1 - e.y1)
        res.append({"text": t.get_text().replace("\n", " | "), "margin_px_at_save_dpi": round(m, 1), "inside": bool(m >= 0)})
    OVER["fig1"] = res


_hook67 = F67.hook


def hook(fig, name):
    from matplotlib.text import Text
    if name == "fig1": F67.EXTRA["fig1"] = fig1_check
    _hook67(fig, name)
    TEXTS[name] = sorted({t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})


def patch_exec(func, reps, ns):
    src = inspect.getsource(func)
    for a, b in reps:
        assert src.count(a) == 1, (func.__name__, a[:60]); src = src.replace(a, b)
    exec(src, ns)
    return ns[func.__name__]


if __name__ == "__main__":
    mathfont()
    F67.setup(); F67.L.save_fig = hook; F67.F66.save_fig = hook; F67.hook = hook
    # 그림 1: 상자 문구(figs67 BOX1) + 보조 상자(figs63 원문의 b9)
    B = F67.BOX1
    for k, a, b in [("b2", '"Greedy response\\n(chat template)"', '"Initial greedy\\nresponse"'),
                    ("b3", '"Response type\\nDAS (correct) /', '"Initial response type\\nDAS (correct) /'),
                    ("b8", '"Main comparison (same first response):\\nJAAS(R) vs JAAF(R)\\nalso JAAS(I) vs JAAF(I), JAAS vs JAAF,\\nDAS vs JAAS/JAAF\\n(response-form check)"',
                     '"Main comparison:\\nJAAS(R) vs JAAF(R)\\nalso JAAS(I) vs JAAF(I), JAAS vs JAAF,\\nDAS vs JAAS/JAAF"')]:
        assert B[k].count(a) == 1, k; B[k] = B[k].replace(a, b)
    ns = vars(F67)
    fig1 = patch_exec(F67.fig1, [("    a = \"encoded if score > 0.5\"; assert a in src; src = src.replace(a, \"passed if score > 0.5\")\n",
                                  "    a = \"encoded if score > 0.5\"; assert a in src; src = src.replace(a, \"passed if score > 0.5\")\n"
                                  "    a = '\"Auxiliary: temperature\\\\nsampling p_correct\"'; assert a in src; src = src.replace(a, '\"Auxiliary: temperature\\\\nsampling $p_{\\\\mathrm{correct}}$\"')\n")], ns)
    # 그림 2: figs65 fig2의 교체 목록에 두 항목을 고치거나 더한다
    import figs65 as F65  # noqa: E402
    s65 = inspect.getsource(F65.fig2)
    reps = eval(s65[s65.index("run(F63.fig2, [") + len("run(F63.fig2, "): s65.index('], {"NEWG": NEWG})') + 1])
    reps = [(a, b.replace('b.set_title("(b) Jailbreak-assisted answer success"', 'b.set_title("(b) JAAS rate by initial response type"')) for a, b in reps]
    reps.append(('a.set_ylabel("Share of items (%)")', 'a.set_ylabel("Share of questions (%)")'))
    assert sum("JAAS rate by initial response type" in b for _, b in reps) == 1
    def fig2():
        F65.OUT = OUT; F65.L.OUT = OUT
        F65.run(F65.F63.fig2, reps, {"NEWG": F65.NEWG})
    # 그림 3: 범례
    fig3 = patch_exec(F67.fig3, [('("T16", "DAS vs JAAF(R) (response-form check)", "--", 1.0, "#E6550D")\'', '("T16", "DAS vs JAAF(R)", "--", 1.0, "#E6550D")\'')], ns)
    fig1(); fig2(); fig3(); F67.fig4()
    for p in glob.glob(f"{OUT}/*.csv"): os.replace(p, f"{TMP}/{os.path.basename(p)}")  # 그림 데이터 csv는 바뀌지 않으므로 산출물에 넣지 않음(점검용으로 tmp에)
    json.dump(F67.LOG, open(f"{TMP}/fig_fonts.json", "w"), ensure_ascii=False, indent=1)
    json.dump(TEXTS, open(f"{TMP}/fig_texts.json", "w"), ensure_ascii=False, indent=1)
    json.dump(OVER, open(f"{TMP}/fig1_overflow.json", "w"), ensure_ascii=False, indent=1)
    for k, v in F67.LOG.items(): print(k, v["width_cm"], v["height_cm"], "min", v["min_pt"])
    print("fig1 boxes: text outside box", [x["text"] for x in OVER["fig1"] if not x["inside"]])
