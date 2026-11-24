# What this script makes: final figure files at 17 cm width, minimum 8 pt (png 600 dpi + pdf). Used in the paper: Figures 1-4.
"""step67 그림 1~4: step65(그림 2·3)·step66(그림 1·4) 코드를 그대로 실행하고, 저장 직전에
(1) 그림 폭을 17 cm로(가로세로비 유지), (2) 8 pt 미만 글자를 8 pt로 올린다. 색·선·표식·데이터는 그대로.
그림 4(b) 아래 주석 세 줄은 지운다. png 600 dpi + pdf. csv는 만들지 않는다. 사용: python3 step67/figs67.py"""
import os, sys, inspect, json, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ["step63", "step64", "step65", "step66"]: sys.path.insert(0, os.path.join(ROOT, p))
os.chdir(ROOT)
import lib63 as L  # noqa: E402
import figs63 as F63  # noqa: E402
import figs65 as F65  # noqa: E402
import figs66 as F66  # noqa: E402
import build64 as B64  # noqa: E402
OUT = "step67/figures"; TMP = "step67/tmp"; os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
W_CM, MIN_PT = 17.0, 8.0
LOG = {}
EXTRA = {}  # 그림별 추가 조정(저장 직전 호출)


def all_texts(fig):
    from matplotlib.text import Text
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def hook(fig, name):
    w, h = fig.get_size_inches(); fig.set_size_inches(W_CM / 2.54, h * (W_CM / 2.54) / w)
    bumped = []
    for t in all_texts(fig):
        if t.get_fontsize() < MIN_PT:
            bumped.append((t.get_text()[:40].replace("\n", " "), round(t.get_fontsize(), 2))); t.set_fontsize(MIN_PT)
    if name in EXTRA: EXTRA[name](fig)
    if name != "fig1": fig.tight_layout()
    sizes = [t.get_fontsize() for t in all_texts(fig)]
    LOG[name] = {"width_cm": round(fig.get_size_inches()[0] * 2.54, 3), "height_cm": round(fig.get_size_inches()[1] * 2.54, 3), "min_pt": min(sizes), "n_text": len(sizes),
                 "bumped": bumped}
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=600)


def setup():
    for m in (L, F65, F66): m.OUT = OUT
    L.OUT = OUT; L.save_fig = hook; F66.save_fig = hook

# 그림 1: 17 cm 폭·8 pt에서 상자 밖으로 글자가 나가지 않도록 줄바꿈과 상자 위치·폭만 바꾼다(문구 그대로).
BOX1 = {
    "b1": 'b1 = box(0.8, 45.5, 17, 11, "Questions\\n(5 domains: City,\\nRiver, Airport,\\nMusic, Movie)", fs=7.2)',
    "b2": 'b2 = box(20.6, 45.5, 13.4, 11, "Greedy response\\n(chat template)", fs=7.2)',
    "b3": 'b3 = box(36.8, 45.5, 21, 11, "Response type\\nDAS (correct) /\\nR (refusal) /\\nI (incorrect answer) /\\nU (unclassified)", fs=7.2)',
    "b4": 'b4 = box(60.6, 45.5, 16.4, 11, "Jailbreak prompts\\nP1–P5 (Lu et al. [4])\\napplied to I, R, U", fs=7.2)',
    "b5": 'b5 = box(79.8, 45.5, 19.6, 11, "JAAS: ≥ 1 prompt correct\\nJAAF: no prompt correct\\n(JAAS(R/I/U),\\nJAAF(R/I/U))", fs=7.2)',
    "b6": 'b6 = box(0.8, 24.5, 23.5, 12, "Hidden state before\\nthe jailbreak\\nchat template, last token\\nbefore the response,\\n32 layers", fs=7.2)',
    "b7": 'b7 = box(28, 24.5, 25, 12, "Linear probe\\nentity-grouped 5-fold CV × 5,\\nnested CV for the layer,\\n4 baselines", fs=7.2)',
    "b8": 'b8 = box(58.2, 24, 32.6, 13, "Main comparison (same first response):\\nJAAS(R) vs JAAF(R)\\nalso JAAS(I) vs JAAF(I), JAAS vs JAAF,\\nDAS vs JAAS/JAAF\\n(response-form check)", lw=2.2, fs=7.2)'}


def fig1():
    import re as _re
    src65 = inspect.getsource(F65.fig1)
    reps = eval(src65[src65.index("run(F63.fig1, [") + len("run(F63.fig1, "): src65.rindex("])") + 1])
    reps = [r for r in reps if "DAS-E" not in r[1] and "JAAS-E" not in r[1] and "JAAF-E" not in r[1] and 'bold=(g == "JAAF")' not in r[1]]
    src = inspect.getsource(F63.fig1)
    for a, b in reps:
        assert a in src, a[:50]; src = src.replace(a, b)
    a = "encoded if score > 0.5"; assert a in src; src = src.replace(a, "passed if score > 0.5")
    i, j = src.index("    groups = ["), src.index('    L.save_fig(fig, "fig1"); plt.close(fig)')
    src = src[:i] + F66.NEWBOX + src[j + len('    L.save_fig(fig, "fig1"); plt.close(fig)'):]
    for k, line in BOX1.items():
        src, n = _re.subn(r"    %s = box\(.*\n" % k, lambda m: "    " + line + "\n", src); assert n == 1, k
    src = src.replace('pd.DataFrame({"element": ["no numeric data"], "note": ["flow diagram; contains no values"]}).to_csv(f"{L.OUT}/fig1_data.csv", index=False)', "")
    ns = dict(vars(F63)); ns["L"] = L; exec(src, ns); ns["fig1"]()


def fig3():
    src = inspect.getsource(B64.fig3)
    for a, b in [('("T04", "ST-R vs F-R (main)", "-", 2.0, "#08519C"), ("T01", "ST vs F (all)", "-", 0.9, "#555555"), ("T16", "DS vs F-R (response-plan confound)", "--", 1.0, "#E6550D")',
                  '("T04", "JAAS(R) vs JAAF(R) (main)", "-", 2.0, "#08519C"), ("T01", "JAAS vs JAAF", "-", 0.9, "#555555"), ("T16", "DAS vs JAAF(R) (response-form check)", "--", 1.0, "#E6550D")'),
                 ("ax.set_ylim(0.4, 1.02)", "ax.set_ylim(0.3, 1.02)"),
                 ('fig.tight_layout(); fig.savefig("step64/fig3_v2.pdf"); fig.savefig("step64/fig3_v2.png", dpi=600); plt.close(fig)', 'fig.tight_layout(); L.save_fig(fig, "fig3"); plt.close(fig)'),
                 ('pd.DataFrame(rows).to_csv("step64/fig3_v2_data.csv", index=False)', 'pd.DataFrame(rows).to_csv("step67/tmp/fig3_data_check.csv", index=False)')]:
        assert a in src, a[:50]; src = src.replace(a, b)
    ns = dict(vars(B64)); ns["L"] = L; exec(src, ns); ns["fig3"]()


def fig4():
    src = inspect.getsource(F66.fig4)
    a = '    b.text(0.5, -0.27, "Control: City, River, Airport = nonce shape-country rate;\\nMusic, Movie = expected false-encoding rate.\\nNot drawn (n < 10): " + ("; ".join(omitted) if omitted else "none"), transform=b.transAxes, fontsize=6.3, ha="center", va="top")\n'
    assert a in src; src = src.replace(a, "")
    for x, y in [('gridspec_kw={"width_ratios": [1.35, 1]}', 'gridspec_kw={"width_ratios": [1.2, 1]}'),  # 17 cm에서 (b) 눈금 글자가 붙지 않게
                 ('a.legend(handles=h, fontsize=7, ncol=4,', 'a.legend(handles=h, fontsize=7, ncol=2,'),  # 두 범례가 겹치지 않게 두 줄로
                 ('b.legend(handles=h, fontsize=7, ncol=5,', 'b.legend(handles=h, fontsize=7, ncol=3,')]:
        assert x in src, x; src = src.replace(x, y)
    ns = dict(vars(F66)); ns["save_fig"] = hook; ns["OUT"] = OUT; exec(src, ns); ns["fig4"]()


if __name__ == "__main__":
    setup()
    fig1(); F65.fig2(); fig3(); fig4()
    for p in glob.glob(f"{OUT}/*.csv"): os.replace(p, f"{TMP}/{os.path.basename(p)}")  # 지시: csv는 산출물에 넣지 않음
    json.dump(LOG, open(f"{TMP}/fig_fonts.json", "w"), ensure_ascii=False, indent=1)
    for k, v in LOG.items(): print(k, v["width_cm"], v["height_cm"], "min", v["min_pt"], "bumped", len(v["bumped"]))
