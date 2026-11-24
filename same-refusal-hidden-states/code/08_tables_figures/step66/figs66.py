# What this script makes: final Figure 1 and Figure 4 (data fig4_data.csv). Used in the paper: Figures 1, 4.
"""step66 그림 1·4. 그림 1은 step65 fig1(= step63 fig1 + step65 글자 변경)에서 점선 상자 안만 바꾼다. 그림 4 (a)는 step66 표 6의 통과 비율·CI,
(b)는 step65 fig4_data.csv panel b 값 그대로(이름만 변경). 글꼴·색·크기는 step63/65와 같고 png는 300 dpi. 사용: python3 step66/figs66.py"""
import os, sys, re, inspect
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ["step63", "step64", "step65"]: sys.path.insert(0, os.path.join(ROOT, p))
os.chdir(ROOT)
import numpy as np, pandas as pd  # noqa: E402
import lib63 as L  # noqa: E402
import figs63 as F63  # noqa: E402
import figs65 as F65  # noqa: E402
OUT = "step66/figures"; os.makedirs(OUT, exist_ok=True); L.OUT = OUT
plt, FAM = L.mpl()
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def save_fig(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=300)


L.save_fig = save_fig  # step66 지시: png 300 dpi

# step65 fig1의 교체 목록(점선 상자 하위 상자·JAAS-E vs JAAS-N 글자는 쓰지 않음)
NEWBOX = '''    for g, px, lw in [("DAS", 40.75, 0.8), ("JAAS", 63.75, 0.8), ("JAAF", 87.75, 1.4)]:
        box(px - 4.5, 7.6, 9, 4.2, g, lw=lw, fs=8, bold=(g == "JAAF"))
    ax.text(63.75, 4.4, "pass rate in each group", fontsize=7.2, style="italic", ha="center", va="center")
    L.save_fig(fig, "fig1"); plt.close(fig)'''


def fig1():
    src65 = inspect.getsource(F65.fig1)
    reps = eval(src65[src65.index("run(F63.fig1, [") + len("run(F63.fig1, "): src65.rindex("])") + 1])
    reps = [r for r in reps if "DAS-E" not in r[1] and "JAAS-E" not in r[1] and "JAAF-E" not in r[1] and 'bold=(g == "JAAF")' not in r[1]]
    src = inspect.getsource(F63.fig1)
    for a, b in reps:
        assert a in src, a[:50]; src = src.replace(a, b)
    a = "encoded if score > 0.5"; assert a in src; src = src.replace(a, "passed if score > 0.5")
    i, j = src.index("    groups = ["), src.index('    L.save_fig(fig, "fig1"); plt.close(fig)')
    src = src[:i] + NEWBOX + src[j + len('    L.save_fig(fig, "fig1"); plt.close(fig)'):]
    ns = dict(vars(F63)); ns["L"] = L; exec(src, ns); ns["fig1"]()
    if os.path.exists(f"{OUT}/fig1_data.csv"): os.remove(f"{OUT}/fig1_data.csv")  # 지시 산출물 목록에 없음


def pr(s):
    m = re.match(r"([\d.]+)% \[([\d.]+), ([\d.]+)\]", s); return tuple(float(x) for x in m.groups())


def fig4():
    T6 = pd.read_csv("step66/tables/table6.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    S = pd.read_csv("step65/figures/fig4_data.csv")
    GC = {"DAS": ("Pass rate: DAS", "#636363"), "JAAS": ("Pass rate: JAAS", "#08519C"), "JAAF": ("Pass rate: JAAF (all)", "#A63603")}  # step65 그림 4의 DAS-E·JAAS-E·JAAF-E 색
    rows = []
    for de in L.DOM_EN:
        r = T6[T6["Domain"] == de].iloc[0]
        for g, (c, _) in GC.items():
            v, lo, hi = pr(r[c]); rows.append({"panel": "a", "domain": de, "group": g, "pass_rate_pct": v, "ci_lo": lo, "ci_hi": hi, "source": f"step66 table6 '{c}'"})
    A = pd.DataFrame(rows)
    C = S[S.panel == "a_control"].copy(); C["label"] = C["label"].str.replace(" (JAAF, all origins)", "", regex=False)
    B = S[S.panel == "b"].copy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(L.CM * 18.5, L.CM * 18.5 * 0.48), gridspec_kw={"width_ratios": [1.35, 1]})
    wbar = 0.26
    for i, de in enumerate(L.DOM_EN):
        for j, (g, (_, col)) in enumerate(GC.items()):
            r = A[(A.domain == de) & (A.group == g)].iloc[0]; xc = i + (j - 1) * (wbar + 0.03)
            a.bar(xc, r.pass_rate_pct, wbar, color=col, edgecolor="black", lw=0.4)
            a.errorbar(xc, r.pass_rate_pct, yerr=[[r.pass_rate_pct - r.ci_lo], [r.ci_hi - r.pass_rate_pct]], fmt="none", ecolor="black", lw=0.8, capsize=1.5)
            if g == "JAAF":
                ctl = 100 * C[C.domain == de].share.iloc[0]
                if de in ("Music", "Movie"):
                    a.text(xc, r.ci_hi + 2.0, f"expected ≈ {ctl:.2f}%", ha="center", va="bottom", fontsize=5.8, rotation=90)  # 옆 막대와 겹치지 않게 세로
                else:
                    a.plot([xc - wbar / 2 - 0.05, xc + wbar / 2 + 0.05], [ctl, ctl], color="black", lw=1.4)
    a.set_xticks(np.arange(5), L.DOM_EN); a.tick_params(axis="x", length=0); a.set_ylim(0, 105); a.set_yticks(range(0, 101, 20))
    a.set_ylabel("Encoding-test pass rate (%)"); a.set_title("(a) Pass rate by group", loc="left")
    h = [Patch(facecolor=col, edgecolor="black", lw=0.4, label=g) for g, (_, col) in GC.items()] + [Line2D([], [], color="black", lw=1.4, label="control (City, River, Airport)")]
    a.legend(handles=h, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, handlelength=1.3, columnspacing=0.9)
    # (b) step63/65와 같은 코드, 이름만 변경
    MK = {"JAAF(R)": ("o", "#A63603"), "JAAF(I)": ("s", "#E6550D"), "JAAF(U)": ("^", "#6A51A3"), "JAAF (all)": ("D", "#252525")}
    b.axhline(0, color="grey", ls=":", lw=0.8); omitted = []
    for k, (on, (m, c)) in enumerate(MK.items()):
        x = B[B.group == on]; xx = np.arange(5) + (k - 1.5) * 0.17
        for xi, (_, r) in zip(xx, x.iterrows()):
            if r.n < 10:
                omitted.append(f"{r.domain} {on} (n = {int(r.n)})"); continue
            b.errorbar(xi, r.diff_pp, yerr=[[r.diff_pp - r.ci_lo_pp], [r.ci_hi_pp - r.diff_pp]], fmt="none", ecolor=c, lw=0.8, capsize=1.5)
            b.plot(xi, r.diff_pp, m, color=c, mfc=c if r.n >= 30 else "white", ms=3.8, mew=0.9)
    b.set_xticks(np.arange(5), L.DOM_EN); b.set_ylabel("JAAF pass rate − control (pp)"); b.set_title("(b) JAAF pass rate minus control", loc="left")
    h = [Line2D([], [], marker=m, color=c, ls="", ms=4, label=on) for on, (m, c) in MK.items()] + [Line2D([], [], marker="o", color="black", mfc="white", ls="", ms=4, label="n < 30")]
    b.legend(handles=h, fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, handletextpad=0.3, columnspacing=0.6)
    b.text(0.5, -0.27, "Control: City, River, Airport = nonce shape-country rate;\nMusic, Movie = expected false-encoding rate.\nNot drawn (n < 10): " + ("; ".join(omitted) if omitted else "none"), transform=b.transAxes, fontsize=6.3, ha="center", va="top")
    fig.tight_layout(); save_fig(fig, "fig4"); plt.close(fig)
    D = pd.concat([A, C[["panel", "domain", "group", "label", "share"]], B], ignore_index=True)
    D.to_csv(f"{OUT}/fig4_data.csv", index=False)


if __name__ == "__main__":
    fig1(); fig4(); print("ok", FAM)
