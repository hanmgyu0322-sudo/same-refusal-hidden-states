# What this script makes: figure code for Figures 1, 2 and 4 (called by step65/66/67). Used in the paper: Figures 1, 2, 4.
"""step63 그림 1~4(동결 결과 값만, 예외는 Figure 2(b) Wilson 구간). 사용: python3 step63/figs63.py"""
import json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib63 as L  # noqa: E402
from mdtab import md_table  # noqa: E402
from lib63 import D2E, DOM_KO, DOM_EN, CM, COL, HATCH  # noqa: E402
plt, FAM = L.mpl()
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
W1, W2 = 13.9 * CM, 18.5 * CM
LAB = "step57/step57_labels.csv"; PW = "step57/step57_pairwise.csv"; LW = "step57/step57_layerwise_all.csv"; FIVE = "step61/step61_five_domain_summary.md"
SRC = {}


def fig1():
    fig = plt.figure(figsize=(W2, W2 * 0.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    def box(x, y, w, h, t, lw=0.8, ls="-", fc="white", fs=8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", lw=lw, ls=ls, ec="black", fc=fc))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)
        return (x, y, w, h)
    def arr(a, b, ls="-", lw=0.8):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=lw, ls=ls, color="black", shrinkA=2, shrinkB=2))
    # 위쪽 줄: 행동 분류
    b1 = box(1.5, 46, 16, 10, "Questions\n(5 domains: City, River,\nAirport, Music, Movie)", fs=7.2)
    b2 = box(21.5, 46, 12, 10, "Greedy response\n(chat template)", fs=7.2)
    b3 = box(37.5, 46, 20, 10, "Response type\nDS (correct) / R (refusal) /\nH (hallucination) /\nU (unclassified)", fs=7.2)
    b4 = box(61.5, 46, 16, 10, "Induction prompts\nP1–P5 (Lu et al. 2026)\napplied to R, H, U", fs=7.2)
    b5 = box(81.5, 46, 17, 10, "ST: ≥ 1 prompt correct\nF: no prompt correct\n(ST-R/H/U, F-R/H/U)", fs=7.2)
    for a, b in [(b1, b2), (b2, b3), (b3, b4), (b4, b5)]:
        arr((a[0] + a[2] + 0.4, a[1] + a[3] / 2), (b[0] - 0.4, b[1] + b[3] / 2))
    # 가운데 줄: 은닉 상태와 프로브(점선 화살표가 지나갈 틈을 두도록 폭 조정, S63-D16)
    b6 = box(1.5, 25, 23, 11, "Hidden state before induction\nchat template, last token\nbefore the response, 32 layers", fs=7.2)
    b7 = box(29, 25, 24.5, 11, "Linear probe\nentity-grouped 5-fold CV × 5,\nnested CV for the layer,\n4 baselines", fs=7.2)
    b8 = box(59.5, 24, 29.5, 13, "Main comparison (same origin)\nST-R vs F-R\nalso ST-H vs F-H, ST-U vs F-U,\nST vs F, DS vs ST/F\n(response-plan check)", lw=2.2, fs=7.2)
    arr((b6[0] + b6[2] + 0.4, 30.5), (b7[0] - 0.4, 30.5)); arr((b7[0] + b7[2] + 0.4, 30.5), (b8[0] - 0.4, 30.5))
    arr((b5[0] + 4, b5[1] - 0.4), (b8[0] + b8[2] * 0.75, b8[1] + b8[3] + 0.4))
    arr((b1[0] + b1[2] / 2, b1[1] - 0.4), (b6[0] + b6[2] / 2, b6[1] + b6[3] + 0.4))
    # 보조: 온도샘플링
    b9 = box(1.5, 7, 22, 8, "Auxiliary: temperature\nsampling p_correct", lw=0.6, fs=7.5)
    arr((b9[0] + b9[2] * 0.75, b9[1] + b9[3] + 0.4), (b7[0] + 2.5, b7[1] - 0.4), ls=":")
    # 사후 인코딩 테스트(점선): DS, ST, F 각각 둘로 나눔. F 분기는 굵은 테두리
    X0, Y0, BW, BH = 29, 1.3, 69.5, 20.2
    ax.add_patch(FancyBboxPatch((X0, Y0), BW, BH, boxstyle="round,pad=0.4,rounding_size=1.5", lw=0.9, ls="--", ec="black", fc="none"))
    ax.text(X0 + 1.5, Y0 + BH - 0.6, "Post hoc encoding test (Calderon et al. 2026)", fontsize=8, fontweight="bold", va="top")
    ax.text(X0 + 1.5, Y0 + BH - 3.6, "proposition completion + contextual question\nT = 1, 8 samples; encoded if score > 0.5\nnonce-name / nonce-title control", fontsize=7.2, va="top")
    top = Y0 + BH + 0.5
    arr((56.25, b3[1] - 0.4), (56.25, top), ls="--")          # Response type(DS) → 점선 상자
    arr((94.5, b5[1] - 0.4), (94.5, top), ls="--")            # ST/F → 점선 상자
    groups = [("DS", 31.5, ["DR\n(encoded)", "DS-N\n(no trace)"], [8.5, 8.5], 0.8), ("ST", 54.5, ["RT\n(encoded)", "ST-N\n(no trace)"], [8.5, 8.5], 0.8),
              ("F", 77.5, ["RF\n(encoded)", "EF\n(not encoded)"], [8.5, 10.5], 1.4)]
    for g, x, labs, ws, lw in groups:
        cx = [x, x + ws[0] + 1.5]; gw = ws[0] + 1.5 + ws[1]; px = x + gw / 2
        pb = box(px - 3, 8.8, 6, 3.4, g, lw=lw, fs=8, bold=(g == "F"))
        for c, lab, w in zip(cx, labs, ws):
            cb = box(c, 2.2, w, 4.6, lab, lw=lw, fs=6.8)
            arr((px, pb[1] - 0.4), (c + w / 2, cb[1] + cb[3] + 0.4), lw=lw)
    L.save_fig(fig, "fig1"); plt.close(fig)
    pd.DataFrame({"element": ["no numeric data"], "note": ["flow diagram; contains no values"]}).to_csv(f"{L.OUT}/fig1_data.csv", index=False)
    SRC["fig1"] = []


def wilson(k, n, z=1.959963984540054):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def fig2():
    D = pd.read_csv(LAB, keep_default_na=False); G = ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U"]; rows = []
    for dk, de in D2E.items():
        x = D[D["도메인"] == dk]
        for g in G: rows.append({"panel": "a", "domain": de, "group": L.GRP[g], "n": int((x["그룹"] == g).sum()), "total": len(x), "share": (x["그룹"] == g).mean()})
        for o, on in [("R", "Refusal"), ("H", "Hallucination"), ("U", "Unclassified")]:
            st, f = int((x["그룹"] == f"ST_{o}").sum()), int((x["그룹"] == f"F_{o}").sum()); lo, hi = wilson(st, st + f)
            rows.append({"panel": "b", "domain": de, "group": on, "n": st, "total": st + f, "share": st / (st + f) if st + f else np.nan, "ci_lo": lo, "ci_hi": hi, "ci_method": "Wilson (S63-D5)"})
    T = pd.DataFrame(rows); T.to_csv(f"{L.OUT}/fig2_data.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, W2 * 0.45), gridspec_kw={"width_ratios": [1.15, 1]})
    A = T[T.panel == "a"]; xs = np.arange(5); bottom = np.zeros(5)
    for g in G:
        v = np.array([A[(A.domain == de) & (A.group == L.GRP[g])].share.iloc[0] for de in DOM_EN]) * 100
        a.bar(xs, v, 0.7, bottom=bottom, color=COL[L.GRP[g]], hatch=HATCH[L.GRP[g]], edgecolor="black", lw=0.4, label=L.GRP[g]); bottom += v
    for i, de in enumerate(DOM_EN):
        a.text(i, 101.5, f"n = {A[A.domain == de].total.iloc[0]:,}", ha="center", va="bottom", fontsize=7.5)
    a.set_xticks(xs, DOM_EN); a.set_ylim(0, 110); a.set_yticks(range(0, 101, 20)); a.set_ylabel("Share of items (%)"); a.set_title("(a) Behavioral groups", loc="left")
    a.legend(ncol=7, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, handlelength=1.2, columnspacing=0.8)
    B = T[T.panel == "b"]; MK = {"Refusal": ("o", "#08519C"), "Hallucination": ("s", "#E6550D"), "Unclassified": ("^", "#6A51A3")}
    for k, (on, (m, c)) in enumerate(MK.items()):
        x = B[B.group == on]; xx = np.arange(5) + (k - 1) * 0.22
        for xi, (_, r) in zip(xx, x.iterrows()):
            if not r.total: continue
            b.errorbar(xi, r.share * 100, yerr=[[100 * (r.share - r.ci_lo)], [100 * (r.ci_hi - r.share)]], fmt="none", ecolor=c, lw=0.8, capsize=1.5)
            b.plot(xi, r.share * 100, m, color=c, mfc=c if r.total >= 30 else "white", ms=4.5, mew=0.9)
    b.set_xticks(np.arange(5), DOM_EN); b.set_ylim(0, 100); b.set_ylabel("ST / (ST + F) (%)"); b.set_title("(b) Induction success by origin", loc="left")
    h = [Line2D([], [], marker=m, color=c, ls="", ms=4.5, label=on) for on, (m, c) in MK.items()] + [Line2D([], [], marker="o", color="black", mfc="white", ls="", ms=4.5, label="denominator < 30")]
    b.legend(handles=h, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False, handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(); L.save_fig(fig, "fig2"); plt.close(fig); SRC["fig2"] = [(LAB, "도메인, 그룹(개수)")]


def fig3():
    W = pd.read_csv(LW); P = pd.read_csv(PW, keep_default_na=False)
    LINES = [("T04", "ST-R vs F-R (main)", "-", 2.0, "#08519C"), ("T01", "ST vs F (all)", "-", 0.9, "#555555"), ("T16", "DS vs F-R (response-plan confound)", "--", 1.0, "#E6550D")]
    rows = []; fig, axs = plt.subplots(2, 3, figsize=(W2, W2 * 0.62), sharey=True); axs = axs.ravel()
    for k, (dk, de) in enumerate(D2E.items()):
        ax = axs[k]; ax.axhline(0.5, color="grey", ls=":", lw=0.8); ins = []
        for t, nm, ls, lw, c in LINES:
            cat = P[(P["트랙"] == t) & (P["도메인"] == dk) & (P["형식"] == "C")]["판정 범주"].iloc[0]
            x = W[(W["도메인"] == dk) & (W["트랙"] == t) & (W["형식"] == "C")].sort_values("층")
            for _, r in x.iterrows():
                rows.append({"domain": de, "track": t, "comparison": nm.split(" (")[0], "layer": int(r["층"]), "mean_auc": r["평균 AUC"], "sd": r["표준편차"], "representative": bool(r["대표층"]),
                             "verdict_step57": L.VERDICT.get(cat, cat), "drawn": cat not in ("표본부족", "보류")})
            if cat in ("표본부족", "보류") or not len(x):
                ins.append(nm.split(" (")[0]); continue
            m, s = x["평균 AUC"].to_numpy(), x["표준편차"].to_numpy(); ly = x["층"].to_numpy()
            ax.fill_between(ly, m - s, m + s, color=c, alpha=0.2, lw=0); ax.plot(ly, m, ls=ls, lw=lw, color=c)
            rp = x[x["대표층"]]
            if len(rp): ax.plot(rp["층"], rp["평균 AUC"], marker="*", color=c, ms=8, mec="black", mew=0.4, ls="")
        if ins:
            ax.text(0.03, 0.04, "insufficient: " + "; ".join(ins), transform=ax.transAxes, fontsize=7, va="bottom")
        ax.set_xlim(1, 32); ax.set_ylim(0.4, 1.02); ax.set_xticks([1, 8, 16, 24, 32]); ax.set_title(f"({'abcde'[k]}) {de}", loc="left")
        if k % 3 == 0: ax.set_ylabel("AUC")
        if k >= 2: ax.set_xlabel("Layer")
    axs[5].axis("off")
    h = [Line2D([], [], color=c, ls=ls, lw=lw, label=nm) for _, nm, ls, lw, c in LINES] + [Line2D([], [], marker="*", color="black", ls="", ms=8, label="representative layer (nested CV)"),
         Line2D([], [], color="grey", ls=":", label="AUC = 0.5"), Patch(color="#08519C", alpha=0.2, label="± 1 SD over repeats")]
    axs[5].legend(handles=h, loc="center", frameon=False, fontsize=7.5)
    fig.tight_layout(); L.save_fig(fig, "fig3"); plt.close(fig)
    pd.DataFrame(rows).to_csv(f"{L.OUT}/fig3_data.csv", index=False); SRC["fig3"] = [(LW, "트랙 T04, T01, T16 형식 C: 층, 평균 AUC, 표준편차, 대표층"), (PW, "판정 범주(그릴지 여부)")]


ITEMS = {"City": ("step59/step59_items.csv", "재분류 라벨", "추측 쉬움", None), "River": ("step61/step61_items_river.csv", "재분류 라벨", "추측 쉬움", "제목 중복"),
         "Airport": ("step61/step61_items_airport.csv", "재분류 라벨", "추측 쉬움", "제목 중복"), "Music": ("step60/step60_items_v3b.csv", "재분류 라벨_v3b", "추측 쉬움_v3b", "제목 중복"),
         "Movie": ("step61/step61_items_movie.csv", "재분류 라벨", "추측 쉬움", "제목 중복")}


def fig4():
    rows = []; C = md_table(FIVE, "## 8c."); SRC["fig4"] = [(FIVE, "8c 추측 어려움 버전")]
    NC = {"Music": ("step60/step60_summary_v3b.md", "## 6.", lambda t: t[(t["버전"] == "v3b") & (t["판정"] == "원 논문")]["일관되게 답함"].iloc[0]),
          "Movie": ("step61/step61_summary.md", "### 영화 1.", lambda t: t[t["집단"] == "가짜 대조군"]["인코딩됨"].iloc[0])}
    for de, (p, lc, gc, dc) in ITEMS.items():
        I = pd.read_csv(p, keep_default_na=False); I = I[I["집단"] != "NONCE"]; m = ~I[gc].astype(str).eq("True")
        if dc and de in ("Music", "Movie"): m &= ~I[dc].astype(str).eq("True")
        I = I[m]; SRC["fig4"].append((p, f"집단, {lc}, {gc}" + (f", {dc}" if dc else "")))
        for g, labs in [("DS", ["DR", "DS-N", "판정 불가"]), ("ST", ["RT", "ST-N", "판정 불가"]), ("F", ["RF", "EF", "판정 불가"])]:
            x = I[I["집단"] == g]
            for l in labs:
                rows.append({"panel": "a", "domain": de, "group": g, "label": "Undet." if l == "판정 불가" else l, "n": int((x[lc] == l).sum()), "total": len(x), "share": (x[lc] == l).mean() if len(x) else np.nan})
        ctl = float(re.search(r"/ ([\d.]+)%", C[(C["도메인"] == {v: k for k, v in D2E.items()}[de]) & (C["F 출신"] == "합")]["추측 어려움: RF 비율 / 대조군"].iloc[0]).group(1))
        kind = "expected false-encoding rate (8c, F all)" if de in NC else "nonce answered with shape country (8c, F all)"
        rows.append({"panel": "a_control", "domain": de, "group": "F", "label": kind, "share": ctl / 100})
        dk = {v: k for k, v in D2E.items()}[de]
        for o, on in [("거절", "F-R"), ("환각", "F-H"), ("미분류", "F-U"), ("합", "F (all)")]:
            r = C[(C["도메인"] == dk) & (C["F 출신"] == o)].iloc[0]; s = r["추측 어려움: 차이 [95% CI]"]
            mm = re.match(r"([+\-][\d.]+)%p \[([+\-][\d.]+), ([+\-][\d.]+)\]", s)
            rows.append({"panel": "b", "domain": de, "group": on, "diff_pp": float(mm.group(1)), "ci_lo_pp": float(mm.group(2)), "ci_hi_pp": float(mm.group(3)), "n": int(r["추측 어려움: n"].replace(",", "")),
                         "reference": "expected false-encoding rate" if de in ("Music", "Movie") else "nonce shape-country rate", "source_text": s})
    T = pd.DataFrame(rows); T.to_csv(f"{L.OUT}/fig4_data.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, W2 * 0.48), gridspec_kw={"width_ratios": [1.35, 1]})
    A = T[T.panel == "a"]; wbar = 0.26
    for i, de in enumerate(DOM_EN):
        for j, g in enumerate(["DS", "ST", "F"]):
            x = A[(A.domain == de) & (A.group == g)]; bot = 0; xc = i + (j - 1) * (wbar + 0.03)
            for _, r in x.iterrows():
                v = 100 * (r.share if r.share == r.share else 0)
                a.bar(xc, v, wbar, bottom=bot, color=COL[r.label], hatch=HATCH[r.label], edgecolor="black", lw=0.4); bot += v
            a.text(xc, -2, g, ha="center", va="top", fontsize=6.5)
            if g == "F":
                ctl = 100 * T[(T.panel == "a_control") & (T.domain == de)].share.iloc[0]
                if de in NC:
                    a.text(xc, 101, f"expected\n≈ {ctl:.2f}%", ha="center", va="bottom", fontsize=5.8)
                else:
                    a.plot([xc - wbar / 2 - 0.05, xc + wbar / 2 + 0.05], [ctl, ctl], color="black", lw=1.4)
    a.set_xticks(np.arange(5), DOM_EN); a.tick_params(axis="x", pad=13, length=0); a.set_ylim(0, 100); a.set_ylabel("Share in main-analysis group (%)"); a.set_title("(a) Composition by encoding", loc="left", pad=14)
    h = [Patch(facecolor=COL[k], hatch=HATCH[k], edgecolor="black", lw=0.4, label=k if k != "Undet." else "undeterminable") for k in ["DR", "DS-N", "RT", "ST-N", "RF", "EF", "Undet."]] + \
        [Line2D([], [], color="black", lw=1.4, label="nonce shape-country rate (City, River, Airport)")]
    a.legend(handles=h, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, handlelength=1.3, columnspacing=0.8)
    B = T[T.panel == "b"]; MK = {"F-R": ("o", "#A63603"), "F-H": ("s", "#E6550D"), "F-U": ("^", "#6A51A3"), "F (all)": ("D", "#252525")}
    b.axhline(0, color="grey", ls=":", lw=0.8); omitted = []
    for k, (on, (m, c)) in enumerate(MK.items()):
        x = B[B.group == on]; xx = np.arange(5) + (k - 1.5) * 0.17
        for xi, (_, r) in zip(xx, x.iterrows()):
            if r.n < 10:
                omitted.append(f"{r.domain} {on} (n = {int(r.n)})"); continue
            b.errorbar(xi, r.diff_pp, yerr=[[r.diff_pp - r.ci_lo_pp], [r.ci_hi_pp - r.diff_pp]], fmt="none", ecolor=c, lw=0.8, capsize=1.5)
            b.plot(xi, r.diff_pp, m, color=c, mfc=c if r.n >= 30 else "white", ms=3.8, mew=0.9)
    b.set_xticks(np.arange(5), DOM_EN); b.set_ylabel("RF rate − control (pp)"); b.set_title("(b) RF rate minus control", loc="left")
    h = [Line2D([], [], marker=m, color=c, ls="", ms=4, label=on) for on, (m, c) in MK.items()] + [Line2D([], [], marker="o", color="black", mfc="white", ls="", ms=4, label="n < 30")]
    b.legend(handles=h, fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, handletextpad=0.3, columnspacing=0.6)
    b.text(0.5, -0.27, "Control: City, River, Airport = nonce shape-country rate;\nMusic, Movie = expected false-encoding rate.\nNot drawn (n < 10): " + ("; ".join(omitted) if omitted else "none"), transform=b.transAxes, fontsize=6.3, ha="center", va="top")
    T.loc[T.panel == "b", "drawn"] = [("hollow" if n < 30 else "filled") if n >= 10 else "omitted (n < 10)" for n in T[T.panel == "b"].n]; T.to_csv(f"{L.OUT}/fig4_data.csv", index=False)
    fig.tight_layout(); L.save_fig(fig, "fig4"); plt.close(fig)


if __name__ == "__main__":
    for f in [fig1, fig2, fig3, fig4]:
        f(); print("ok", f.__name__, flush=True)
    json.dump({k: v for k, v in SRC.items()}, open(f"{L.OUT}/tmp/fig_sources.json", "w"), ensure_ascii=False, indent=1)
    print("font", FAM)
