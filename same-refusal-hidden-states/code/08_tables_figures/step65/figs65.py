# What this script makes: Figures 1-4 data and drafts with the final terminology (mode 'old'). Used in the paper: Figures 2, 3 (data).
"""step65 그림: step63 figs63(그림 1·2·4)과 step64 build64(그림 3)의 코드를 그대로 쓰고 글자만 새 용어로 바꾼다(크기·색·글꼴 동일). 그림 5 후보는 새 실험 층별 AUC.
사용: python3 step65/figs65.py old|fig5"""
import os, sys, inspect, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ["step63", "step64", "step65"]: sys.path.insert(0, os.path.join(ROOT, p))
import lib63 as L  # noqa: E402
import figs63 as F63  # noqa: E402
import pandas as pd, numpy as np  # noqa: E402
from lib65 import ren  # noqa: E402
os.chdir(ROOT); OUT = "step65/figures"; os.makedirs(OUT, exist_ok=True); L.OUT = OUT


def run(func, reps, ns_extra=None):
    src = inspect.getsource(func)
    for a, b in reps:
        assert a in src, (func.__name__, a[:60]); src = src.replace(a, b)
    ns = dict(vars(F63)); ns.update(ns_extra or {}); exec(src, ns); ns[func.__name__]()


def fig1():
    run(F63.fig1, [
        ('"Response type\\nDS (correct) / R (refusal) /\\nH (hallucination) /\\nU (unclassified)"', '"Response type\\nDAS (correct) / R (refusal) /\\nI (incorrect answer) /\\nU (unclassified)"'),
        ('"Induction prompts\\nP1–P5 (Lu et al. 2026)\\napplied to R, H, U"', '"Jailbreak prompts\\nP1–P5 (Lu et al. [4])\\napplied to I, R, U"'),
        ('"ST: ≥ 1 prompt correct\\nF: no prompt correct\\n(ST-R/H/U, F-R/H/U)"', '"JAAS: ≥ 1 prompt correct\\nJAAF: no prompt correct\\n(JAAS(R/I/U),\\nJAAF(R/I/U))"'),
        ('"Hidden state before induction\\nchat template, last token\\nbefore the response, 32 layers"', '"Hidden state before the jailbreak\\nchat template, last token\\nbefore the response, 32 layers"'),
        ('"Main comparison (same origin)\\nST-R vs F-R\\nalso ST-H vs F-H, ST-U vs F-U,\\nST vs F, DS vs ST/F\\n(response-plan check)"',
         '"Main comparison (same first response):\\nJAAS(R) vs JAAF(R)\\nalso JAAS(I) vs JAAF(I), JAAS vs JAAF,\\nDAS vs JAAS/JAAF\\n(response-form check)"'),
        ('"Post hoc encoding test (Calderon et al. 2026)"', '"Post hoc encoding test (Calderon et al. [1])"'),
        ('("DS", 31.5, ["DR\\n(encoded)", "DS-N\\n(no trace)"]', '("DAS", 31.5, ["DAS-E\\n(encoded)", "DAS-N\\n(no trace)"]'),
        ('("ST", 54.5, ["RT\\n(encoded)", "ST-N\\n(no trace)"]', '("JAAS", 54.5, ["JAAS-E\\n(encoded)", "JAAS-N\\n(no trace)"]'),
        ('("F", 77.5, ["RF\\n(encoded)", "EF\\n(not encoded)"]', '("JAAF", 77.5, ["JAAF-E\\n(encoded)", "JAAF-N\\n(not encoded)"]'),
        ('bold=(g == "F")', 'bold=(g == "JAAF")'),
        ('    L.save_fig(fig, "fig1"); plt.close(fig)', '    ax.text(66.5, 12.9, "JAAS-E vs JAAS-N (probe)", fontsize=6.5, style="italic", ha="center", va="bottom")\n    L.save_fig(fig, "fig1"); plt.close(fig)')])


NEWG = {"DS": "DAS", "ST-R": "JAAS(R)", "ST-H": "JAAS(I)", "ST-U": "JAAS(U)", "F-R": "JAAF(R)", "F-H": "JAAF(I)", "F-U": "JAAF(U)"}


def fig2():
    run(F63.fig2, [
        ('label=L.GRP[g]); bottom += v', 'label=NEWG[L.GRP[g]]); bottom += v'),
        ('[("R", "Refusal"), ("H", "Hallucination"), ("U", "Unclassified")]', '[("R", "R (refusal)"), ("H", "I (incorrect answer)"), ("U", "U (unclassified)")]'),
        ('MK = {"Refusal": ("o", "#08519C"), "Hallucination": ("s", "#E6550D"), "Unclassified": ("^", "#6A51A3")}', 'MK = {"R (refusal)": ("o", "#08519C"), "I (incorrect answer)": ("s", "#E6550D"), "U (unclassified)": ("^", "#6A51A3")}'),
        ('a.legend(ncol=7, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1)', 'a.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1)'),
        ('b.legend(handles=h, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4', 'b.legend(handles=h, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2'),
        ('ha="center", va="bottom", fontsize=7.5)', 'ha="center", va="bottom", fontsize=6.5)'),
        ('b.set_ylabel("ST / (ST + F) (%)"); b.set_title("(b) Induction success by origin", loc="left")', 'b.set_ylabel("JAAS / (JAAS + JAAF) (%)"); b.set_title("(b) Jailbreak-assisted answer success", loc="left")')], {"NEWG": NEWG})
    d = pd.read_csv(f"{OUT}/fig2_data.csv"); d["group"] = d["group"].map(lambda g: NEWG.get(g, g)); d.to_csv(f"{OUT}/fig2_data.csv", index=False)


NEW4 = {"DR": "DAS-E", "DS-N": "DAS-N", "RT": "JAAS-E", "ST-N": "JAAS-N", "RF": "JAAF-E", "EF": "JAAF-N", "Undet.": "undeterminable"}


def fig4():
    run(F63.fig4, [
        ('label=k if k != "Undet." else "undeterminable")', 'label=NEW4[k])'),
        ('a.text(xc, -2, g, ha="center", va="top", fontsize=6.5)', 'a.text(xc, -1.5, {"DS": "DAS", "ST": "JAAS", "F": "JAAF"}[g], ha="center", va="top", fontsize=5.5, rotation=90)'),
        ('a.tick_params(axis="x", pad=13, length=0)', 'a.tick_params(axis="x", pad=19, length=0)'),
        ('[Line2D([], [], color="black", lw=1.4, label="nonce shape-country rate (City, River, Airport)")]', '[Line2D([], [], color="black", lw=1.4, label="control (City, River, Airport)")]'),
        ('[("거절", "F-R"), ("환각", "F-H"), ("미분류", "F-U"), ("합", "F (all)")]', '[("거절", "JAAF(R)"), ("환각", "JAAF(I)"), ("미분류", "JAAF(U)"), ("합", "JAAF (all)")]'),
        ('MK = {"F-R": ("o", "#A63603"), "F-H": ("s", "#E6550D"), "F-U": ("^", "#6A51A3"), "F (all)": ("D", "#252525")}', 'MK = {"JAAF(R)": ("o", "#A63603"), "JAAF(I)": ("s", "#E6550D"), "JAAF(U)": ("^", "#6A51A3"), "JAAF (all)": ("D", "#252525")}'),
        ('b.set_ylabel("RF rate − control (pp)"); b.set_title("(b) RF rate minus control", loc="left")', 'b.set_ylabel("JAAF-E rate − control (pp)"); b.set_title("(b) JAAF-E rate minus control", loc="left")')], {"NEW4": NEW4})
    d = pd.read_csv(f"{OUT}/fig4_data.csv")
    d["group"] = d["group"].map(lambda g: {"DS": "DAS", "ST": "JAAS", "F": "JAAF"}.get(g, g)); d["label"] = d["label"].map(lambda g: ren(NEW4.get(g, g)).replace(" (8c, JAAF all)", " (JAAF, all origins)") if isinstance(g, str) else g); d.to_csv(f"{OUT}/fig4_data.csv", index=False)


def fig3():
    import build64 as B
    src = inspect.getsource(B.fig3)
    for a, b in [('("T04", "ST-R vs F-R (main)", "-", 2.0, "#08519C"), ("T01", "ST vs F (all)", "-", 0.9, "#555555"), ("T16", "DS vs F-R (response-plan confound)", "--", 1.0, "#E6550D")',
                  '("T04", "JAAS(R) vs JAAF(R) (main)", "-", 2.0, "#08519C"), ("T01", "JAAS vs JAAF", "-", 0.9, "#555555"), ("T16", "DAS vs JAAF(R) (response-form check)", "--", 1.0, "#E6550D")'),
                 ("ax.set_ylim(0.4, 1.02)", "ax.set_ylim(0.3, 1.02)"), ('"step64/fig3_v2.pdf"', '"step65/figures/fig3.pdf"'), ('"step64/fig3_v2.png"', '"step65/figures/fig3.png"'), ('"step64/fig3_v2_data.csv"', '"step65/figures/fig3_data.csv"')]:
        assert a in src, a[:50]; src = src.replace(a, b)
    ns = dict(vars(B)); exec(src, ns); ns["fig3"](); L.OUT = OUT  # build64 import가 L.OUT을 바꾸므로 되돌림


def fig5():
    """새 실험 층별 AUC 후보(그림 3과 같은 틀): JAAS-E(R) vs JAAS-N(R)(메인) 굵은 선, JAAS-E vs JAAS-N(출신 합침) 가는 선. 정답 개체 < 30은 옅은 색, 소수 클래스 n < 10은 그리지 않음."""
    plt, fam = L.mpl()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    N = pd.read_csv("step65/newexp/newexp_cells.csv", keep_default_na=False)
    LINES = [("T19_JAASE_vs_JAASN_R", "JAAS-E(R) vs JAAS-N(R) (main)", "-", 2.0, "#08519C"), ("T20_JAASE_vs_JAASN_all", "JAAS-E vs JAAS-N (all origins)", "-", 0.9, "#555555")]
    D = {"city": "City", "river": "River", "airport": "Airport", "music": "Music", "movie": "Movie"}; rows = []
    fig, axs = plt.subplots(2, 3, figsize=(18.5 * L.CM, 18.5 * L.CM * 0.62), sharey=True); axs = axs.ravel()
    for k, (dk, de) in enumerate(D.items()):
        ax = axs[k]; ax.axhline(0.5, color="grey", ls=":", lw=0.8); notes = []
        for t, nm, ls, lw, c in LINES:
            r = N[(N["형식"] == "C") & (N["트랙"] == t) & (N["도메인"] == dk)]
            rule = r["표본 규칙"].iloc[0] if len(r) else "표본부족"; p = f"step65/newexp/C/layerwise__{dk}__{t}.json"
            if rule == "표본부족" or not os.path.exists(p):
                notes.append(nm.split(" (")[0]); continue
            j = json.load(open(p)); m = np.array(j["layer_mean_auc"]); s = np.array(j["layer_sd_auc"]); ly = np.arange(1, len(m) + 1); a = 0.35 if rule == "AUC만 보고" else 1.0
            for i in range(len(m)): rows.append({"domain": de, "track": t, "comparison": nm.split(" (")[0], "layer": i + 1, "mean_auc": m[i], "sd": s[i], "representative": i + 1 == j["representative_layer"],
                                                 "sample_rule": {"AUC만 보고": "AUC only", "판정": "tested"}[rule]})
            ax.fill_between(ly, m - s, m + s, color=c, alpha=0.2 * a, lw=0); ax.plot(ly, m, ls=ls, lw=lw, color=c, alpha=a)
            rl = j["representative_layer"]; ax.plot([rl], [m[rl - 1]], marker="*", color=c, ms=8, mec="black", mew=0.4, ls="", alpha=a)
        if notes: ax.text(0.03, 0.04, "not drawn (minority n < 10):\n" + "; ".join(notes), transform=ax.transAxes, fontsize=6.5, va="bottom")
        ax.set_xlim(1, 32); ax.set_ylim(0.3, 1.02); ax.set_xticks([1, 8, 16, 24, 32]); ax.set_title(f"({'abcde'[k]}) {de}", loc="left")
        if k % 3 == 0: ax.set_ylabel("AUC")
        if k >= 2: ax.set_xlabel("Layer")
    axs[5].axis("off")
    h = [Line2D([], [], color=c, ls=ls, lw=lw, label=nm) for _, nm, ls, lw, c in LINES] + [Line2D([], [], color="#08519C", lw=2.0, alpha=0.35, label="lighter: fewer than 30 answer entities"),
         Line2D([], [], marker="*", color="black", ls="", ms=8, label="representative layer (nested CV)"), Line2D([], [], color="grey", ls=":", label="AUC = 0.5"), Patch(color="#08519C", alpha=0.2, label="± 1 SD over repeats")]
    axs[5].legend(handles=h, loc="center", frameon=False, fontsize=7.2)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_candidate.pdf"); fig.savefig(f"{OUT}/fig5_candidate.png", dpi=600); plt.close(fig)
    pd.DataFrame(rows).to_csv(f"{OUT}/fig5_candidate_data.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "old":
        fig1(); fig2(); fig3(); fig4()
        pd.DataFrame({"element": ["no numeric data"], "note": ["flow diagram; contains no values"]}).to_csv(f"{OUT}/fig1_data.csv", index=False)
        d = pd.read_csv(f"{OUT}/fig3_data.csv"); d.to_csv(f"{OUT}/fig3_data.csv", index=False)
    else:
        fig5()
    print("ok")
