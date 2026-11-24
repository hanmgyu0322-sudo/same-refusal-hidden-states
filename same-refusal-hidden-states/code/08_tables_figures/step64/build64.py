# What this script makes: table A7 (AUC method sensitivity) and Figure 3 code. Used in the paper: Table S7, Figure 3.
"""step64 산출물: 새 판정 규칙 표(_v2, docx+csv), fig3_v2, step64_report.md. 값은 step64_all_cells.csv와 step57·57c 파일에서만 읽는다."""
import os, sys, json, re
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "step63"))
import lib63 as L  # noqa: E402  (3선 표·템플릿·그림 공통)
L.OUT = "step64"; L.TPL = "step64/tmp/template_as_docx.docx"; os.chdir(ROOT)
A = pd.read_csv("step64/step64_all_cells.csv", keep_default_na=False)
D2E = {"도시": "City", "강": "River", "공항": "Airport", "음악": "Music", "영화": "Movie"}
TRK = {"T01": "ST vs F", "T02": "DS vs ST", "T03": "DS vs F", "T04": "ST-R vs F-R", "T05": "ST-H vs F-H", "T06": "ST-U vs F-U", "T07": "ST-R vs ST-H", "T08": "ST-R vs ST-U", "T09": "ST-H vs ST-U",
       "T10": "F-R vs F-H", "T11": "F-R vs F-U", "T12": "F-H vs F-U", "T13": "DS vs ST-R", "T14": "DS vs ST-H", "T15": "DS vs ST-U", "T16": "DS vs F-R", "T17": "DS vs F-H", "T18": "DS vs F-U"}
KB = [("유명도", "Popularity"), ("표면", "Surface"), ("응답 길이", "Response length"), ("첫 단어", "First word")]
BE = {"유명도": "popularity", "표면": "surface", "응답 길이": "response length", "첫 단어": "first word", "": ""}
RULE = {"표본부족": "insufficient sample", "AUC만 보고": "AUC only", "판정": "tested"}
AV = {"유의": "significant", "비유의": "not significant", "": ""}
BV = {"기준선보다 높음": "above", "기준선과 차이 없음": "no difference", "기준선보다 낮음": "below", "": ""}
f3 = L.f3


def ci(r, lo, hi, pt=None):
    p = f3(r[pt]) if pt else ""
    if r.get(lo, "") == "": return p
    return f"{p} [{f3(r[lo])}, {f3(r[hi])}]".strip()


def bsum(s):
    if s == "": return ""
    if s == "모든 기준선보다 높음": return "above all baselines"
    inner = s[s.index("(") + 1:-1]
    return "not above all baselines (" + "; ".join(f"{BE[x.split(': ')[0]]}: {BV[x.split(': ')[1]]}" for x in inner.split(", ")) + ")"


def main_cols(r):
    o = {"n (pos/neg)": r["n (pos/neg)"], "Entities (pos/neg)": r["정답 개체 (pos/neg)"], "Sample rule": RULE[r["표본 규칙"]],
         "Probe AUC [95% CI]": ci(r, "프로브 CI 하한", "프로브 CI 상한", "프로브 AUC"), "Rep. layer": "" if r.get("대표층", "") == "" else str(int(float(r["대표층"])))}
    for k, e in KB: o[e] = f3(r.get(f"기준선 {k} AUC", ""))
    o["Best baseline"] = BE[r.get("최고 기준선", "")]
    o["Probe − best [95% CI]"] = ci(r, "D_best CI 하한", "D_best CI 상한", "D_best 점추정") if r.get("D_best 점추정", "") != "" else ""
    o["A: significance"] = AV[r.get("판정 A", "")]; o["B: vs. baselines"] = bsum(r.get("B-종합", "")); return o


def full_cols(r):
    o = {"Track": r["트랙"], "Comparison": TRK[r["트랙"]], "Domain": D2E[r["도메인"]], "Sample rule": RULE[r["표본 규칙"]], "n (pos/neg)": r["n (pos/neg)"], "Entities (pos/neg)": r["정답 개체 (pos/neg)"],
         "Minority n / entities": f"{r['소수 클래스 n']} / {r['소수 클래스 정답 개체 수']}".strip(" /"), "Probe AUC [95% CI]": ci(r, "프로브 CI 하한", "프로브 CI 상한", "프로브 AUC"),
         "Rep. layer": "" if r.get("대표층", "") == "" else str(int(float(r["대표층"])))}
    for k, e in KB:
        o[f"{e} AUC [95% CI]"] = ci(r, f"기준선 {k} CI 하한", f"기준선 {k} CI 상한", f"기준선 {k} AUC") if r.get(f"기준선 {k} AUC", "") != "" else ""
        d = ci(r, f"차이 {k} CI 하한", f"차이 {k} CI 상한", f"차이 {k}") if r.get(f"차이 {k}", "") != "" else ""
        o[f"Probe − {e.lower()} [95% CI]"] = (d + (f" ({BV[r[f'B {k}']]})" if r.get(f"B {k}", "") else "")).strip()
    o["Best baseline"] = BE[r.get("최고 기준선", "")]; o["Probe − best [95% CI]"] = ci(r, "D_best CI 하한", "D_best CI 상한", "D_best 점추정") if r.get("D_best 점추정", "") != "" else ""
    o["A: significance"] = AV[r.get("판정 A", "")]; o["B: vs. baselines"] = bsum(r.get("B-종합", ""))
    o["Label-shuffle AUC"] = f3(r.get("라벨 셔플 AUC", "")); o["Undersampled AUC"] = f3(r.get("V-3 AUC", "")); o["Discarded resamples"] = "" if r.get("버린 부트스트랩 표본 수", "") == "" else str(int(float(r["버린 부트스트랩 표본 수"])))
    return o


SAMPLE = ("Sample rule: the minority class is the compared group with fewer items (on ties, fewer answer entities); entities are its distinct answer entities. "
          "Minority n < 10: insufficient sample, nothing reported. Minority n ≥ 10 and entities < 30: AUC point estimates only (mean of 5 repeats), no CI and no verdict. Entities ≥ 30: CI and verdicts. The same rule applies to probe, baselines and differences.")
BOOT = ("AUC: mean over 5 repeats of the out-of-fold AUC from entity-grouped 5-fold CV (probe layer chosen by inner 3-fold CV in each outer fold). Baselines (popularity, surface = name length + question tokens, "
        "response length, first word of the greedy response) are logistic models trained on the same outer folds. 95% CI: paired entity-cluster bootstrap, 500 resamples per repeat × 5 repeats = 2,500; "
        "answer entities pooled across both groups are resampled with replacement and probe and baseline AUCs are computed on the same resampled items; resamples with one class only are redrawn. "
        "Popularity is missing for some Music and Movie items; its AUC and its difference from the probe use only items with popularity. River has no popularity baseline.")
VERD = ("Verdict A (significance): significant if the lower bound of the probe AUC CI > 0.5, otherwise not significant. Verdict B (vs. each baseline): above if the CI of probe AUC − baseline AUC is entirely > 0, "
        "below if entirely < 0, otherwise no difference. 'Above all baselines' requires 'above' for every available baseline. Best baseline: highest baseline AUC point estimate, fixed before bootstrapping.")
OUTS = []


def save(name, cap, df, fn, land=True, parts=None):
    OUTS.append(L.save_table(name, cap, df, fn, landscape=land, parts=parts))


def tables():
    C = A[(A["형식"] == "C") & (A["p_correct 구간"] == "")]
    def row(t, d): return C[(C["트랙"] == t) & (C["도메인"] == d)].iloc[0].to_dict()
    def brow(d, b): return A[(A["트랙"] == "T04") & (A["도메인"] == d) & (A["p_correct 구간"] == b)].iloc[0].to_dict()
    rows = []
    for dk, de in D2E.items():
        r = row("T04", dk); z = brow(dk, "0"); o = {"Domain": de, **main_cols(r)}
        o.update({"p=0: n (pos/neg)": z["n (pos/neg)"], "p=0: sample rule": RULE[z["표본 규칙"]], "p=0: probe AUC [95% CI]": ci(z, "프로브 CI 하한", "프로브 CI 상한", "프로브 AUC"),
                  "p=0: best baseline": BE[z.get("최고 기준선", "")], "p=0: probe − best [95% CI]": ci(z, "D_best CI 하한", "D_best CI 상한", "D_best 점추정") if z.get("D_best 점추정", "") != "" else "",
                  "p=0: A": AV[z.get("판정 A", "")], "p=0: B": bsum(z.get("B-종합", ""))}); rows.append(o)
    save("table2_v2", "Table 2. Main result: probe separating ST-R from F-R before induction (format C).", pd.DataFrame(rows),
         "pos = ST-R, neg = F-R. Baseline columns are AUC point estimates. p=0 columns: items whose temperature-sampling p_correct is 0, using the same out-of-fold scores as the full comparison. " + SAMPLE + " " + BOOT + " " + VERD)
    rows = [{"Domain": de, "Comparison": TRK[t], **main_cols(row(t, dk))} for dk, de in D2E.items() for t in ["T05", "T06", "T01"]]
    save("table3_v2", "Table 3. Probe results for the other origins and for all ST vs. all F (format C).", pd.DataFrame(rows),
         "pos/neg = the first/second group of each comparison (e.g. pos = ST-H, neg = F-H). " + SAMPLE + " " + BOOT + " " + VERD)
    rows = []
    for dk, de in D2E.items():
        for t in ["T13", "T16", "T17"]:
            r = row(t, dk); o = {"Domain": de, "Comparison": TRK[t], **main_cols(r)}
            o["Probe − first word [95% CI]"] = (ci(r, "차이 첫 단어 CI 하한", "차이 첫 단어 CI 상한", "차이 첫 단어") + (f" ({BV[r['B 첫 단어']]})" if r.get("B 첫 단어", "") else "")).strip() if r.get("차이 첫 단어", "") != "" else ""
            rows.append(o)
    save("table4_v2", "Table 4. Response-plan confound: DS compared with ST-R, F-R and F-H (format C).", pd.DataFrame(rows),
         "pos = DS, neg = the second group. First word: logistic model on the first word of the greedy response. " + SAMPLE + " " + BOOT + " " + VERD)
    save("tableA1_v2", "Table A1. All 18 comparisons in five domains (format C).", pd.DataFrame([full_cols(r) for t in TRK for dk in D2E for r in [row(t, dk)]]),
         "pos/neg = the first/second group of each comparison. Difference columns show the point estimate, 95% CI and verdict B in parentheses. Label-shuffle and undersampled AUCs are unchanged checks. " + SAMPLE + " " + BOOT + " " + VERD)
    Q = A[A["형식"] == "Q"]
    save("tableA2_v2", "Table A2. Comparisons computed in format Q (question tokens only).", pd.DataFrame([full_cols(r) for r in Q.to_dict("records")]),
         "Format Q uses the hidden state at the question tokens only. pos/neg = the first/second group. " + SAMPLE + " " + BOOT + " " + VERD)
    save("tableA4_v2", "Table A4. Comparisons between origins within the same outcome (format C).", pd.DataFrame([full_cols(row(t, dk)) for t in ["T07", "T08", "T09", "T10", "T11", "T12"] for dk in D2E]),
         "pos/neg = the first/second group. " + SAMPLE + " " + BOOT + " " + VERD)
    rows = []
    for dk, de in D2E.items():
        for b in ["0", "1/15~3/15", "4/15~7/15", "8/15~15/15"]:
            z = brow(dk, b); o = full_cols(z); o = {"Domain": de, "p_correct bin": b.replace("~", "–"), **{k: v for k, v in o.items() if k not in ("Track", "Comparison", "Domain", "Label-shuffle AUC", "Undersampled AUC")}}
            rows.append(o)
    save("tableA5b_v2", "Table A5 (b). ST-R vs. F-R within temperature-sampling p_correct bins (format C).", pd.DataFrame(rows),
         "p_correct bins: number of correct answers among 15 temperature samples (0; 1–3; 4–7; 8–15 of 15). Probe and baseline scores are the out-of-fold scores of the full ST-R vs. F-R comparison restricted to each bin; pos = ST-R, neg = F-R. "
         + SAMPLE + " " + BOOT + " " + VERD)
    M = pd.read_csv("step57c/step57c_auc_method_check.csv", keep_default_na=False); rows = []
    for m in M.to_dict("records"):
        r = row(m["트랙"], m["도메인"])
        rows.append({"Track": m["트랙"], "Comparison": TRK[m["트랙"]], "Domain": D2E[m["도메인"]], "Sample rule": RULE[r["표본 규칙"]], "n (pos/neg)": m["n 양/음"],
                     "Probe AUC M1": f3(m["프로브 방식1"]), "Probe AUC M2": f3(m["프로브 방식2"]), "Best baseline M2": L.base_en(m["최고 기준선 방식2"]), "Probe − best M2": f3(m["프로브−최고 방식2"]),
                     "A (M1 CI)": AV[r.get("판정 A", "")], "B (M1 paired CI)": bsum(r.get("B-종합", ""))})
    save("tableA7_v2", "Table A7. Sensitivity of AUC computation: method 1 (mean of per-repeat AUCs) vs. method 2.", pd.DataFrame(rows),
         "M1, method 1 used in the main tables; M2, method 2 (AUC of out-of-fold scores pooled over repeats). Verdicts A and B use the method-1 bootstrap CIs; no CI or paired difference CI was computed for method-2 AUCs. "
         + SAMPLE + " " + VERD)
    # 모든 표를 한 파일로
    d = L.new_doc(); first = True
    for o in OUTS:
        L.add_table(d, o["caption"], o["df"], o["footnote"], o["landscape"], first=first); first = False
    d.save("step64/all_tables_v2.docx")


def fig3():
    plt, fam = L.mpl()
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    W = pd.read_csv("step57/step57_layerwise_all.csv"); C = A[(A["형식"] == "C") & (A["p_correct 구간"] == "")]
    LINES = [("T04", "ST-R vs F-R (main)", "-", 2.0, "#08519C"), ("T01", "ST vs F (all)", "-", 0.9, "#555555"), ("T16", "DS vs F-R (response-plan confound)", "--", 1.0, "#E6550D")]
    rows = []; fig, axs = plt.subplots(2, 3, figsize=(18.5 * L.CM, 18.5 * L.CM * 0.62), sharey=True); axs = axs.ravel()
    for k, (dk, de) in enumerate(D2E.items()):
        ax = axs[k]; ax.axhline(0.5, color="grey", ls=":", lw=0.8); notes = []
        for t, nm, ls, lw, c in LINES:
            r = C[(C["트랙"] == t) & (C["도메인"] == dk)].iloc[0]; rule = r["표본 규칙"]
            x = W[(W["도메인"] == dk) & (W["트랙"] == t) & (W["형식"] == "C")].sort_values("층")
            for _, q in x.iterrows():
                rows.append({"domain": de, "track": t, "comparison": nm.split(" (")[0], "layer": int(q["층"]), "mean_auc": q["평균 AUC"], "sd": q["표준편차"], "representative": bool(q["대표층"]),
                             "sample_rule": RULE[rule], "drawn": "no" if rule == "표본부족" else ("light" if rule == "AUC만 보고" else "yes")})
            if rule == "표본부족" or not len(x):
                notes.append(nm.split(" (")[0]); continue
            a = 0.35 if rule == "AUC만 보고" else 1.0
            m, s = x["평균 AUC"].to_numpy(), x["표준편차"].to_numpy(); ly = x["층"].to_numpy()
            ax.fill_between(ly, m - s, m + s, color=c, alpha=0.2 * a, lw=0); ax.plot(ly, m, ls=ls, lw=lw, color=c, alpha=a)
            rp = x[x["대표층"]]
            if len(rp): ax.plot(rp["층"], rp["평균 AUC"], marker="*", color=c, ms=8, mec="black", mew=0.4, ls="", alpha=a)
        if notes: ax.text(0.03, 0.04, "not drawn (minority n < 10): " + "; ".join(notes), transform=ax.transAxes, fontsize=6.5, va="bottom")
        ax.set_xlim(1, 32); ax.set_ylim(0.4, 1.02); ax.set_xticks([1, 8, 16, 24, 32]); ax.set_title(f"({'abcde'[k]}) {de}", loc="left")
        if k % 3 == 0: ax.set_ylabel("AUC")
        if k >= 2: ax.set_xlabel("Layer")
    axs[5].axis("off")
    h = [Line2D([], [], color=c, ls=ls, lw=lw, label=nm) for _, nm, ls, lw, c in LINES] + [Line2D([], [], color="#08519C", lw=2.0, alpha=0.35, label="lighter: fewer than 30 answer entities"),
         Line2D([], [], marker="*", color="black", ls="", ms=8, label="representative layer (nested CV)"), Line2D([], [], color="grey", ls=":", label="AUC = 0.5"), Patch(color="#08519C", alpha=0.2, label="± 1 SD over repeats")]
    axs[5].legend(handles=h, loc="center", frameon=False, fontsize=7.2)
    fig.tight_layout(); fig.savefig("step64/fig3_v2.pdf"); fig.savefig("step64/fig3_v2.png", dpi=600); plt.close(fig)
    pd.DataFrame(rows).to_csv("step64/fig3_v2_data.csv", index=False)


if __name__ == "__main__":
    L.template_docx(); tables(); fig3(); print("ok", len(OUTS))
