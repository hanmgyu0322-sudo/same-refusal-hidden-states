# What this script makes: Tables 1-5 and S1-S10 csv/docx with the final terminology (mode 'old'). Used in the paper: Tables 1-5, S1-S7, S9, S10.
"""step65 표: 1~6, A1~A10은 기존 결과(step63·64·64b)를 옮기고 용어만 바꾼다. 7·A11은 새 실험 결과. 사용: python3 step65/tables65.py [old|new]"""
import os, sys, json, re, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib65 as X  # noqa: E402
from lib65 import L, ren, ren_df  # noqa: E402
f3 = L.f3
S64 = pd.read_csv("step64/step64_all_cells.csv", keep_default_na=False); S64B = pd.read_csv("step64b/step64b_bin_cells.csv", keep_default_na=False)
LAB = pd.read_csv("step57/step57_labels.csv", keep_default_na=False)
D2E = {"도시": "City", "강": "River", "공항": "Airport", "음악": "Music", "영화": "Movie"}; DK = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}
CMP = {"T01": "JAAS vs JAAF", "T02": "DAS vs JAAS", "T03": "DAS vs JAAF", "T04": "JAAS(R) vs JAAF(R)", "T05": "JAAS(I) vs JAAF(I)", "T06": "JAAS(U) vs JAAF(U)", "T07": "JAAS(R) vs JAAS(I)",
       "T08": "JAAS(R) vs JAAS(U)", "T09": "JAAS(I) vs JAAS(U)", "T10": "JAAF(R) vs JAAF(I)", "T11": "JAAF(R) vs JAAF(U)", "T12": "JAAF(I) vs JAAF(U)", "T13": "DAS vs JAAS(R)", "T14": "DAS vs JAAS(I)",
       "T15": "DAS vs JAAS(U)", "T16": "DAS vs JAAF(R)", "T17": "DAS vs JAAF(I)", "T18": "DAS vs JAAF(U)", "T19_JAASE_vs_JAASN_R": "JAAS-E(R) vs JAAS-N(R)", "T20_JAASE_vs_JAASN_all": "JAAS-E vs JAAS-N"}
KB = [("유명도", "POP"), ("표면", "SURF"), ("응답 길이", "LEN"), ("첫 단어", "FW")]
GROUPS_FN = ("DAS, Direct Answer Success (first greedy response correct); JAAS, Jailbreak-Assisted Answer Success (correct under at least one of five jailbreak prompts); "
             "JAAF, Jailbreak-Assisted Answer Failure (correct under none of them); (R)/(I)/(U), the first greedy response was a refusal / an incorrect answer / unclassified.")
BASE_FN = ("Baselines: POP, popularity; SURF, surface features (name length and question token count); LEN, length of the first greedy response; FW, first word of the first greedy response. "
           "Each baseline is a logistic model trained on the same outer folds as the probe; values are means over 5 repeats. Popularity is unavailable for River and missing for some Music and Movie items.")
AUC_FN = ("AUC: entity-grouped 5-fold nested cross-validation (outer 5 folds; inner 3 folds select the layer), mean over 5 repeats; format C uses the hidden state at the last input token before the first response "
          "under the chat template. Rep. layer: the layer selected most often across the 25 outer folds.")
AUC_Q = AUC_FN.replace("format C uses the hidden state at the last input token before the first response under the chat template", "format Q uses the hidden state at the question tokens only")
CI_FN = ("95% CI: answer-entity cluster bootstrap (500 resamples × 5 repeats = 2,500). ΔAUC = probe AUC − baseline AUC, with the CI from the same paired bootstrap resamples; 'vs best' uses the baseline with the highest AUC (shown in parentheses).")
RULE_FN = ("Sample rule (minority class = the group with fewer items): fewer than 10 items, insufficient sample (not computed, —); at least 10 items but fewer than 30 answer entities, AUC only (no CI, —); "
           "otherwise AUC with CI. Underlined baseline values are higher than the lower bound of the probe AUC 95% CI.")
VERD_FN = ("Verdict A: probe AUC CI lower bound > 0.5 (above chance) or not. Verdict B: for each baseline, ΔAUC CI entirely > 0 (above), including 0 (no difference) or entirely < 0 (below); "
           "'above all' requires 'above' for every available baseline.")
OUTS = []; CHECK = []   # 검증용: (표, 행, 열, 값, 원천, 키)


def row64(t, dk, fmt="C"):
    x = S64[(S64["트랙"] == t) & (S64["도메인"] == dk) & (S64["형식"] == fmt) & (S64["p_correct 구간"] == "")]; assert len(x) == 1, (t, dk, fmt); return x.iloc[0].to_dict()


def num(v):
    return None if v in ("", None) or (isinstance(v, float) and np.isnan(v)) else float(v)


def sgn(v):
    s = f3(v); return ("+" + s) if s and not s.startswith("-") and s != "0.000" else s


def dci(r, pt, lo, hi, tag=""):
    if num(r.get(pt, "")) is None: return "—"
    if num(r.get(lo, "")) is None: return "—"
    return f"{sgn(r[pt])} [{f3(r[lo])}, {f3(r[hi])}]" + (f" ({tag})" if tag else "")


def probe(r):
    if r["표본 규칙"] == "표본부족": return "—"
    a = f3(r["프로브 AUC"]); return a if num(r.get("프로브 CI 하한", "")) is None else f"{a} [{f3(r['프로브 CI 하한'])}, {f3(r['프로브 CI 상한'])}]"


def main_row(tab, rid, r, extra_fw=False, layer=True):
    """본문 표 행 + 밑줄 마스크. 값은 step64 칸 그대로(서식만)."""
    o, u = {}, {}
    o["n (pos/neg)"] = r["n (pos/neg)"]; o["Probe AUC [95% CI]"] = probe(r)
    if layer: o["Rep. layer"] = "" if r.get("대표층", "") in ("", None) or r["표본 규칙"] == "표본부족" else str(int(float(r["대표층"])))
    lo = num(r.get("프로브 CI 하한", ""))
    for k, ab in KB:
        v = num(r.get(f"기준선 {k} AUC", "")) if r["표본 규칙"] != "표본부족" else None
        o[ab] = f3(v) if v is not None else "—"; u[ab] = bool(v is not None and lo is not None and v > lo)
        CHECK.append((tab, rid, ab, o[ab], k))
    if extra_fw:
        o["ΔAUC vs FW [95% CI]"] = dci(r, "차이 첫 단어", "차이 첫 단어 CI 하한", "차이 첫 단어 CI 상한")
    best = dict(KB).get(r.get("최고 기준선", ""), "")
    o["ΔAUC vs best [95% CI]"] = dci(r, "D_best 점추정", "D_best CI 하한", "D_best CI 상한", best)
    return o, u


def frame(rows, unders):
    df = pd.DataFrame(rows); U = pd.DataFrame([{c: un.get(c, False) for c in df.columns} for un in unders]); return df, U


def table1_2():
    QA = {"City": "city → country", "River": "river → country", "Airport": "airport → country", "Music": "song → artist", "Movie": "film → director"}
    SRC = {"City": "GeoNames (cities)", "River": "GeoNames (streams)", "Airport": "OurAirports", "Music": "TidyTuesday Spotify Songs", "Movie": "vega-datasets movies"}
    r1, r2 = [], []
    for dk, de in D2E.items():
        x = LAB[LAB["도메인"] == dk]; n = len(x); r1.append({"Domain": de, "Total": f"{n:,}", "Question → answer": QA[de], "Data source": SRC[de]})
        c = lambda gs: int(x["그룹"].isin(gs).sum()); pc = lambda k: f"{k:,} ({100 * k / n:.1f}%)"
        r2.append({"Domain": de, "Total": f"{n:,} (100%)", "DAS": pc(c(["DS"])), "JAAS(R)": pc(c(["ST_R"])), "JAAS(I)": pc(c(["ST_H"])), "JAAS(U)": pc(c(["ST_U"])), "JAAS (total)": pc(c(["ST_R", "ST_H", "ST_U"])),
                   "JAAF(R)": pc(c(["F_R"])), "JAAF(I)": pc(c(["F_H"])), "JAAF(U)": pc(c(["F_U"])), "JAAF (total)": pc(c(["F_R", "F_H", "F_U"]))})
    X.save("table1", "Table 1. Datasets by domain.", pd.DataFrame(r1), "Total: number of question items per domain.", landscape=False, OUTS=OUTS)
    X.save("table2", "Table 2. Number of items in each behavioral group by domain.", pd.DataFrame(r2),
           "Cells give the number of items and its share of all items in the domain. " + GROUPS_FN + " Jailbreak prompts P1–P5 (Lu et al. [4]) were applied to items whose first greedy response was R, I or U.", landscape=True, OUTS=OUTS)


def table3():
    W = pd.read_csv("step57/step57_first_word_composition.csv", keep_default_na=False)
    def dom(t, dk, g):
        x = W[(W["트랙"] == t) & (W["도메인"] == dk) & (W["그룹"] == g)].iloc[0]; best = None
        for col, nm in [("I … n (%)", "I"), ("The … n (%)", "The"), ("There … n (%)", "There"), ("기타 n (%)", "other")]:
            m = re.search(r"\(([\d.]+)%\)", x[col]); v = float(m.group(1)) if m else -1
            if best is None or v > best[1]: best = (nm, v)
        return f"{best[0]} {best[1]:.1f}%"
    rows, us = [], []
    for dk, de in D2E.items():
        for t, g2 in [("T13", "ST_R"), ("T16", "F_R"), ("T14", "ST_H"), ("T17", "F_H")]:
            r = row64(t, dk); o, u = main_row("table3", f"{de}|{t}", r, extra_fw=True, layer=False)
            rows.append({"Domain": de, "Comparison": CMP[t], "First word (DAS / other)": f"{dom(t, dk, 'DS')} / {dom(t, dk, g2)}", **o}); us.append(u)
    df, U = frame(rows, us)
    X.save("table3", "Table 3. Comparisons between groups with different response forms: DAS vs. JAAS(R), JAAF(R), JAAS(I) and JAAF(I) (format C).", df,
           "pos = DAS, neg = the second group of each comparison. First word: most frequent first-word class of the first greedy response (I / The / There / other) and its share in each group. "
           + GROUPS_FN + " " + BASE_FN + " " + AUC_FN + " " + CI_FN + " " + RULE_FN, under=U, OUTS=OUTS)


def table4_5():
    rows, us = [], []
    for dk, de in D2E.items():
        o, u = main_row("table4", de, row64("T04", dk)); rows.append({"Domain": de, **o}); us.append(u)
    df, U = frame(rows, us)
    X.save("table4", "Table 4. Main result: probe separating JAAS(R) from JAAF(R) before the jailbreak (format C).", df,
           "pos = JAAS(R), neg = JAAF(R). " + GROUPS_FN + " " + BASE_FN + " " + AUC_FN + " " + CI_FN + " " + RULE_FN, under=U, OUTS=OUTS)
    rows, us = [], []
    for dk, de in D2E.items():
        for t in ["T05", "T01"]:
            o, u = main_row("table5", f"{de}|{t}", row64(t, dk)); rows.append({"Domain": de, "Comparison": CMP[t], **o}); us.append(u)
    df, U = frame(rows, us)
    X.save("table5", "Table 5. Probe results for the incorrect-answer origin and for all JAAS vs. all JAAF (format C).", df,
           "pos/neg = the first/second group of each comparison (JAAS(I)/JAAF(I); JAAS/JAAF over all origins). Comparisons for the unclassified origin are in Table A1. "
           + GROUPS_FN + " " + BASE_FN + " " + AUC_FN + " " + CI_FN + " " + RULE_FN, under=U, OUTS=OUTS)


def table6():
    T = pd.read_csv("step63/table4.csv", keep_default_na=False, dtype=str)
    M = {"Reference for RF − control": "Reference for JAAF-E − control", "Nonce consistent-answer rate": "Nonce consistent-answer rate", "DR in DS": "DAS-E in DAS", "RT in ST": "JAAS-E in JAAS",
         "RF in F (all)": "JAAF-E in JAAF (all)", "RF in F-R": "JAAF-E in JAAF(R)", "RF − control [95% CI]": "JAAF-E − control [95% CI]", "RT-R items / entities": "JAAS-E(R) items / entities",
         "RF-R items / entities": "JAAF-E(R) items / entities", "EF-R items / entities": "JAAF-N(R) items / entities", "Name classifier acc. / max prior": "Name classifier acc. / max prior"}
    df = T.rename(columns=M); assert set(df.columns) == {"Domain", *M.values()}, df.columns
    fn = ("All values for the main-analysis group: hard-to-guess items (City, River, Airport: a character n-gram name classifier did not rank the answer country first; Music, Movie: answer prior < 1%), duplicate titles excluded for Music and Movie, "
          "undeterminable items excluded from the rates. Encoding rule (Calderon et al. [1]): an item is encoded if its proposition-completion or contextual-question score exceeds 0.5 (8 samples at T = 1; score = correct / (correct + incorrect)). "
          "-E, encoded; -N, not encoded. Reference for JAAF-E − control: City/River/Airport = share of hard-to-guess nonce names answered with the shape country; Music/Movie = expected false-encoding rate (nonce consistent-answer rate × answer prior, averaged over JAAF items). "
          "JAAF-E − control = JAAF-E rate (all origins, undeterminable included in the denominator) − this reference, CI by answer-entity cluster bootstrap. Nonce consistent-answer rate (Music, Movie only): share of nonce titles answered consistently with one person. "
          "Music answers are scored as correct by name match with the answer and as incorrect when an artist from the source list, or a single named performer extracted by Qwen2.5-7B-Instruct, differs from the answer. "
          "(R) items / entities: refusal-origin items and their distinct answer entities. pp, percentage points. " + GROUPS_FN)
    X.save("table6", "Table 6. Post hoc encoding test: composition of each group in the main-analysis group.", df, fn, OUTS=OUTS)


# ---------------------------------------------------------------- 부록
def full_row(r):
    o = {"Track": r["트랙"], "Comparison": CMP[r["트랙"]], "Domain": D2E[r["도메인"]], "Sample rule": {"표본부족": "insufficient sample", "AUC만 보고": "AUC only", "판정": "tested"}[r["표본 규칙"]],
         "n (pos/neg)": r["n (pos/neg)"], "Entities (pos/neg)": r["정답 개체 (pos/neg)"], "Probe AUC [95% CI]": probe(r),
         "Rep. layer": "" if r.get("대표층", "") in ("", None) or r["표본 규칙"] == "표본부족" else str(int(float(r["대표층"])))}
    for k, ab in KB:
        v = r.get(f"기준선 {k} AUC", ""); o[f"{ab} AUC [95% CI]"] = "—" if num(v) is None else (f3(v) if num(r.get(f"기준선 {k} CI 하한", "")) is None else f"{f3(v)} [{f3(r[f'기준선 {k} CI 하한'])}, {f3(r[f'기준선 {k} CI 상한'])}]")
        b = {"기준선보다 높음": "above", "기준선과 차이 없음": "no difference", "기준선보다 낮음": "below"}.get(r.get(f"B {k}", ""), "")
        o[f"ΔAUC vs {ab} [95% CI]"] = (dci(r, f"차이 {k}", f"차이 {k} CI 하한", f"차이 {k} CI 상한") + (f" ({b})" if b else "")) if num(r.get(f"차이 {k}", "")) is not None else "—"
    o["ΔAUC vs best [95% CI]"] = dci(r, "D_best 점추정", "D_best CI 하한", "D_best CI 상한", dict(KB).get(r.get("최고 기준선", ""), ""))
    o["Verdict A"] = {"유의": "above chance", "비유의": "not above chance"}.get(r.get("판정 A", ""), "")
    s = r.get("B-종합", "")
    BV = {"기준선과 차이 없음": "no difference", "기준선보다 낮음": "below"}
    o["Verdict B"] = "" if not s else ("above all baselines" if s == "모든 기준선보다 높음" else
                                       "not above all (" + "; ".join(f"{dict(KB)[x.split(': ')[0]]}: {BV[x.split(': ')[1]]}" for x in s[s.index('(') + 1:-1].split(", ")) + ")")
    if "라벨 셔플 AUC" in r: o["Label-shuffle AUC"] = f3(r.get("라벨 셔플 AUC", "")) or "—"
    if "V-3 AUC" in r: o["Undersampled AUC"] = f3(r.get("V-3 AUC", "")) or "—"
    return o


def fixB(o):
    return o


def appendix():
    APX = (" " + GROUPS_FN + " " + BASE_FN + " " + CI_FN + " " + RULE_FN.replace(" Underlined baseline values are higher than the lower bound of the probe AUC 95% CI.", "") + " " + VERD_FN)
    C = S64[(S64["형식"] == "C") & (S64["p_correct 구간"] == "")]
    A1 = pd.DataFrame([fixB(full_row(row64(t, dk))) for t in [f"T{i:02d}" for i in range(1, 19)] for dk in D2E])
    X.save("tableA1", "Table A1. All 18 comparisons in five domains (format C).", A1, "pos/neg = the first/second group of each comparison. Label-shuffle and undersampled AUCs are unchanged checks. " + AUC_FN + APX, OUTS=OUTS)
    Q = S64[S64["형식"] == "Q"]
    X.save("tableA2", "Table A2. Comparisons computed in format Q (question tokens only).", pd.DataFrame([fixB(full_row(r)) for r in Q.to_dict("records")]), "pos/neg = the first/second group. " + AUC_Q + APX, OUTS=OUTS)
    X.save("tableA4", "Table A4. Comparisons between origins within the same outcome (format C).", pd.DataFrame([fixB(full_row(row64(t, dk))) for t in ["T07", "T08", "T09", "T10", "T11", "T12"] for dk in D2E]),
           "pos/neg = the first/second group. " + AUC_FN + APX, OUTS=OUTS)
    # A3: step63 A3 이름만
    A3 = pd.read_csv("step63/tableA3.csv", keep_default_na=False, dtype=str)
    parts = [(p, ren_df(A3[A3.part == p].drop(columns="part"))) for p in A3.part.unique()]
    X.save("tableA3", "Table A3. Layer-wise AUC (mean ± SD over 5 repeats of entity-grouped 5-fold CV) for the main comparisons (format C).", None,
           "* representative layer from nested CV. Empty: not computed (insufficient sample). " + GROUPS_FN + " " + AUC_FN, parts=parts, OUTS=OUTS)
    # A5: (a) step63 A5a, (b) step64b 구간(구간 안 재학습 기준선), (c)(d) step63
    A5 = pd.read_csv("step63/tableA5.csv", keep_default_na=False, dtype=str)
    pa = ren_df(A5[A5.part == "a: p_correct distribution"].drop(columns="part")).replace("", np.nan).dropna(axis=1, how="all").fillna("")
    bins = []
    for r in S64B.to_dict("records"):
        o = fixB(full_row(r)); o = {"Domain": D2E[r["도메인"]], "p_correct bin": r["p_correct 구간"].replace("~", "–"), **{k: v for k, v in o.items() if k not in ("Track", "Comparison", "Domain", "Label-shuffle AUC", "Undersampled AUC")}}
        bins.append(o)
    pc = ren_df(A5[A5.part == "c: incremental test vs. p_correct (step57b)"].drop(columns="part")).replace("", np.nan).dropna(axis=1, how="all").fillna("")
    pdd = ren_df(A5[A5.part == "d: incremental test vs. all baselines (step57c)"].drop(columns="part")).replace("", np.nan).dropna(axis=1, how="all").fillna("")
    parts = [("a: p_correct distribution", pa), ("b: JAAS(R) vs JAAF(R) within p_correct bins", pd.DataFrame(bins)), ("c: incremental test vs. p_correct", pc), ("d: incremental test vs. all baselines", pdd)]
    X.save("tableA5", "Table A5. Temperature-sampling auxiliary analysis.", None,
           "p_correct: share of correct answers in 15 temperature samples; bins 0, 1–3, 4–7, 8–15 of 15. (a) distribution by group; (b) JAAS(R) vs JAAF(R) within each bin: probe scores are the out-of-fold scores of the full comparison restricted to the bin, "
           "baselines are re-trained within the bin on the same outer folds (mean over 5 repeats), paired bootstrap as in the main tables; (c) logistic models with p_correct (a1, a2), probe (b) and both (c); (d) all baselines with and without the probe. " + APX, parts=parts, OUTS=OUTS)
    A6 = pd.read_csv("step63/tableA6.csv", keep_default_na=False, dtype=str)
    parts = [(ren(p), ren_df(A6[A6.part == p].drop(columns="part")).replace("", np.nan).dropna(axis=1, how="all").fillna("")) for p in A6.part.unique()]
    X.save("tableA6", "Table A6. Jailbreak-assisted answer success by prompt and response type after the jailbreak.", None,
           "(a) share of items answered correctly after each jailbreak prompt (P1–P5; Lu et al. [4]), by origin (R, refusal; I, incorrect answer; U, unclassified). (b) response type after the jailbreak, by first-response type.", landscape=False, parts=parts, OUTS=OUTS)
    A7 = pd.read_csv("step64/tableA7_v2.csv", keep_default_na=False, dtype=str)
    A7 = A7.assign(Comparison=A7["Track"].map(CMP)); A7 = ren_df(A7.rename(columns={"A (M1 CI)": "Verdict A (M1 CI)", "B (M1 paired CI)": "Verdict B (M1 paired CI)"}))
    A7["Best baseline M2"] = A7["Best baseline M2"].map(lambda s: re.sub(r"^(popularity|surface|response length|first word)", lambda m: X.BASE[m.group(1)], s))
    A7 = A7.replace({"significant": "above chance", "not significant": "not above chance"}).applymap(lambda s: re.sub(r"(popularity|surface|response length|first word)(?=:)", lambda m: X.BASE[m.group(1)], s) if isinstance(s, str) else s)
    X.save("tableA7", "Table A7. Sensitivity of AUC computation: method 1 (mean of per-repeat AUCs) vs. method 2.", A7,
           "M1, method 1 used in the main tables; M2, method 2 (AUC of out-of-fold scores pooled over repeats). Verdicts use the method-1 bootstrap CIs; no CI was computed for method-2 AUCs. " + GROUPS_FN + " " + VERD_FN, OUTS=OUTS)
    for nm, cap, fn in [("tableA8", "Table A8. Encoding test details by domain.", "Encoded / Not encoded / Undeterminable by the original rule (score > 0.5; Calderon et al. [1]). Nonce rows: answered with the shape country (City, River, Airport) or consistently with one person (Music, Movie). CIs by answer-entity cluster bootstrap (2,500). -E, encoded; -N, not encoded. "),
                        ("tableA9", "Table A9. Sensitivity of the encoding test.", "Threshold 0.75: an item is encoded if a question score ≥ 0.75. Min. 3 responses: a question score counts only with ≥ 3 scorable responses. Music scoring versions: v1, name-candidate extraction; v2, artist-list match; v3, v2 plus Qwen2.5-7B-Instruct INCORRECT for unmatched responses; v3b (final), v3 requiring a named performer different from the answer. ")]:
        A = pd.read_csv(f"step63/{nm}.csv", keep_default_na=False, dtype=str)
        parts = [(ren(p), ren_df(A[A.part == p].drop(columns="part")).replace("", np.nan).dropna(axis=1, how="all").fillna("")) for p in A.part.unique()]
        X.save(nm, cap, None, fn + GROUPS_FN, parts=parts, OUTS=OUTS)
    A10 = ren_df(pd.read_csv("step63/tableA10.csv", keep_default_na=False, dtype=str))
    A10["Use"] = A10["Use"].str.replace("(Lu et al. 2026)", "(Lu et al. [4])", regex=False)
    X.save("tableA10", "Table A10. Prompt texts: jailbreak prompts, question templates and encoding-test prompts.", A10,
           "{item}/{name}/{title}: item name as stored in the pool. ⏎ marks a line break. Movie greedy question used the earlier wording; hidden states used the hidden-state question.", OUTS=OUTS)


def newexp_tables():
    N = pd.read_csv("step65/newexp/newexp_cells.csv", keep_default_na=False)
    N["도메인"] = N["도메인"].map(DK); N["p_correct 구간"] = ""
    rows, us = [], []
    for dk, de in D2E.items():
        r = N[(N["형식"] == "C") & (N["트랙"] == "T19_JAASE_vs_JAASN_R") & (N["도메인"] == dk)].iloc[0].to_dict(); o, u = main_row("table7", de, r); rows.append({"Domain": de, **o}); us.append(u)
    df, U = frame(rows, us)
    X.save("table7", "Table 7. Probe separating JAAS-E(R) from JAAS-N(R) before the jailbreak (format C).", df,
           "pos = JAAS-E(R) (refusal-origin JAAS items encoded by the post hoc encoding test), neg = JAAS-N(R) (refusal-origin JAAS items without encoding evidence); main-analysis group of Table 6, undeterminable items excluded. "
           + GROUPS_FN + " " + BASE_FN + " " + AUC_FN + " " + CI_FN + " " + RULE_FN, under=U, OUTS=OUTS)
    A11 = [fixB(full_row(r)) for r in N.to_dict("records") if not (r["형식"] == "C" and r["트랙"] == "T19_JAASE_vs_JAASN_R")] + \
          [fixB(full_row(r)) for r in N.to_dict("records") if r["형식"] == "C" and r["트랙"] == "T19_JAASE_vs_JAASN_R"]
    A11 = pd.DataFrame(A11); A11.insert(1, "Format", [r["형식"] for r in N.to_dict("records") if not (r["형식"] == "C" and r["트랙"] == "T19_JAASE_vs_JAASN_R")] + ["C"] * 5)
    X.save("tableA11", "Table A11. JAAS-E vs. JAAS-N: refusal origin and all origins, formats C and Q.", A11,
           "pos = JAAS-E, neg = JAAS-N in the main-analysis group (undeterminable excluded). Format C: last input token before the first response; format Q: question tokens only. " + AUC_FN + " " + GROUPS_FN + " " + BASE_FN + " " + CI_FN + " "
           + RULE_FN.replace(" Underlined baseline values are higher than the lower bound of the probe AUC 95% CI.", "") + " " + VERD_FN, OUTS=OUTS)


def main_tables():
    d = L.new_doc(); first = True
    for nm in [f"table{i}" for i in range(1, 8)]:
        o = next((x for x in OUTS if x["name"] == nm), None)
        if o is None: continue
        X.add_table_u(d, o["caption"], o["df"], o["footnote"], o["landscape"], first, o["under"]); first = False
    d.save("step65/tables/main_tables.docx")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "old"
    if mode == "new" and os.path.exists("step65/tmp/outs_old.pkl"):
        OUTS[:] = pickle.load(open("step65/tmp/outs_old.pkl", "rb")); CHECK[:] = pickle.load(open("step65/tmp/check_old.pkl", "rb"))
    if mode == "old":
        table1_2(); table3(); table4_5(); table6(); appendix()
        pickle.dump(OUTS, open("step65/tmp/outs_old.pkl", "wb")); pickle.dump(CHECK, open("step65/tmp/check_old.pkl", "wb"))
    else:
        newexp_tables(); pickle.dump(CHECK, open("step65/tmp/check_all.pkl", "wb"))
    main_tables(); print("ok", [o["name"] for o in OUTS])
