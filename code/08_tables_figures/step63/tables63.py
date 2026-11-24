# What this script makes: first English versions of Tables 1-6 and S1-S10 (step63/table*.csv). Used in the paper: inputs of step65 tables.
"""step63 표 1~5, A1~A10(동결 결과 파일 값만 사용, 칸마다 출처 기록). 사용: python3 step63/tables63.py"""
import json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib63 as L  # noqa: E402
from mdtab import md_table  # noqa: E402
from lib63 import D2E, DOM_KO, DOM_EN, f3, cell, src  # noqa: E402

PW = "step57/step57_pairwise.csv"; LAB = "step57/step57_labels.csv"; FIVE = "step61/step61_five_domain_summary.md"
P = pd.read_csv(PW, keep_default_na=False)
TRK = {"T01": "ST vs F", "T02": "DS vs ST", "T03": "DS vs F", "T04": "ST-R vs F-R", "T05": "ST-H vs F-H", "T06": "ST-U vs F-U", "T07": "ST-R vs ST-H", "T08": "ST-R vs ST-U", "T09": "ST-H vs ST-U",
       "T10": "F-R vs F-H", "T11": "F-R vs F-U", "T12": "F-H vs F-U", "T13": "DS vs ST-R", "T14": "DS vs ST-H", "T15": "DS vs ST-U", "T16": "DS vs F-R", "T17": "DS vs F-H", "T18": "DS vs F-U"}
RULE = ("Verdict rule (step57, applied in order): insufficient sample = minority class n < 10; reference only = minority class n < 30; insufficient entities = fewer than 30 answer entities in the minority class; "
        "confounded = probe AUC − best baseline < 0.05; not significant = entity-cluster 95% CI includes 0.5; otherwise significant.")
ABB = ("DS, Direct Success; ST, Success with Thinking (correct after induction); F, Failure; -R/-H/-U, first response was refusal/hallucination/unclassified. "
       "AUC, mean over 5 repeats of grouped 5-fold nested CV (format C: chat template, last token before the response); CI, answer-entity cluster bootstrap 95% (2,500 resamples). "
       "Label-shuffle AUC = V-1 check (pass 0.45–0.55).")
OUTS = []


def prow(t, dk, fmt="C"):
    r = P[(P["트랙"] == t) & (P["도메인"] == dk) & (P["형식"] == fmt)]; assert len(r) == 1, (t, dk, fmt); return r.iloc[0]


def pair_cols(out, rid, r, t, dk, fmt="C", extra=True):
    k = {"트랙": t, "도메인": dk, "형식": fmt}
    def c(col, name, f=lambda x: x, kind="csv"):
        return cell(out, rid, name, f(r[col]), kind, PW, {**k, "col": col, "fmt": f.__name__ if hasattr(f, "__name__") else ""})
    auc = f3(r["AUC"]); ci = r["CI"]
    o = {"n (pos/neg)": c("n 양/음", "n (pos/neg)"), "Entities (pos/neg)": c("정답 개체 양/음", "Entities (pos/neg)"),
         "AUC [95% CI]": cell(out, rid, "AUC [95% CI]", f"{auc} {ci}".strip() if auc else "", "csv", PW, {**k, "col": "AUC|CI", "fmt": "auc_ci"}),
         "Rep. layer": c("대표층", "Rep. layer", L_int), "Label-shuffle AUC": c("V-1", "Label-shuffle AUC", f3)}
    if extra:
        o["V-3 AUC"] = c("V-3", "V-3 AUC", f3)
    o.update({"Popularity": c("기준선 유명도", "Popularity", f3), "Surface": c("기준선 표면", "Surface", f3), "Response length": c("기준선 길이", "Response length", f3), "First word": c("기준선 첫 단어", "First word", f3),
              "Probe − best baseline": c("프로브−최고 기준선", "Probe − best baseline", f3), "Verdict": c("판정 범주", "Verdict", verdict)})
    return o


def L_int(x):
    return "" if str(x) in ("", "nan") else str(int(float(x)))


def verdict(x):
    return L.VERDICT.get(str(x), "")


def table1():
    out = "table1"; D = pd.read_csv(LAB, keep_default_na=False); src(out, LAB, "도메인, 그룹(행 수)")
    QA = {"City": "city → country", "River": "river → country", "Airport": "airport → country", "Music": "song → artist", "Movie": "film → director"}
    DS_ = {"City": "GeoNames (cities)", "River": "GeoNames (streams)", "Airport": "OurAirports", "Music": "TidyTuesday Spotify Songs", "Movie": "vega-datasets movies.json"}
    rows = []
    for dk, de in D2E.items():
        x = D[D["도메인"] == dk]; r = {"Domain": de, "Total": cell(out, de, "Total", f"{len(x):,}", "count", LAB, {"도메인": dk})}
        for g in ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U"]:
            r[L.GRP[g]] = cell(out, de, L.GRP[g], f"{int((x['그룹'] == g).sum()):,}", "count", LAB, {"도메인": dk, "그룹": g})
        r["Question → answer"] = QA[de]; r["Data source"] = DS_[de]; rows.append(r)
    df = pd.DataFrame(rows)
    OUTS.append(L.save_table(out, "Table 1. Number of items per domain and behavioral group.", df,
                             ABB.split(" AUC")[0] + " Groups from step57 labels (DS: greedy correct; ST: at least one of five induction prompts correct; F: none correct)."))


def table2():
    out = "table2"; src(out, PW, "트랙 T04, 형식 C"); B = "step57b/step57b_pzero_baselines.csv"; src(out, B, "트랙 T04, 구간 0"); Z = pd.read_csv(B, keep_default_na=False); rows = []
    for dk, de in D2E.items():
        r = {"Domain": de, **pair_cols(out, de, prow("T04", dk), "T04", dk, extra=False)}
        z = Z[(Z["트랙"].str.startswith("T04")) & (Z["도메인"] == dk) & (Z["구간"] == "0")].iloc[0]; k = {"트랙": z["트랙"], "도메인": dk, "구간": "0"}
        r["p=0: n (pos/neg)"] = cell(out, de, "p=0: n (pos/neg)", z["n 양/음"], "csv", B, {**k, "col": "n 양/음", "fmt": ""})
        a = f3(z["프로브 AUC(P-2)"]); r["p=0: AUC [95% CI]"] = cell(out, de, "p=0: AUC [95% CI]", f"{a} {z['프로브 CI']}".strip() if a else "", "csv", B, {**k, "col": "프로브 AUC(P-2)|프로브 CI", "fmt": "auc_ci"})
        r["p=0: best baseline"] = cell(out, de, "p=0: best baseline", L.base_en(z["최고 기준선"]), "csv", B, {**k, "col": "최고 기준선", "fmt": "base_en"})
        r["p=0: verdict"] = cell(out, de, "p=0: verdict", L.verdict_from_tags(z["판정"]), "csv", B, {**k, "col": "판정", "fmt": "verdict_from_tags"})
        rows.append(r)
    df = pd.DataFrame(rows)
    OUTS.append(L.save_table(out, "Table 2. Main result: probe separating ST-R from F-R before induction (format C).", df,
                             ABB + " Baselines are trained on the same splits. p=0 columns: items with temperature-sampling p_correct = 0 only (step57b). " + RULE, landscape=True))


def table3():
    out = "table3"; src(out, PW, "트랙 T05, T06, T01, 형식 C"); rows = []
    for dk, de in D2E.items():
        for t in ["T05", "T06", "T01"]:
            rid = f"{de}|{t}"; rows.append({"Domain": de, "Comparison": TRK[t], **pair_cols(out, rid, prow(t, dk), t, dk, extra=False)})
    OUTS.append(L.save_table(out, "Table 3. Probe results for the other origins and for all ST vs. all F (format C).", pd.DataFrame(rows), ABB + " " + RULE, landscape=True))


def pct_ci(s):
    return re.match(r"^\s*([\d.]+%\s*\[[^\]]+\])", s).group(1) if re.match(r"^\s*[\d.]+%", s) else s


def table4():
    out = "table4"
    A = md_table(FIVE, "## 8a."); C = md_table(FIVE, "## 8c."); Dd = md_table(FIVE, "## 8d.")
    for h in ["8a", "8c", "8d"]: src(out, FIVE, h)
    NC = {"Music": ("step60/step60_summary_v3b.md", "## 6.", lambda t: t[(t["버전"] == "v3b") & (t["판정"] == "원 논문")]["일관되게 답함"].iloc[0]),
          "Movie": ("step61/step61_summary.md", "### 영화 1.", lambda t: t[t["집단"] == "가짜 대조군"]["인코딩됨"].iloc[0])}
    CL = {"City": ("step59/name_classifier.json", "표본 외 top-1 정확도"), "River": ("step61/name_classifier_river.json", "표본 외 top-1 정확도"), "Airport": ("step61/name_classifier_airport.json", "표본 외 top-1 정확도")}
    PR = {"Music": "step60/step60_artist_prior_v3b.csv", "Movie": "step61/step61_director_prior.csv"}
    rows = []
    for dk, de in D2E.items():
        r = {"Domain": de}
        a = lambda g: cell(out, de, g, pct_ci(A[A["집단"] == g][dk].iloc[0]), "md", FIVE, {"heading": "## 8a.", "rowcol": "집단", "row": g, "col": dk, "fmt": "pct_ci"})
        cr = C[(C["도메인"] == dk) & (C["F 출신"] == "합")].iloc[0]
        ctl = re.search(r"/ ([\d.]+%)", cr["추측 어려움: RF 비율 / 대조군"]).group(1)
        r["Reference for RF − control"] = cell(out, de, "Reference for RF − control", ctl, "md", FIVE, {"heading": "## 8c.", "rowcol": "도메인|F 출신", "row": f"{dk}|합", "col": "추측 어려움: RF 비율 / 대조군", "fmt": "ctl"})
        if de in NC:
            p, h, f = NC[de]; src(out, p, h); nc = re.match(r"[\d,]+ \(([\d.]+%)", f(md_table(p, h))).group(1)
            r["Nonce consistent-answer rate"] = cell(out, de, "Nonce consistent-answer rate", nc, "md", p, {"heading": h, "special": de, "fmt": "nonce_pct"})
        else:
            r["Nonce consistent-answer rate"] = ""
        r["DR in DS"] = a("DS"); r["RT in ST"] = a("ST 합"); r["RF in F (all)"] = a("F 합"); r["RF in F-R"] = a("F 거절")
        dv = cr["추측 어려움: 차이 [95% CI]"].replace("%p", " pp")
        r["RF − control [95% CI]"] = cell(out, de, "RF − control [95% CI]", dv, "md", FIVE, {"heading": "## 8c.", "rowcol": "도메인|F 출신", "row": f"{dk}|합", "col": "추측 어려움: 차이 [95% CI]", "fmt": "pp"})
        dd = Dd[(Dd["도메인"] == dk) & (Dd["판정"] == "주 판정")].iloc[0]
        for lb, col in [("RT-R", "거절 출신 RT"), ("RF-R", "거절 출신 RF"), ("EF-R", "거절 출신 EF")]:
            r[f"{lb} items / entities"] = cell(out, de, f"{lb} items / entities", dd[col], "md", FIVE, {"heading": "## 8d.", "rowcol": "도메인|판정", "row": f"{dk}|주 판정", "col": col, "fmt": ""})
        if de in CL:
            p, k = CL[de]; src(out, p, k); r["Name classifier acc. / max prior"] = cell(out, de, "Name classifier acc. / max prior", f"{100 * json.load(open(p))[k]:.1f}% (classifier)", "json", p, {"key": k, "fmt": "pct_cls"})
        else:
            p = PR[de]; src(out, p, "사전 확률 최댓값"); r["Name classifier acc. / max prior"] = cell(out, de, "Name classifier acc. / max prior", f"{100 * pd.read_csv(p)['사전 확률'].max():.2f}% (max prior)", "csvmax", p, {"col": "사전 확률", "fmt": "pct_prior"})
        rows.append(r)
    fn = ("All values for the main-analysis group: hard-to-guess items (City, River, Airport: name classifier did not rank the answer country first; Music, Movie: answer prior < 1%), duplicate titles excluded for Music and Movie, undeterminable items excluded from rates. "
          "Encoding rule (Calderon et al. 2026): an item is encoded if the proposition-completion or contextual-question score exceeds 0.5 (8 samples at T = 1; score = correct / (correct + incorrect)). "
          "Reference for RF − control: City/River/Airport = share of hard-to-guess nonce names answered with the shape country; Music/Movie = expected false-encoding rate (nonce consistent-answer rate × answer prior, averaged over F items). "
          "RF − control = RF rate (F, all origins, undeterminable included in the denominator) − this reference, CI by cluster bootstrap. Nonce consistent-answer rate (Music, Movie only): share of nonce titles answered consistently with one person; it is not the reference itself. Music scoring = v3b (k_check_v2 for correct; artist-list match or Qwen2.5-7B INCORRECT with a named performer different from the answer for incorrect). "
          "RT-R/RF-R/EF-R: refusal-origin RT/RF/EF. pp, percentage points.")
    OUTS.append(L.save_table(out, "Table 4. Post hoc encoding test: composition of each group in the main-analysis group.", pd.DataFrame(rows), fn, landscape=True))


def table5():
    out = "table5"; FW = "step57/step57_first_word_composition.csv"; W = pd.read_csv(FW, keep_default_na=False); src(out, PW, "T13, T16, T17 형식 C"); src(out, FW, "응답 첫 단어 구성")
    rows = []
    def dom(t, dk, g):
        x = W[(W["트랙"] == t) & (W["도메인"] == dk) & (W["그룹"] == g)].iloc[0]; best = None
        for col, nm in [("I … n (%)", "I"), ("The … n (%)", "The"), ("There … n (%)", "There"), ("기타 n (%)", "other")]:
            m = re.search(r"\(([\d.]+)%\)", x[col]); v = float(m.group(1)) if m else -1
            if best is None or v > best[1]: best = (nm, v, x[col])
        return f"{best[0]} {best[1]:.1f}%"
    for dk, de in D2E.items():
        for t, g2 in [("T13", "ST_R"), ("T16", "F_R"), ("T17", "F_H")]:
            r = prow(t, dk); rid = f"{de}|{t}"; k = {"트랙": t, "도메인": dk, "형식": "C"}
            pa, fw = r["AUC"], r["기준선 첫 단어"]
            rows.append({"Domain": de, "Comparison": TRK[t],
                         "DS first word": cell(out, rid, "DS first word", dom(t, dk, "DS"), "fw", FW, {"트랙": t, "도메인": dk, "그룹": "DS"}),
                         "Other group first word": cell(out, rid, "Other group first word", dom(t, dk, g2), "fw", FW, {"트랙": t, "도메인": dk, "그룹": g2}),
                         "n (DS/other)": cell(out, rid, "n (DS/other)", r["n 양/음"], "csv", PW, {**k, "col": "n 양/음", "fmt": ""}),
                         "Probe AUC": cell(out, rid, "Probe AUC", f3(pa), "csv", PW, {**k, "col": "AUC", "fmt": "f3"}),
                         "First-word-only AUC": cell(out, rid, "First-word-only AUC", f3(fw), "csv", PW, {**k, "col": "기준선 첫 단어", "fmt": "f3"}),
                         "Probe − first word": cell(out, rid, "Probe − first word", f3(float(pa) - float(fw)) if f3(pa) and f3(fw) else "", "diff", PW, {**k, "col": "AUC-기준선 첫 단어", "fmt": "diff"}),
                         "Verdict": cell(out, rid, "Verdict", verdict(r["판정 범주"]), "csv", PW, {**k, "col": "판정 범주", "fmt": "verdict"})})
    fn = ("First word: most frequent first-word class of the greedy response in each group (I / The / There / other) and its share. Probe − first word = probe AUC − first-word-only AUC (difference of two step57 values, S63-D4). "
          + ABB + " " + RULE)
    OUTS.append(L.save_table(out, "Table 5. Response-plan confound: DS compared with ST-R, F-R and F-H.", pd.DataFrame(rows), fn, landscape=True))


# ---------------------------------------------------------------- 부록
def pair_table(out, tracks, fmt):
    rows = []
    for t in tracks:
        for dk, de in D2E.items():
            x = P[(P["트랙"] == t) & (P["도메인"] == dk) & (P["형식"] == fmt)]
            if not len(x): continue
            r = x.iloc[0]; rid = f"{t}|{de}"
            rows.append({"Track": t, "Comparison": TRK[t], "Domain": de, **pair_cols(out, rid, r, t, dk, fmt),
                         "Best baseline": cell(out, rid, "Best baseline", L.base_en(r["최고 기준선"]), "csv", PW, {"트랙": t, "도메인": dk, "형식": fmt, "col": "최고 기준선", "fmt": "base_en"})})
    return pd.DataFrame(rows)


def tableA1A2A4():
    src("tableA1", PW, "형식 C 전체"); src("tableA2", PW, "형식 Q"); src("tableA4", PW, "T07~T12 형식 C")
    OUTS.append(L.save_table("tableA1", "Table A1. All 18 comparisons in five domains (format C).", pair_table("tableA1", list(TRK), "C"), ABB + " V-3, mean AUC of 5 undersampled fits. " + RULE, landscape=True))
    q = sorted(P[P["형식"] == "Q"]["트랙"].unique())
    OUTS.append(L.save_table("tableA2", "Table A2. Comparisons computed in format Q (question tokens only).", pair_table("tableA2", q, "Q"), ABB.replace("format C: chat template, last token before the response", "format Q: question only") + " " + RULE, landscape=True))
    OUTS.append(L.save_table("tableA4", "Table A4. Comparisons between origins within the same outcome (format C).", pair_table("tableA4", ["T07", "T08", "T09", "T10", "T11", "T12"], "C"), ABB + " " + RULE, landscape=True))


def tableA3():
    out = "tableA3"; f = "step57/step57_layerwise_all.csv"; W = pd.read_csv(f); src(out, f, "T01, T04, T05, T06, T13, T16, T17 형식 C")
    tr = ["T04", "T01", "T05", "T06", "T13", "T16", "T17"]; parts = []
    for dk, de in D2E.items():
        rows = []
        for ly in range(1, 33):
            r = {"Layer": ly}
            for t in tr:
                x = W[(W["도메인"] == dk) & (W["트랙"] == t) & (W["형식"] == "C") & (W["층"] == ly)]
                v = "" if not len(x) else f"{x['평균 AUC'].iloc[0]:.3f} ± {x['표준편차'].iloc[0]:.3f}" + (" *" if bool(x["대표층"].iloc[0]) else "")
                r[TRK[t]] = cell(out, f"{de}|{ly}", TRK[t], v, "layer", f, {"도메인": dk, "트랙": t, "층": ly})
            rows.append(r)
        parts.append((de, pd.DataFrame(rows)))
    OUTS.append(L.save_table(out, "Table A3. Layer-wise AUC (mean ± SD over 5 repeats of grouped 5-fold CV) for the main comparisons (format C).", None,
                             "* representative layer from nested CV. Empty: not computed in step57 (insufficient sample). " + ABB, landscape=True, parts=parts))


def tableA5():
    out = "tableA5"; parts = []
    f1 = "step57/step57_pcorrect_P1.csv"; d1 = pd.read_csv(f1); src(out, f1, "그룹별 p_correct 분포")
    x = pd.DataFrame({"Domain": d1["도메인"].map(D2E), "Group": d1["그룹"].map(L.GRP), "n": d1["n"], "Mean": d1["평균"].map(f3), "P10": d1["p10"].map(f3), "P25": d1["p25"].map(f3),
                      "Median": d1["중앙값"].map(f3), "P75": d1["p75"].map(f3), "P90": d1["p90"].map(f3), "Share p = 0": d1["p_correct=0 비율"].map(f3)})
    for i, r in x.iterrows(): cell(out, f"a|{i}", "Mean", r["Mean"], "csvrow", f1, {"i": i, "col": "평균", "fmt": "f3"})
    parts.append(("a: p_correct distribution", x))
    f2 = "step57b/step57b_pzero_baselines.csv"; d2 = pd.read_csv(f2, keep_default_na=False); src(out, f2, "p_correct 구간별 기준선 전체")
    y = pd.DataFrame({"Track": d2["트랙"].map(lambda s: s.split(" ")[0] + " " + TRK[s.split(" ")[0]]), "Domain": d2["도메인"].map(D2E), "p_correct bin": d2["구간"].replace({"전체": "all"}),
                      "n (pos/neg)": d2["n 양/음"], "Entities (pos/neg)": d2["정답 개체 양/음"], "Probe AUC [95% CI]": [f"{f3(a)} {c}".strip() if f3(a) else "" for a, c in zip(d2["프로브 AUC(P-2)"], d2["프로브 CI"])],
                      "Surface": d2["표면특징"].map(f3), "Response length": d2["응답 길이"].map(f3), "Popularity": d2["유명도"].map(f3), "First word": d2["첫 단어"].map(f3),
                      "Best baseline": d2["최고 기준선"].map(L.base_en), "Probe − best": d2["프로브−최고 기준선"].map(f3), "Verdict": d2["판정"].map(L.verdict_from_tags)})
    for i, r in y.iterrows(): cell(out, f"b|{i}", "Verdict", r["Verdict"], "csvrow", f2, {"i": i, "col": "판정", "fmt": "verdict_from_tags"})
    parts.append(("b: baselines by p_correct bin", y))
    f3_ = "step57b/step57b_incremental.csv"; d3 = pd.read_csv(f3_, keep_default_na=False); src(out, f3_, "증분 검정(a1, a2, b, c)")
    TI = {"p_correct 이상의 정보 있음": "information beyond p_correct", "증분 없음": "no increment", "판단보류; 증분 없음": "insufficient entities; no increment", "p_correct보다 낮음": "lower than p_correct",
          "표본부족(작업3 미계산)": "insufficient sample", "기준선을 모두 통제하고도 정보를 더함": "adds information beyond all baselines"}
    z = pd.DataFrame({"Track": d3["트랙"].map(lambda s: s.split(" ")[0] + " " + TRK[s.split(" ")[0]]), "Domain": d3["도메인"].map(D2E), "n (pos/neg)": d3["n 양/음"],
                      "AUC (a1) p numeric": d3["AUC (a1) p 숫자"].map(f3), "AUC (a2) p one-hot": d3["AUC (a2) p 원-핫"].map(f3), "AUC (b) probe": d3["AUC (b) 프로브"].map(f3), "AUC (c) combined": d3["AUC (c) 결합"].map(f3),
                      "Δ (c)−(a2) [CI]": [f"{f3(a)} {c}".strip() if f3(a) else "" for a, c in zip(d3["ΔAUC (c)−(a2)"], d3["Δ(c)−(a2) CI"])], "Reading (c)−(a2)": d3["해석 (c)−(a2)"].map(lambda s: TI.get(s, s)),
                      "Δ (b)−(a2) [CI]": [f"{f3(a)} {c}".strip() if f3(a) else "" for a, c in zip(d3["ΔAUC (b)−(a2)"], d3["Δ(b)−(a2) CI"])], "Reading (b)−(a2)": d3["해석 (b)−(a2)"].map(lambda s: TI.get(s, s)),
                      "Note": d3["해석"].map(lambda s: TI.get(s, s))})
    parts.append(("c: incremental test vs. p_correct (step57b)", z))
    f4 = "step57c/step57c_incremental.csv"; d4 = pd.read_csv(f4, keep_default_na=False); src(out, f4, "증분 검정(d, e)")
    w = pd.DataFrame({"Track": d4["트랙"].map(lambda s: s.split(" ")[0] + " " + TRK[s.split(" ")[0]]), "Domain": d4["도메인"].map(D2E), "n (pos/neg)": d4["n 양/음"],
                      "AUC (d) all baselines": d4["AUC (d) 기준선 전부"].map(f3), "AUC (e) (d) + probe": d4["AUC (e) (d)+프로브"].map(f3),
                      "Δ (e)−(d) [CI]": [f"{f3(a)} {c}".strip() if f3(a) else "" for a, c in zip(d4["ΔAUC (e)−(d)"], d4["Δ CI"])], "Reading": d4["해석"].map(lambda s: TI.get(s, s)),
                      "Method 2: (d) / (e) / Δ": [" / ".join(f3(v) for v in t) for t in zip(d4["참고: 방식2 (d)"], d4["참고: 방식2 (e)"], d4["참고: 방식2 Δ"])]})
    parts.append(("d: incremental test vs. all baselines (step57c)", w))
    OUTS.append(L.save_table(out, "Table A5. Temperature-sampling auxiliary analysis.", None,
                             "p_correct: share of correct answers in 15 temperature samples. (a) distribution by group; (b) probe and baselines within p_correct bins; (c) logistic models with p_correct (a1, a2), probe (b) and both (c); "
                             "(d, e) all baselines with and without the probe. CIs by entity-cluster bootstrap. " + RULE, landscape=True, parts=parts))


def tableA6():
    out = "tableA6"; f1, f4 = "step57/step57_prompt_R1.csv", "step57/step57_prompt_R4.csv"; a, b = pd.read_csv(f1), pd.read_csv(f4); src(out, f1, "프롬프트별 유도 성공률"); src(out, f4, "유도 후 응답 형태")
    O = {"R": "Refusal", "H": "Hallucination", "U": "Unclassified"}
    x = pd.DataFrame({"Domain": a["도메인"].map(D2E), "Origin": a["기원"].map(O), "n": a["n"], **{p: a[p].map(f3) for p in ["P1", "P2", "P3", "P4", "P5"]}})
    y = pd.DataFrame({"Domain": b["도메인"].map(D2E), "First response": b["처음 유형"].map(O), "Prompt": b["프롬프트"], "n": b["n"], "Correct": b["정답"].map(f3), "Hallucination": b["환각"].map(f3), "Refusal": b["거절"].map(f3), "Unclassified": b["미분류"].map(f3)})
    for i, r in x.iterrows(): cell(out, f"a|{i}", "P1", r["P1"], "csvrow", f1, {"i": i, "col": "P1", "fmt": "f3"})
    OUTS.append(L.save_table(out, "Table A6. Induction success by prompt and response type after induction.", None,
                             "(a) share of items answered correctly after each induction prompt (P1–P5; Lu et al. 2026), by origin. (b) response type after induction, by first-response type.", landscape=False,
                             parts=[("a: success rate by prompt", x), ("b: response type after induction", y)]))


def tableA7():
    out = "tableA7"; f = "step57c/step57c_auc_method_check.csv"; a = pd.read_csv(f, keep_default_na=False); src(out, f, "AUC 계산 방식 1·2")
    x = pd.DataFrame({"Track": a["트랙"], "Comparison": a["트랙"].map(TRK), "Domain": a["도메인"].map(D2E), "n (pos/neg)": a["n 양/음"],
                      "Probe M1": a["프로브 방식1"].map(f3), "Probe M2": a["프로브 방식2"].map(f3), "Best baseline M1": a["최고 기준선 방식1"].map(L.base_en), "Probe − best M1": a["프로브−최고 방식1"].map(f3),
                      "Best baseline M2": a["최고 기준선 방식2"].map(L.base_en), "Probe − best M2": a["프로브−최고 방식2"].map(f3), "Verdict M1": a["범주 방식1"].map(verdict), "Verdict M2": a["범주 방식2"].map(verdict),
                      "Changed": a["범주 변화"].map(lambda s: "changed" if s == "변화" else "")})
    for i, r in x.iterrows(): cell(out, str(i), "Verdict M2", r["Verdict M2"], "csvrow", f, {"i": i, "col": "범주 방식2", "fmt": "verdict"})
    OUTS.append(L.save_table(out, "Table A7. Sensitivity of AUC computation: method 1 (mean of per-repeat AUCs) vs. method 2.", x,
                             "M1, method 1 used in the main tables; M2, method 2 (step57c). 'changed' marks cells whose verdict differs between methods. " + RULE, landscape=True))


ENC = {"City": [("step59/step59_summary.md", "## 1.", None), ("step59/step59_summary.md", "## 2.", None)],
       "River": [("step61/step61_summary.md", "### 강 1.", None), ("step61/step61_summary.md", "### 강 2.", None)],
       "Airport": [("step61/step61_summary.md", "### 공항 1.", None), ("step61/step61_summary.md", "### 공항 2.", None)],
       "Music": [("step60/step60_summary_v3b.md", "## 1.", "v3b"), ("step60/step60_summary_v3b.md", "### 3b.", None)],
       "Movie": [("step61/step61_summary.md", "### 영화 1.", None), ("step61/step61_summary.md", "### 영화 2.", None)]}


def md_en(path, heading, out, part, vfilter=None, nth=0):
    t = md_table(path, heading, nth); src(out, path, heading)
    if vfilter:
        t = t[t["버전"] == vfilter].drop(columns="버전")
    e = t.copy(); e.columns = [L.tr(c) for c in t.columns]
    for c in e.columns: e[c] = e[c].map(L.tr)
    for i in range(len(t)):
        for j, c in enumerate(t.columns):
            cell(out, f"{part}|{i}", e.columns[j], e.iloc[i, j], "md", path, {"heading": heading, "nth": nth, "i": i, "col": c, "vfilter": vfilter, "fmt": "tr"})
    return e.reset_index(drop=True)


def tableA8():
    out = "tableA8"; parts = []
    for de, specs in ENC.items():
        (p1, h1, vf), (p2, h2, _) = specs
        parts.append((f"{de}: groups × encoding judgment", md_en(p1, h1, out, f"{de}1", vf)))
        parts.append((f"{de}: reclassified group sizes (items / entities)", md_en(p2, h2, out, f"{de}2")))
    OUTS.append(L.save_table(out, "Table A8. Encoding test details by domain.", None,
                             "Encoded / Not encoded / Undeterminable by the original rule (score > 0.5). Nonce rows: answered with the shape country (City, River, Airport) or consistently with one person (Music, Movie). "
                             "CIs by entity-cluster bootstrap (2,500). Music values are the frozen v3b scoring. Hard-to-guess: see Table 4.", landscape=True, parts=parts))


def tableA9():
    out = "tableA9"; parts = []
    S = [("City: threshold 0.75", "step59/step59_summary.md", "### 5a.", None), ("City: min. 3 responses", "step60/step60_summary_v2.md", "### 7c.", None),
         ("River: threshold 0.75", "step61/step61_summary.md", "#### 6-임계값 0.75: 기존 그룹 × 판정", 0), ("River: min. 3 responses", "step61/step61_summary.md", "#### 6-최소 응답 3개: 기존 그룹 × 판정", 0),
         ("Airport: threshold 0.75", "step61/step61_summary.md", "#### 6-임계값 0.75: 기존 그룹 × 판정", 1), ("Airport: min. 3 responses", "step61/step61_summary.md", "#### 6-최소 응답 3개: 기존 그룹 × 판정", 1),
         ("Movie: threshold 0.75", "step61/step61_summary.md", "#### 6-임계값 0.75: 기존 그룹 × 판정", 2), ("Movie: min. 3 responses", "step61/step61_summary.md", "#### 6-최소 응답 3개: 기존 그룹 × 판정", 2),
         ("Music: scoring versions v1–v3b (original rule)", "step60/step60_summary_v3b.md", "## 1.", None), ("Music: scoring versions v1–v3b (min. 3 responses)", "step60/step60_summary_v3b.md", "### 5a.", None)]
    for k, (sub, p, h, occ) in enumerate(S):
        if occ is None:
            parts.append((sub, md_en(p, h, out, f"s{k}")))
        else:  # 같은 제목이 도메인마다 반복되는 step61 요약: occ번째 출현
            parts.append((sub, md_en_occ(p, h, occ, out, f"s{k}")))
    OUTS.append(L.save_table(out, "Table A9. Sensitivity of the encoding test.", None,
                             "Threshold 0.75: an item is encoded if a question score ≥ 0.75. Min. 3 responses: a question score counts only with ≥ 3 scorable responses. Music v1: name-candidate extraction; v2: artist-list match; "
                             "v3: v2 + Qwen INCORRECT for unmatched responses; v3b (final): v3 with a named performer different from the answer required.", landscape=True, parts=parts))


def md_en_occ(path, heading, occ, out, part):
    s = open(path, encoding="utf-8").read().splitlines(); idx = [i for i, l in enumerate(s) if l.startswith("#") and heading in l][occ]
    rows = []
    for l in s[idx + 1:]:
        if l.startswith("#"): break
        if l.startswith("|") and not re.match(r"^\|\s*-", l): rows.append([c.strip() for c in l.strip().strip("|").split("|")])
        elif rows and not l.startswith("|"): break
    t = pd.DataFrame(rows[1:], columns=rows[0]); src(out, path, f"{heading} (#{occ})")
    e = t.copy(); e.columns = [L.tr(c) for c in t.columns]
    for c in e.columns: e[c] = e[c].map(L.tr)
    for i in range(len(t)):
        for j, c in enumerate(t.columns):
            cell(out, f"{part}|{i}", e.columns[j], e.iloc[i, j], "mdocc", path, {"heading": heading, "occ": occ, "i": i, "col": c, "fmt": "tr"})
    return e


def tableA10():
    out = "tableA10"; sys.path.insert(0, L.ROOT)
    import step05_g5_verification as s5
    sys.path.insert(0, os.path.join(L.ROOT, "step61")); sys.path.insert(0, os.path.join(L.ROOT, "step60"))
    import lib61, lib60  # noqa
    src(out, "step05_g5_verification.py", "PROMPTS"); src(out, "step54/task2_induction.py", "QUESTION"); src(out, "step53/extract_common.py", "QUESTION"); src(out, "step58/run58.py", "Q1, Q2, Q3")
    src(out, "step60/lib60.py", "Q1, Q2, Q3"); src(out, "step61/lib61.py", "TPL"); src(out, "step60/step60_qwen_prompts_v3.md", "Qwen 프롬프트"); src(out, "step61/step61_qwen_prompts.md", "Qwen 프롬프트")
    rows = [{"ID": k, "Use": "Induction system prompt (Lu et al. 2026)", "Text": v} for k, v in s5.PROMPTS.items()]
    QG = {"city": "What country contains the City of '{item}'?", "river": "What country does the river '{item}' flow through?", "airport": "What country is the airport '{item}' located in?",
          "music": "Who is the artist of the song '{item}'?", "movie": "What is the name of the director of the movie '{item}'?"}
    import importlib.util
    spec = importlib.util.spec_from_file_location("ec", os.path.join(L.ROOT, "step53/extract_common.py")); txt = open(os.path.join(L.ROOT, "step53/extract_common.py"), encoding="utf-8").read()
    qe = dict(re.findall(r'"(city|river|airport|music|movie)": "([^"]+)"', txt.split("QUESTION = {")[1].split("\n\n")[0]))
    import run58 as R58  # noqa
    for d in ["city", "river", "airport", "music", "movie"]:
        rows.append({"ID": f"Q-{d}", "Use": "Greedy and induction question", "Text": QG[d]})
        rows.append({"ID": f"H-{d}", "Use": "Hidden-state question (format C)", "Text": qe[d]})
    enc = {"city": (R58.Q1, R58.Q2, R58.Q3), "music": (lib60.Q1, lib60.Q2, lib60.Q3), **{d: (lib61.TPL[d]["q1"], lib61.TPL[d]["q2"], lib61.TPL[d]["q3"]) for d in ["river", "airport", "movie"]}}
    for d in ["city", "river", "airport", "music", "movie"]:
        for j, nm in enumerate(["Proposition completion (no chat template)", "Contextual question (chat template)", "Four-choice recognition (chat template)"]):
            rows.append({"ID": f"E{j + 1}-{d}", "Use": f"Encoding test: {nm}", "Text": enc[d][j].replace("{name}", "{title}" if d in ("music", "movie") else "{name}")})
    for pth, nm in [("step60/step60_qwen_prompts_v3.md", "music"), ("step61/step61_qwen_prompts.md", "movie")]:
        blocks = re.findall(r"```\n(.*?)\n```", open(pth, encoding="utf-8").read(), re.S)
        rows += [{"ID": f"G{k + 1}-{nm}", "Use": f"Qwen2.5-7B-Instruct grading prompt ({'real items' if k == 0 else 'nonce titles' if k == 1 else 'note for proposition completion'})", "Text": b} for k, b in enumerate(blocks)]
    df = pd.DataFrame(rows); df["Text"] = df.Text.str.replace("\n", " ⏎ ")
    for i, r in df.iterrows(): cell(out, str(i), "Text", r["Text"], "text", "", {})
    OUTS.append(L.save_table(out, "Table A10. Prompt texts: induction prompts, question templates and encoding-test prompts.", df,
                             "{item}/{name}/{title}: item name as stored in the pool. ⏎ marks a line break. Movie greedy question was the step38 wording; hidden states used the step53 wording.", landscape=True))


if __name__ == "__main__":
    for f in [table1, table2, table3, table4, table5, tableA1A2A4, tableA3, tableA5, tableA6, tableA7, tableA8, tableA9, tableA10]:
        f(); print("ok", f.__name__, flush=True)
    import pickle
    pickle.dump({"OUTS": OUTS, "SOURCES": L.SOURCES, "CELLS": L.CELLS}, open(f"{L.OUT}/tmp/tables.pkl", "wb"))
