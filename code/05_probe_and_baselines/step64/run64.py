# What this script makes: all table cells: sample rule, 5-run AUC means, paired bootstrap CIs, verdicts A/B (step64_all_cells.csv; GPU baselines). Used in the paper: Tables 3-5, S1, S2, S4.
"""step64 전체 칸 계산: 표본 규칙(S64-D2) → AUC 점추정(5회 평균) → 짝지은 클러스터 부트스트랩 CI·차이 CI → 판정 A·B. 결과 step64_all_cells.csv, tmp/cells.pkl."""
import os, sys, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core64 as C  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
OUT = "step64"; os.makedirs(f"{OUT}/tmp", exist_ok=True)
DOMS = ["city", "river", "airport", "music", "movie"]; KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}
TN = C.L.TRACK_NAME
P57 = pd.read_csv("step57/step57_pairwise.csv", keep_default_na=False)
B57 = pd.read_csv("step57b/step57b_pzero_baselines.csv", keep_default_na=False)
TABLES = {"T04": ["표2", "A1"], "T05": ["표3", "A1"], "T01": ["표3", "A1"], "T06": ["표3", "A1"], "T13": ["표4", "A1"], "T16": ["표4", "A1"], "T17": ["표4", "A1"],
          **{t: ["A1", "A4"] for t in ["T07", "T08", "T09", "T10", "T11", "T12"]}}
BINS = [("0", lambda nc: nc == 0), ("1/15~3/15", lambda nc: (nc >= 1) & (nc <= 3)), ("4/15~7/15", lambda nc: (nc >= 4) & (nc <= 7)), ("8/15~15/15", lambda nc: nc >= 8)]
KB = {"popularity": "유명도", "surface": "표면", "length": "응답 길이", "first_word": "첫 단어"}


def minority(y, g):
    npos, nneg = int(y.sum()), int((1 - y).sum()); ep, en = len(set(g[y == 1])), len(set(g[y == 0]))
    if npos != nneg:
        return (npos, ep) if npos < nneg else (nneg, en)
    return (npos, min(ep, en))


def rule(mn, me):
    return "표본부족" if mn < 10 else ("AUC만 보고" if me < 30 else "판정")


def bverdict(lo, hi):
    return "기준선보다 높음" if lo > 0 else ("기준선보다 낮음" if hi < 0 else "기준선과 차이 없음")


def cell(d, t, fmt, j, c, bo, sub=None, bin_name=None):
    r = {"표": ",".join(TABLES.get(t, ["A1"]) if fmt == "C" and bin_name is None else (["A2"] if fmt == "Q" else ["A5b"] + (["표2"] if bin_name == "0" else []))),
         "트랙": t, "비교": TN[t], "도메인": KR[d], "형식": fmt, "p_correct 구간": bin_name or ""}
    old = P57[(P57["트랙"] == t) & (P57["도메인"] == KR[d]) & (P57["형식"] == fmt)].iloc[0]
    if bin_name is None:
        r.update({"기존 판정": old["판정 범주"], "기존 프로브−최고 기준선": old["프로브−최고 기준선"], "라벨 셔플 AUC": old["V-1"], "V-3 AUC": old["V-3"]})
    else:
        ob = B57[(B57["트랙"].str.startswith(t)) & (B57["도메인"] == KR[d]) & (B57["구간"] == bin_name)]
        if len(ob): r.update({"기존 판정": ob["판정"].iloc[0], "기존 프로브−최고 기준선": ob["프로브−최고 기준선"].iloc[0], "기존 구간 프로브 AUC": ob["프로브 AUC(P-2)"].iloc[0],
                              **{f"기존 구간 기준선 {v}": ob[col].iloc[0] for v, col in [("유명도", "유명도"), ("표면", "표면특징"), ("응답 길이", "응답 길이"), ("첫 단어", "첫 단어")]}})
    if c is None:
        r.update({"n (pos/neg)": f"{j['n_pos']}/{j['n_neg']}", "정답 개체 (pos/neg)": f"{j['n_groups_pos']}/{j['n_groups_neg']}", "소수 클래스 n": min(j["n_pos"], j["n_neg"]),
                  "소수 클래스 정답 개체 수": "", "표본 규칙": "표본부족"}); return r
    s = np.ones(len(c["y"]), bool) if sub is None else sub; y, g = c["y"][s], c["g"][s]
    mn, me = minority(y, g); rr = rule(mn, me)
    r.update({"n (pos/neg)": f"{int(y.sum())}/{int((1 - y).sum())}", "정답 개체 (pos/neg)": f"{len(set(g[y == 1]))}/{len(set(g[y == 0]))}", "소수 클래스 n": mn,
              "소수 클래스 정답 개체 수": me, "표본 규칙": rr, "대표층": j["nested"]["representative_layer"]})
    if rr == "표본부족": return r
    pa = C.mean_auc(c["probe"], c["y"], s); r["프로브 AUC"] = pa
    cov = {}; pb = {}
    for k, S in bo.items():
        if S is None: continue
        okk = ~np.isnan(S[0]) & s; cov[k] = okk.sum() / s.sum()
        if okk.sum() == 0 or len(set(c["y"][okk])) < 2: continue
        r[f"기준선 {KB[k]} AUC"] = C.mean_auc(S, c["y"], s)
        pb[k] = C.mean_auc(c["probe"], c["y"], okk) if cov[k] < 1 else pa
        r[f"차이 {KB[k]}"] = pb[k] - r[f"기준선 {KB[k]} AUC"]
        if cov[k] < 1: r[f"유명도 적용 비율"] = cov[k]
    cand = {k: r[f"기준선 {KB[k]} AUC"] for k in pb if not (k == "popularity" and cov.get(k, 0) < 0.5)}
    best = max(cand, key=cand.get) if cand else None; r["최고 기준선"] = KB[best] if best else ""
    if best: r["D_best 점추정"] = r[f"차이 {KB[best]}"]
    if rr != "판정": return r
    sc = {"probe": c["probe"]}
    for k in pb:
        sc[k] = bo[k]
        if cov[k] < 1:
            pc = c["probe"].copy(); pc[:, np.isnan(bo[k][0])] = np.nan; sc[f"probe_{k}"] = pc
    tag = (d, t) if bin_name is None else (d, t, "bin", bin_name)
    v, dropped, oldv = C.boot(c, s, sc, tag)
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    r["프로브 CI 하한"], r["프로브 CI 상한"] = q(v["probe"]); r["버린 부트스트랩 표본 수"] = dropped
    r["판정 A"] = "유의" if r["프로브 CI 하한"] > 0.5 else "비유의"
    if bin_name is None:
        r["step57식 프로브 CI(버린 표본 재추출 없음)"] = json.dumps([round(x, 6) for x in q(oldv)])
    bs = []
    for k in pb:
        r[f"기준선 {KB[k]} CI 하한"], r[f"기준선 {KB[k]} CI 상한"] = q(v[k])
        D = (v[f"probe_{k}"] if f"probe_{k}" in v else v["probe"]) - v[k]
        lo, hi = q(D); r[f"차이 {KB[k]} CI 하한"], r[f"차이 {KB[k]} CI 상한"] = lo, hi; r[f"B {KB[k]}"] = bverdict(lo, hi); bs.append((k, r[f"B {KB[k]}"]))
        r[f"_p {KB[k]}"] = float(min(1.0, 2 * min((D <= 0).mean(), (D >= 0).mean())))  # 참고: 부트스트랩 양측 p(Holm 참고용)
        if k == best: r["D_best CI 하한"], r["D_best CI 상한"] = lo, hi; r["B 최고 기준선"] = r[f"B {KB[k]}"]
    r["B-종합"] = "모든 기준선보다 높음" if bs and all(b == "기준선보다 높음" for _, b in bs) else "모든 기준선보다 높지는 않음(" + ", ".join(f"{KB[k]}: {b}" for k, b in bs if b != "기준선보다 높음") + ")"
    return r


if __name__ == "__main__":
    t0 = time.time(); rows = []; repro = []
    for fmt in ["C", "Q"]:
        tracks = list(TN) if fmt == "C" else sorted(P57[P57["형식"] == "Q"]["트랙"].unique())
        for t in tracks:
            for d in DOMS:
                j, c = C.load_cell(d, t, fmt); bo = C.baseline_oof(c) if c is not None else None
                if c is not None:
                    o = C.old_single_baselines(c)
                    for k in C.BL:
                        a = j["baseline"][k]["auc"] if k != "first_word" else j["first_word_auc"]
                        repro.append({"형식": fmt, "트랙": t, "도메인": d, "기준선": k, "step57": a, "재계산": o[k], "같음": (a is None and o[k] is None) or (a is not None and o[k] is not None and abs(a - o[k]) < 1e-9)})
                rows.append(cell(d, t, fmt, j, c, bo))
                if fmt == "C" and t == "T04" and c is not None:
                    nc = np.rint(c["p_correct"] * 15)
                    for bn, f in BINS:
                        rows.append(cell(d, t, fmt, j, c, bo, sub=f(nc) & ~np.isnan(nc), bin_name=bn))
                print(f"{time.time() - t0:.0f}s {fmt} {t} {d}", flush=True)
    A = pd.DataFrame(rows); A.to_csv(f"{OUT}/step64_all_cells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(repro).to_csv(f"{OUT}/tmp/baseline_single_repro.csv", index=False)
    pickle.dump(A, open(f"{OUT}/tmp/cells.pkl", "wb")); print("done", time.time() - t0, len(A))
