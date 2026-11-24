# What this script makes: incremental test vs. p_correct and baselines inside p_correct = 0 (step57b_*.csv). Used in the paper: Table S5.
"""step57b — step57 결과 위의 추가 계산 2개(새 생성·벡터 재추출·라벨 수정 없음). 결정은 deviation_log_step57b.md(S57b-D1~D9).
 0) 재현 점검: P-2 도시 T01 p_correct=0 구간 AUC·CI, P-5 도시 T04 p_correct 단독 AUC (차이 > 0.001이면 중단)
 A) p_correct 구간(0, 1~3/15, 4~7/15, 8~15/15)별 기준선(표면·길이·유명도·첫 단어) vs 프로브(작업3 OOF), p=0 구간 첫 단어 층화
 B) 증분 검정: (a1) p_correct 숫자, (a2) p_correct 16개 원-핫, (b) 프로브 OOF, (c) 프로브+원-핫 — 작업3 바깥 fold, ΔAUC 클러스터 bootstrap CI"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step57"))
import lib57 as L  # noqa: E402
from lib57 import E, E5  # noqa: E402
from task6_pcorrect_analysis import strat_auc, BINS  # noqa: E402
from firstword_lib import first_word_auc  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

OUT = "step57b"; TR = ["T01", "T04", "T05", "T06"]
V = {"재현": [], "교차": []}


def halt(m):
    open(f"{OUT}/HALT", "w").write(m); print("중단:", m); sys.exit(4)


def load_track(d, t):
    f = f"step57/results/pairwise/C/{d}__{t}__oof.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    meta = L.load(d).set_index("item_id").loc[z["item_id"]]
    return {"ids": z["item_id"], "y": z["y"].astype(int), "pool": z["y_score"], "fold": z["outer_fold"], "g": z["entity_group"].astype(str),
            "nc": np.rint(meta.p_correct.to_numpy(float) * 15).astype(int), "p": meta.p_correct.to_numpy(float), "meta": meta}


# ------------------------------------------------------------------ 0) 재현 점검
def recheck():
    tr = load_track("city", "T01"); m = tr["nc"] == 0
    r = strat_auc(tr["y"], tr["pool"], tr["g"], m, "city", "T01|0")
    ci = [float(x) for x in r["CI"].strip("[]").split(",")]
    V["재현"].append({"점검": "P-2 도시 T01 p=0", "값": r["AUC"], "기준": 0.701, "CI": ci, "기준 CI": [0.664, 0.734],
                      "차이": max(abs(r["AUC"] - 0.700948), abs(ci[0] - 0.664), abs(ci[1] - 0.734))})
    tr4 = load_track("city", "T04")
    a, _ = E.baseline_auc(tr4["p"], tr4["y"], tr4["g"])
    V["재현"].append({"점검": "P-5 도시 T04 p_correct 단독", "값": a, "기준": 0.704216, "차이": abs(a - 0.704216)})
    for x in V["재현"]:
        x["통과"] = x["차이"] <= 0.001
    if not all(x["통과"] for x in V["재현"]):
        halt(f"재현 점검 실패 {V['재현']}")


# ------------------------------------------------------------------ A) p_correct 구간 기준선
def task_a():
    p2 = pd.read_csv("step57/step57_pcorrect_P2.csv")
    rows, fws = [], []
    for t in TR:
        for d in L.DOMS:
            tr = load_track(d, t)
            if tr is None:
                rows.append({"트랙": f"{t} {L.TRACK_NAME[t]}", "도메인": L.KR[d], "구간": "전체", "판정": "표본부족(작업3 미계산)"}); continue
            meta = tr["meta"]; y, g = tr["y"], tr["g"]
            surf = meta[["name_length", "question_token_len"]].to_numpy(float); wc = meta.greedy_response_word_count.to_numpy(float)
            pop = meta.popularity_proxy.to_numpy(float); words = meta.first_word.to_numpy()
            for name, lo, hi in BINS:
                m = (tr["nc"] >= lo) & (tr["nc"] <= hi); yt, gt = y[m], g[m]
                npos, nneg = int(yt.sum()), int((1 - yt).sum()); ep, en = len(set(gt[yt == 1])), len(set(gt[yt == 0]))
                r = {"트랙": f"{t} {L.TRACK_NAME[t]}", "도메인": L.KR[d], "구간": name, "n 양/음": f"{npos}/{nneg}", "소수 클래스 n": min(npos, nneg),
                     "정답 개체 양/음": f"{ep}/{en}", "소수 쪽 정답 개체": min(ep, en)}
                if min(npos, nneg) < 10:
                    r["판정"] = "표본부족(소수 클래스 n<10)"; rows.append(r); continue
                s = strat_auc(y, tr["pool"], g, m, d, f"{t}|{name}")
                ref = p2[(p2["도메인"] == L.KR[d]) & (p2["트랙"] == f"{t} {L.TRACK_NAME[t]}") & (p2["구간"] == name)]
                if len(ref):
                    V["교차"].append({"항목": f"A 프로브 AUC = P-2 ({t} {d} {name})", "값1": round(s["AUC"], 6), "값2": round(float(ref["AUC"].iloc[0]), 6),
                                      "일치": abs(s["AUC"] - float(ref["AUC"].iloc[0])) < 1e-9})
                bl = {}
                bl["표면특징"], _ = E.baseline_auc(surf[m], yt, gt)
                bl["응답 길이"], _ = E.baseline_auc(wc[m], yt, gt)
                pa, pcov = E.baseline_auc(pop[m], yt, gt)
                bl["유명도"] = pa if pcov >= 0.5 else None
                bl["첫 단어"] = first_word_auc(words[m], yt, gt)
                cand = {k: v for k, v in bl.items() if v is not None}
                bk = max(cand, key=cand.get) if cand else None
                diff = s["AUC"] - cand[bk] if bk else None
                tags = []
                if min(npos, nneg) < 30: tags.append("참고용")
                if min(ep, en) < 30: tags.append("판단보류")
                if diff is not None and diff < 0.05: tags.append(f"교란 가능성({bk} {diff:+.3f})")
                if "CI" in s:
                    tags.append("유의" if float(s["CI"].strip("[]").split(",")[0]) > 0.5 else "비유의")
                else:
                    tags.append("유의 판정 불가(CI 없음)")
                r.update({"프로브 AUC(P-2)": s["AUC"], "프로브 CI": s.get("CI", "—"), "표면특징": bl["표면특징"], "응답 길이": bl["응답 길이"],
                          "유명도": (pa if d != "river" else None), "유명도 커버리지": pcov, "첫 단어": bl["첫 단어"], "최고 기준선": f"{bk} {cand[bk]:.3f}" if bk else "—",
                          "프로브−최고 기준선": diff, "판정": "; ".join(tags)})
                rows.append(r)
                if name == "0":
                    fs = E5.fw_strata(yt, tr["pool"][:, m], gt, words[m], d, f"{t}_pzero")
                    for k in ["i", "the", "there", "기타"]:
                        v = fs[k]
                        fws.append({"트랙": f"{t} {L.TRACK_NAME[t]}", "도메인": L.KR[d], "첫 단어 층": k, "n 양/음": f"{v['n_pos']}/{v['n_neg']}",
                                    "소수 클래스 n": min(v["n_pos"], v["n_neg"]), "정답 개체 양/음": f"{v['ent_pos']}/{v['ent_neg']}", "소수 쪽 정답 개체": min(v["ent_pos"], v["ent_neg"]),
                                    "AUC": v.get("auc"), "CI": str([round(c, 3) for c in v["ci"]]) if v.get("ci") else "—",
                                    "안정": ("—" if v.get("auc") is None else ("안정" if not v.get("unstable") else "불안정"))})
                    fws.append({"트랙": f"{t} {L.TRACK_NAME[t]}", "도메인": L.KR[d], "첫 단어 층": "(요약)", "n 양/음": "",
                                "AUC": None, "CI": f"양쪽이 함께 있는 층: {fs['_summary']['strata_with_both']}, 층에 들어간 문항 비율 {100 * fs['_summary']['covered_frac']:.1f}%"})
    return pd.DataFrame(rows), pd.DataFrame(fws)


# ------------------------------------------------------------------ B) 증분 검정
def onehot(nc):
    o = np.zeros((len(nc), 16)); o[np.arange(len(nc)), nc] = 1; return o


def fit_pred(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((Xtr - mu) / sd, ytr)
    return m.predict_proba((Xte - mu) / sd)[:, 1]


def task_b():
    rows = []
    for t in TR:
        for d in L.DOMS:
            tr = load_track(d, t)
            base = {"트랙": f"{t} {L.TRACK_NAME[t]}", "도메인": L.KR[d]}
            if tr is None:
                rows.append({**base, "해석": "표본부족(작업3 미계산)"}); continue
            y, g, nc, p = tr["y"], tr["g"], tr["nc"], tr["p"]
            npos, nneg = int(y.sum()), int((1 - y).sum()); ep, en = len(set(g[y == 1])), len(set(g[y == 0]))
            base.update({"n 양/음": f"{npos}/{nneg}", "소수 클래스 n": min(npos, nneg), "정답 개체 양/음": f"{ep}/{en}", "소수 쪽 정답 개체": min(ep, en)})
            if min(npos, nneg) < 10:
                rows.append({**base, "해석": "표본부족"}); continue
            OH = onehot(nc); R = tr["pool"].shape[0]
            preds = {k: np.full((R, len(y)), np.nan) for k in ["a1", "a2", "c"]}
            for r in range(R):
                for k in np.unique(tr["fold"][r]):
                    te = tr["fold"][r] == k; trn = ~te
                    preds["a1"][r, te] = fit_pred(p[trn, None], y[trn], p[te, None])
                    preds["a2"][r, te] = fit_pred(OH[trn], y[trn], OH[te])
                    Xc = np.column_stack([tr["pool"][r], OH])
                    preds["c"][r, te] = fit_pred(Xc[trn], y[trn], Xc[te])   # 2단계 학습은 학습 fold 항목의 작업3 OOF 점수만
            assert not any(np.isnan(v).any() for v in preds.values())
            preds["b"] = tr["pool"]
            auc = {k: float(np.mean([roc_auc_score(y, preds[k][r]) for r in range(R)])) for k in ["a1", "a2", "b", "c"]}
            mem = [np.where(g == u)[0] for u in np.unique(g)]; dc, db, inval = [], [], 0
            for r in range(R):
                rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"{d}|{t}|{r}|incr_boot".encode()).digest()[:4], "big"))
                for _ in range(500):
                    idx = np.concatenate([mem[j] for j in rng.randint(0, len(mem), len(mem))])
                    yy = y[idx]
                    if not (0 < yy.sum() < len(idx)):
                        inval += 1; continue
                    a2 = roc_auc_score(yy, preds["a2"][r][idx])
                    dc.append(roc_auc_score(yy, preds["c"][r][idx]) - a2); db.append(roc_auc_score(yy, preds["b"][r][idx]) - a2)
            ci_c = [float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5))]; ci_b = [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]
            interp = lambda ci: "p_correct 이상의 정보 있음" if ci[0] > 0 else ("p_correct보다 낮음" if ci[1] < 0 else "증분 없음")
            hold = "판단보류; " if min(ep, en) < 30 else ""
            j = json.load(open(f"step57/results/pairwise/C/{d}__{t}.json"))
            V["교차"].append({"항목": f"B AUC(b) = pairwise {t} {d}", "값1": round(auc["b"], 6), "값2": round(j["nested"]["mean_auc"], 6), "일치": abs(auc["b"] - j["nested"]["mean_auc"]) < 1e-9})
            rows.append({**base, "프로브 층(작업3 대표층)": j["nested"]["representative_layer"], "AUC (a1) p 숫자": auc["a1"], "AUC (a2) p 원-핫": auc["a2"],
                         "AUC (b) 프로브": auc["b"], "AUC (c) 결합": auc["c"], "ΔAUC (c)−(a2)": auc["c"] - auc["a2"], "Δ(c)−(a2) CI": f"[{ci_c[0]:.3f}, {ci_c[1]:.3f}]",
                         "해석 (c)−(a2)": hold + interp(ci_c), "ΔAUC (b)−(a2)": auc["b"] - auc["a2"], "Δ(b)−(a2) CI": f"[{ci_b[0]:.3f}, {ci_b[1]:.3f}]",
                         "해석 (b)−(a2)": hold + interp(ci_b), "무효 재표집": f"{inval}/2500"})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def to_md(df, path, title, notes):
    df.to_csv(path + ".csv", index=False, encoding="utf-8-sig")
    cols = list(df.columns)
    f = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    t = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    open(path + ".md", "w", encoding="utf-8").write("\n".join(t + [""] + notes) + "\n")


if __name__ == "__main__":
    recheck(); print("재현 점검", V["재현"], flush=True)
    A, FW = task_a()
    to_md(A, f"{OUT}/step57b_pzero_baselines", "작업 A. p_correct 구간별 단독 기준선 vs 프로브(T01·T04·T05·T06, 형식 C)",
          ["프로브 AUC = step57 작업3 OOF를 구간 항목으로 자른 값(P-2와 동일). 기준선 = 구간 안에서 같은 정답 개체 그룹 CV(engine53.baseline_auc, StratifiedGroupKFold 5, 1회).",
           "판정 태그(사전 규칙): 참고용 n<30 / 판단보류 정답 개체<30 / 교란 가능성 프로브−최고 기준선<0.05(첫 단어 포함, 유명도는 커버리지 50% 이상) / 유의 CI 하한>0.5(CI는 양쪽 각 10개 이상일 때만).",
           "구간은 15개 샘플 중 정답 수: 0, 1~3, 4~7, 8~15."])
    to_md(FW, f"{OUT}/step57b_pzero_first_word_strata", "작업 A 추가. p_correct = 0 구간 안의 응답 첫 단어 층화",
          ["층마다 양쪽 각 2개 이상이면 AUC, 각 10개 이상이면 정답 개체 클러스터 CI(500×5). 소수 쪽 정답 개체<30이면 '불안정'."])
    B = task_b()
    to_md(B, f"{OUT}/step57b_incremental", "작업 B. p_correct 이상의 정보 — 증분 검정(DS 제외, 형식 C)",
          ["(a1) p_correct 숫자 1개 로지스틱, (a2) 정답 수 0~15 원-핫 로지스틱(주 기준선), (b) 작업3 프로브 OOF(대표층 중첩 CV), (c) 프로브 OOF 점수 + 원-핫 로지스틱.",
           "fold: 작업3 바깥 그룹 fold(5회 반복) 그대로. ΔAUC CI: 반복마다 정답 개체 클러스터 bootstrap 500회(합 2,500), 두 AUC를 같은 재표집에서 계산.",
           "해석(사전 규칙): ΔAUC CI 하한>0 'p_correct 이상의 정보 있음', 0 포함 '증분 없음', 상한<0 'p_correct보다 낮음'(S57b-D8). 소수 쪽 정답 개체<30이면 '판단보류'.",
           "**한계**: (c)의 2단계 학습에 쓰는 학습 fold 항목의 프로브 점수는 작업3 OOF라, 그 점수를 만든 1단계 모델의 학습에는 현재 시험 fold 항목이 들어 있었다(같은 반복의 다른 fold 모델). 시험 fold의 라벨이 2단계 학습 입력에 간접적으로 반영될 수 있어 (c)가 약간 낙관적일 수 있다. 1단계까지 fold 안에서 다시 학습하는 완전 중첩 방식은 벡터 재학습이 필요해 이번 범위(OOF만 사용) 밖이다."])
    json.dump(V, open(f"{OUT}/step57b_checks.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("교차 불일치", [c for c in V["교차"] if not c["일치"]])
