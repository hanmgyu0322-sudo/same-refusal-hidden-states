# What this script makes: AUC computation method 1 vs. method 2 and incremental test vs. all baselines (step57c_*.csv). Used in the paper: Table S5, Table S7.
"""step57c — (1) AUC 계산 방식 점검: 방식1(fold별 예측을 합친 AUC, step57 현재) vs 방식2(시험 fold 안 AUC 평균, 주 방식)
(2) 증분 검정 확장: (d) p_correct 원-핫 + 표면특징 + 응답 길이 + 유명도 + 첫 단어, (e) = (d) + 프로브 OOF. 결정: deviation_log_step57c.md"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step57")); sys.path.insert(0, os.path.join(ROOT, "step57b"))
import lib57 as L  # noqa: E402
from lib57 import E  # noqa: E402
import make_tables57 as M  # noqa: E402
from task6_pcorrect_analysis import strat_auc  # noqa: E402
from gpu_logreg import GPULogisticRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

OUT = "step57c"; V = {"재현": [], "교차": []}


def halt(m):
    open(f"{OUT}/HALT", "w").write(m); print("중단:", m); sys.exit(4)


def track_data(d, t):
    f = f"step57/results/pairwise/C/{d}__{t}__oof.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    meta = L.load(d).set_index("item_id").loc[z["item_id"]]
    return dict(y=z["y"].astype(int), pool=z["y_score"], fold=z["outer_fold"], g=z["entity_group"].astype(str), meta=meta,
                nc=np.rint(meta.p_correct.to_numpy(float) * 15), j=json.load(open(f"step57/results/pairwise/C/{d}__{t}.json")))


def recheck():
    tr = track_data("city", "T01"); m = tr["nc"] == 0
    r = strat_auc(tr["y"], tr["pool"], tr["g"], m, "city", "T01|0"); ci = [float(x) for x in r["CI"].strip("[]").split(",")]
    V["재현"].append({"점검": "P-2 도시 T01 p=0", "값": r["AUC"], "CI": ci, "차이": max(abs(r["AUC"] - 0.700948), abs(ci[0] - 0.664), abs(ci[1] - 0.734))})
    t4 = track_data("city", "T04"); a, _ = E.baseline_auc(t4["meta"].p_correct.to_numpy(float), t4["y"], t4["g"])
    V["재현"].append({"점검": "P-5 도시 T04 p_correct 단독", "값": a, "차이": abs(a - 0.704216)})
    for x in V["재현"]:
        x["통과"] = x["차이"] <= 0.001
    if not all(x["통과"] for x in V["재현"]):
        halt(str(V["재현"]))


# ------------------------------------------------------------------ (1) 방식 1 vs 방식 2
def folds_bl(y, g):
    return list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260827).split(np.zeros(len(y)), y, g))


def baseline_both(x, y, g):
    """engine53.baseline_auc와 같은 분할·모델. 반환 (방식1, 방식2, 제외 fold 수)."""
    x = np.asarray(x, float); x = x[:, None] if x.ndim == 1 else x
    ok = ~np.isnan(x).any(axis=1)
    if ok.sum() < 20 or len(set(y[ok])) < 2:
        return None, None, None, float(ok.mean())
    X, yy, gg = x[ok], y[ok], g[ok]
    oof = np.full(len(yy), np.nan); fa = []; skip = 0
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260827).split(X, yy, gg):
        if len(set(yy[tr])) < 2:
            skip += 1; continue
        oof[te] = GPULogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(X[tr], yy[tr]).predict_proba(X[te])[:, 1]
        if len(set(yy[te])) > 1: fa.append(roc_auc_score(yy[te], oof[te]))
        else: skip += 1
    k = ~np.isnan(oof)
    m1 = float(roc_auc_score(yy[k], oof[k])) if len(set(yy[k])) > 1 else None
    return m1, (float(np.mean(fa)) if fa else None), skip, float(ok.mean())


def fw_both(words, y, g):
    oof = np.full(len(y), np.nan); fa = []; skip = 0
    for tr, te in folds_bl(y, g):
        vc = pd.Series(words[tr]).value_counts(); vocab = {w: i for i, w in enumerate(vc[vc >= 2].index)}
        enc = lambda ws: np.eye(len(vocab) + 1)[[vocab.get(w, len(vocab)) for w in ws]]
        oof[te] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(enc(words[tr]), y[tr]).predict_proba(enc(words[te]))[:, 1]
        if len(set(y[te])) > 1: fa.append(roc_auc_score(y[te], oof[te]))
        else: skip += 1
    return float(roc_auc_score(y, oof)), float(np.mean(fa)), skip


def category(probe, bl, me, mn, ci_lo, v1):
    cand = {k: v for k, v in bl.items() if v is not None}
    bk = max(cand, key=cand.get) if cand else None
    diff = probe - cand[bk] if bk else None
    sig = ci_lo is not None and ci_lo > 0.5
    if me < 30: c = "보류"
    elif not sig: c = "비유의"
    elif not (0.45 <= v1 <= 0.55) or mn < 30: c = "단서"
    elif diff is not None and diff < 0.05: c = "교란"
    else: c = "유의"
    return c, bk, diff


def part1():
    rows = []
    for t in L.TRACKS:
        for d in L.DOMS:
            tr = track_data(d, t)
            if tr is None:
                rows.append({"트랙": t, "비교": L.TRACK_NAME[t], "도메인": L.KR[d], "범주 방식1": "표본부족", "범주 방식2": "표본부족", "범주 변화": ""}); continue
            y, g, meta, j = tr["y"], tr["g"], tr["meta"], tr["j"]
            p1 = j["nested"]["mean_auc"]
            fa = [roc_auc_score(y[tr["fold"][r] == k], tr["pool"][r][tr["fold"][r] == k]) for r in range(tr["pool"].shape[0]) for k in range(5)
                  if len(set(y[tr["fold"][r] == k])) > 1]
            p2 = float(np.mean(fa))
            wc = meta.greedy_response_word_count.to_numpy(float)
            res = {}
            for nm, x in [("표면특징", meta[["name_length", "question_token_len"]].to_numpy(float)), ("응답 길이", wc), ("유명도", meta.popularity_proxy.to_numpy(float))]:
                res[nm] = baseline_both(x, y, g)
            f1, f2, fskip = fw_both(meta.first_word.to_numpy(), y, g)
            # 교차 일치: 방식1 재계산 = step57 저장값
            for nm, key in [("표면특징", "surface"), ("응답 길이", "length"), ("유명도", "popularity")]:
                sv = j["baseline"][key]["auc"]
                V["교차"].append({"항목": f"{t} {d} {nm} 방식1 = step57", "값1": res[nm][0], "값2": sv,
                                  "일치": (sv is None and res[nm][0] is None) or (sv is not None and res[nm][0] is not None and abs(sv - res[nm][0]) < 1e-6)})
            V["교차"].append({"항목": f"{t} {d} 첫 단어 방식1 = step57", "값1": f1, "값2": j["first_word_auc"], "일치": abs(f1 - j["first_word_auc"]) < 1e-9})
            popok = lambda r: r[0] is not None and r[3] >= 0.5
            bl1 = {"표면특징": res["표면특징"][0], "응답 길이": res["응답 길이"][0], "유명도": res["유명도"][0] if popok(res["유명도"]) else None, "첫 단어": f1}
            bl2 = {"표면특징": res["표면특징"][1], "응답 길이": res["응답 길이"][1], "유명도": res["유명도"][1] if popok(res["유명도"]) else None, "첫 단어": f2}
            me = min(j["n_groups_pos"], j["n_groups_neg"]); mn = min(j["n_pos"], j["n_neg"]); lo = j["ci"]["cluster_ci"][0]; v1 = j["v1"]["mean_shuffled_auc"]
            c1, b1, d1 = category(p1, bl1, me, mn, lo, v1); c2, b2, d2 = category(p2, bl2, me, mn, lo, v1)
            _, cstored = M.tags(j)
            V["교차"].append({"항목": f"{t} {d} 방식1 범주 = step57 매트릭스", "값1": c1, "값2": cstored, "일치": c1 == cstored})
            r = {"트랙": t, "비교": L.TRACK_NAME[t], "도메인": L.KR[d], "n 양/음": f"{j['n_pos']}/{j['n_neg']}", "소수 쪽 정답 개체": me,
                 "프로브 방식1": p1, "프로브 방식2": p2, "프로브 차이(2−1)": p2 - p1}
            for nm in ["표면특징", "응답 길이", "유명도", "첫 단어"]:
                r[f"{nm} 방식1"] = bl1[nm] if nm != "유명도" else res["유명도"][0]
                r[f"{nm} 방식2"] = bl2[nm] if nm != "유명도" else res["유명도"][1]
                a_, b_ = r[f"{nm} 방식1"], r[f"{nm} 방식2"]
                r[f"{nm} 차이(2−1)"] = (b_ - a_) if (a_ is not None and b_ is not None) else None
            r.update({"최고 기준선 방식1": f"{b1} {bl1[b1]:.3f}" if b1 else "—", "프로브−최고 방식1": d1, "최고 기준선 방식2": f"{b2} {bl2[b2]:.3f}" if b2 else "—",
                      "프로브−최고 방식2": d2, "범주 방식1": c1, "범주 방식2": c2, "범주 변화": "변화" if c1 != c2 else ""})
            rows.append(r); print(t, d, c1, c2, round(p1, 4), round(p2, 4), flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (2) 증분 검정 확장
def design(meta, nc, tr_idx, te_idx, d, probe=None):
    def block(idx, fit):
        cols = [np.eye(16)[nc[idx].astype(int)]]
        cont = [meta.name_length.to_numpy(float)[idx], meta.question_token_len.to_numpy(float)[idx], meta.greedy_response_word_count.to_numpy(float)[idx]]
        if d != "river":
            pop = meta.popularity_proxy.to_numpy(float)
            med = np.nanmedian(pop[tr_idx]); pv = pop[idx]
            cont += [np.where(np.isnan(pv), med, pv)]; cols.append(np.isnan(pv).astype(float)[:, None])
        if probe is not None:
            cont.append(probe[idx])
        C = np.column_stack(cont)
        return cols, C
    words = meta.first_word.to_numpy()
    vc = pd.Series(words[tr_idx]).value_counts(); vocab = {w: i for i, w in enumerate(vc[vc >= 2].index)}
    W = lambda idx: np.eye(len(vocab) + 1)[[vocab.get(w, len(vocab)) for w in words[idx]]]
    ctr, Ctr = block(tr_idx, True); cte, Cte = block(te_idx, False)
    mu, sd = Ctr.mean(0), Ctr.std(0); sd[sd == 0] = 1
    Xtr = np.column_stack(ctr + [(Ctr - mu) / sd, W(tr_idx)]); Xte = np.column_stack(cte + [(Cte - mu) / sd, W(te_idx)])
    return Xtr, Xte


def part2():
    rows = []
    for t in ["T01", "T04", "T05", "T06"]:
        for d in L.DOMS:
            tr = track_data(d, t); base = {"트랙": f"{t} {L.TRACK_NAME[t]}", "도메인": L.KR[d]}
            if tr is None:
                rows.append({**base, "해석": "표본부족(작업3 미계산)"}); continue
            y, g, meta, nc = tr["y"], tr["g"], tr["meta"], tr["nc"]
            npos, nneg = int(y.sum()), int((1 - y).sum()); ep, en = len(set(g[y == 1])), len(set(g[y == 0]))
            base.update({"n 양/음": f"{npos}/{nneg}", "소수 클래스 n": min(npos, nneg), "정답 개체 양/음": f"{ep}/{en}", "소수 쪽 정답 개체": min(ep, en)})
            if min(npos, nneg) < 10:
                rows.append({**base, "해석": "표본부족"}); continue
            R = tr["pool"].shape[0]; P = {k: np.full((R, len(y)), np.nan) for k in ["d", "e"]}
            for r in range(R):
                for k in range(5):
                    te = np.where(tr["fold"][r] == k)[0]; trn = np.where(tr["fold"][r] != k)[0]
                    for key, pr in [("d", None), ("e", tr["pool"][r])]:
                        Xtr, Xte = design(meta, nc, trn, te, d, pr)
                        P[key][r, te] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xtr, y[trn]).predict_proba(Xte)[:, 1]
            assert not any(np.isnan(v).any() for v in P.values())
            auc = {k: float(np.mean([roc_auc_score(y, P[k][r]) for r in range(R)])) for k in P}
            auc2 = {k: float(np.mean([roc_auc_score(y[tr["fold"][r] == f], P[k][r][tr["fold"][r] == f]) for r in range(R) for f in range(5)
                                       if len(set(y[tr["fold"][r] == f])) > 1])) for k in P}
            mem = [np.where(g == u)[0] for u in np.unique(g)]; dd, inval = [], 0
            for r in range(R):
                rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"{d}|{t}|{r}|incr2_boot".encode()).digest()[:4], "big"))
                for _ in range(500):
                    idx = np.concatenate([mem[j] for j in rng.randint(0, len(mem), len(mem))]); yy = y[idx]
                    if not (0 < yy.sum() < len(idx)): inval += 1; continue
                    dd.append(roc_auc_score(yy, P["e"][r][idx]) - roc_auc_score(yy, P["d"][r][idx]))
            ci = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
            it = "기준선을 모두 통제하고도 정보를 더함" if ci[0] > 0 else ("결합 시 낮아짐" if ci[1] < 0 else "증분 없음")
            rows.append({**base, "AUC (d) 기준선 전부": auc["d"], "AUC (e) (d)+프로브": auc["e"], "ΔAUC (e)−(d)": auc["e"] - auc["d"], "Δ CI": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                         "해석": ("판단보류; " if min(ep, en) < 30 else "") + it, "참고: 방식2 (d)": auc2["d"], "참고: 방식2 (e)": auc2["e"],
                         "참고: 방식2 Δ": auc2["e"] - auc2["d"], "무효 재표집": f"{inval}/2500"})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def to_md(df, path, title, notes):
    df.to_csv(path + ".csv", index=False, encoding="utf-8-sig")
    cols = list(df.columns)
    f = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    t = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    open(path + ".md", "w", encoding="utf-8").write("\n".join(t + [""] + notes) + "\n")


if __name__ == "__main__":
    recheck(); print("재현", V["재현"], flush=True)
    A = part1()
    to_md(A, f"{OUT}/step57c_auc_method_check", "step57c-1 AUC 계산 방식 점검(형식 C, T01~T18): 방식1 fold별 예측을 합친 AUC(step57 현재) vs 방식2 시험 fold 안 AUC의 평균(주 방식)",
          ["값은 고치지 않았다(step57 산출물 그대로). 방식2로 바꿨을 때의 범주는 step57 S57-D4 규칙에 프로브·기준선만 방식2 값을 넣어 다시 매긴 것(CI·V-1은 그대로).",
           "프로브 방식2: 작업3 OOF의 바깥 fold별 AUC(5회 × 5 fold) 평균. 기준선 방식2: step57과 같은 분할(StratifiedGroupKFold 5, random_state 20260827)·같은 모델로 fold별 시험 AUC 평균.",
           "유명도는 커버리지 50% 미만이면 최고 기준선 후보에서 제외(표에는 값 표시)."])
    ch = A[A["범주 변화"] == "변화"][["트랙", "비교", "도메인", "범주 방식1", "범주 방식2", "프로브 방식1", "프로브 방식2", "최고 기준선 방식1", "최고 기준선 방식2", "프로브−최고 방식1", "프로브−최고 방식2"]]
    to_md(ch, f"{OUT}/step57c_category_changes", "step57c-1 방식2로 바꿨을 때 판정 범주가 바뀌는 칸", [f"전체 {len(A)}칸 중 {len(ch)}칸."])
    B = part2()
    to_md(B, f"{OUT}/step57c_incremental", "step57c-2 증분 검정 확장: (d) 기준선 전부 vs (e) (d)+프로브 (형식 C, DS 제외)",
          ["(d) = p_correct 정답 수 원-핫 16 + 표면특징(이름 길이·질문 토큰 수) + 응답 길이 + 유명도(강 제외, 결측은 학습 fold 중앙값 + 결측 표시) + 응답 첫 단어 원-핫. (e) = (d) + 작업3 프로브 OOF 점수.",
           "fold: 작업3 바깥 정답 개체 fold(5회 반복). 주 값: 반복별 합친 OOF AUC의 평균(step57b와 같은 방식). CI: 반복마다 정답 개체 클러스터 bootstrap 500회(합 2,500), 같은 재표집에서 두 AUC.",
           "해석: CI 하한>0 '기준선을 모두 통제하고도 정보를 더함', 0 포함 '증분 없음', 상한<0 '결합 시 낮아짐'(S57c-D7). 소수 쪽 정답 개체<30이면 판단보류.",
           "**한계**: (e)의 2단계 학습에 쓰는 학습 fold의 프로브 점수는 작업3 OOF라, 그 점수를 만든 1단계 모델이 현재 시험 fold 항목을 학습에 썼다(시험 라벨이 간접 반영될 수 있어 (e)가 약간 낙관적일 수 있음)."])
    json.dump(V, open(f"{OUT}/step57c_checks.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("교차 불일치", [c for c in V["교차"] if not c["일치"]][:10], len(V["교차"]))
