# What this script makes: p_correct analysis (step57_pcorrect_P*.csv). Used in the paper: Table S5.
"""step57 작업6 — p_correct 분석(DS 제외, 전 도메인). P-1 분포 / P-2 p_correct 구간 층화 ST vs F(T01, T04~T06 OOF) /
P-3 은닉벡터 Ridge로 p_correct 예측(32개 층, 정답 개체 그룹 5-fold, 알파는 안쪽 그룹 3-fold CV, 스피어만 + 유명도·길이 통제 편상관) /
P-4 p_correct와 일치 수 / P-5 p_correct 단독 기준선 vs 프로브. 결과: step57/step57_pcorrect_P{1..5}.csv/.md"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib57 as L  # noqa: E402
from lib57 import E  # noqa: E402
from scipy.stats import spearmanr, rankdata  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
import torch  # noqa: E402

RES = "step57/results"
BINS = [("0", 0, 0), ("1/15~3/15", 1, 3), ("4/15~7/15", 4, 7), ("8/15~15/15", 8, 15)]
GRPS = ["ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U"]


def md(df, path, title, notes=()):
    df.to_csv(path + ".csv", index=False, encoding="utf-8-sig")
    cols = list(df.columns)
    t = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    t += ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |" for r in df.itertuples(index=False)]
    open(path + ".md", "w", encoding="utf-8").write("\n".join(t + [""] + list(notes)) + "\n")


def p1():
    rows = []
    lab = L.labels(); lab = lab[lab["그룹"] != "DS"]
    for d in L.DOMS:
        x = lab[lab["도메인"] == L.KR[d]]
        for g in GRPS:
            p = x[x["그룹"] == g].p_correct.astype(float)
            r = {"도메인": L.KR[d], "그룹": g, "n": len(p)}
            if len(p):
                q = np.percentile(p, [10, 25, 50, 75, 90])
                r.update({"평균": p.mean(), "p10": q[0], "p25": q[1], "중앙값": q[2], "p75": q[3], "p90": q[4], "p_correct=0 비율": (p == 0).mean()})
            rows.append(r)
    md(pd.DataFrame(rows), "step57/step57_pcorrect_P1", "P-1 그룹별 p_correct 분포 (T=0.5 응답 15개 중 정답 비율, DS 제외)")


def strat_auc(y, pool, g, m, d, tag, B=500):
    yt, gt = y[m], g[m]; npos, nneg = int(yt.sum()), int((1 - yt).sum())
    r = {"n 양/음": f"{npos}/{nneg}", "정답 개체 양/음": f"{len(set(gt[yt == 1]))}/{len(set(gt[yt == 0]))}"}
    r["소수 쪽 정답 개체"] = min(len(set(gt[yt == 1])), len(set(gt[yt == 0])))
    if npos >= 2 and nneg >= 2:
        r["AUC"] = float(np.mean([roc_auc_score(yt, pool[k][m]) for k in range(pool.shape[0])]))
        r["안정"] = "안정" if r["소수 쪽 정답 개체"] >= 30 else "불안정"
        if npos >= 10 and nneg >= 10:
            mem = [np.where(gt == u)[0] for u in np.unique(gt)]; vals = []
            for k in range(pool.shape[0]):
                rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"{d}|{tag}|{k}|pc_boot".encode()).digest()[:4], "big")); pt = pool[k][m]
                for _ in range(B):
                    idx = np.concatenate([mem[j] for j in rng.randint(0, len(mem), len(mem))])
                    if 0 < yt[idx].sum() < idx.size:
                        vals.append(roc_auc_score(yt[idx], pt[idx]))
            r["CI"] = f"[{np.percentile(vals, 2.5):.3f}, {np.percentile(vals, 97.5):.3f}]"
    else:
        r["AUC"] = np.nan; r["안정"] = "계산 불가(한쪽 2개 미만)"
    return r


def p2():
    rows = []
    for d in L.DOMS:
        meta = L.load(d).set_index("item_id")
        for t in ["T01", "T04", "T05", "T06"]:
            f = f"{RES}/pairwise/C/{d}__{t}__oof.npz"
            if not os.path.exists(f):
                rows.append({"도메인": L.KR[d], "트랙": f"{t} {L.TRACK_NAME[t]}", "구간": "—", "AUC": np.nan, "안정": "트랙 표본부족"}); continue
            z = np.load(f, allow_pickle=True); ids = z["item_id"]; y = z["y"]; pool = z["y_score"]; g = z["entity_group"].astype(str)
            nc = np.rint(meta.loc[ids, "p_correct"].to_numpy(float) * 15).astype(int)
            for name, lo, hi in BINS:
                m = (nc >= lo) & (nc <= hi)
                rows.append({"도메인": L.KR[d], "트랙": f"{t} {L.TRACK_NAME[t]}", "구간": name, **strat_auc(y, pool, g, m, d, f"{t}|{name}")})
    md(pd.DataFrame(rows), "step57/step57_pcorrect_P2", "P-2 p_correct 구간별 ST vs F AUC (형식 C, 작업3 OOF 재사용, 사전 고정 구간)",
       ["소수 쪽 정답 개체 < 30이면 '불안정'. CI: 정답 개체 클러스터 bootstrap(500×5), 양쪽 각 10개 이상일 때만."])


def ridge_cv(X, y, groups, alphas=(1e0, 1e1, 1e2, 1e3, 1e4, 1e5)):
    """GPU Ridge(표준화는 학습 fold 기준). 바깥 GroupKFold 5, 안쪽 GroupKFold 3으로 알파 선택. OOF 예측 반환."""
    dev = "cuda"
    oof = np.full(len(y), np.nan); chosen = []

    def fit_eval(Xtr, ytr, Xte_list):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        A = (Xtr - mu) / sd; ym = ytr.mean()
        G = A.T @ A; b = A.T @ (ytr - ym)
        w_, V = torch.linalg.eigh(G); Vb = V.T @ b
        out = []
        for a in alphas:
            w = V @ (Vb / (w_ + a))
            out.append([((Xe - mu) / sd) @ w + ym for Xe in Xte_list])
        return out
    Xt = torch.tensor(X, dtype=torch.float32, device=dev); yt = torch.tensor(y, dtype=torch.float32, device=dev)
    for tr, te in GroupKFold(5).split(X, y, groups):
        sc = np.zeros(len(alphas))
        for itr, ite in GroupKFold(3).split(tr, y[tr], groups[tr]):
            pr = fit_eval(Xt[tr[itr]], yt[tr[itr]], [Xt[tr[ite]]])
            for k in range(len(alphas)):
                sc[k] += float(torch.mean((pr[k][0] - yt[tr[ite]]) ** 2))
        best = int(np.argmin(sc)); chosen.append(alphas[best])
        oof[te] = fit_eval(Xt[tr], yt[tr], [Xt[te]])[best][0].cpu().numpy()
    return oof, chosen


def partial_spearman(a, b, covs):
    ra, rb = rankdata(a), rankdata(b)
    C = np.column_stack([np.ones(len(a))] + [rankdata(c) for c in covs])
    res = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def p3():
    rows = []
    for d in L.DOMS:
        meta = L.load(d); m = meta.grp.isin(GRPS).to_numpy(); idx = np.where(m)[0]
        p = meta.p_correct.to_numpy(float)[idx]; g = meta.entity_group.to_numpy()[idx]
        pop = meta.popularity_proxy.to_numpy(float)[idx]; wc = meta.greedy_response_word_count.to_numpy(float)[idx]
        X = L.vectors(d, "C")[idx]
        for layer in range(32):
            E.heartbeat(f"P3 {d} L{layer + 1}")
            oof, al = ridge_cv(np.asarray(X[:, layer, :], np.float32), p, g)
            if not np.all(np.isfinite(oof)):
                L.halt(f"NaN/inf 발생: P-3 {d} L{layer + 1}")
            sp = float(spearmanr(oof, p)[0])
            ok = ~np.isnan(pop)
            covs, note = ([pop[ok], wc[ok]], "유명도·길이") if ok.mean() > 0.5 else ([wc], "길이만(유명도 대리변수 없음)")
            pc = partial_spearman(oof[ok], p[ok], covs) if ok.mean() > 0.5 else partial_spearman(oof, p, covs)
            rows.append({"도메인": L.KR[d], "층": layer + 1, "n": len(p), "정답 개체": len(set(g)), "스피어만": sp, "편상관(스피어만)": pc,
                         "통제 변수": note, "선택 알파(fold별)": "/".join(f"{a:g}" for a in al)})
        del X
        L.progress(f"  P-3 {L.KR[d]} 완료 (최대 스피어만 {max(r['스피어만'] for r in rows if r['도메인'] == L.KR[d]):.3f})")
    md(pd.DataFrame(rows), "step57/step57_pcorrect_P3", "P-3 은닉벡터(형식 C) Ridge 회귀로 p_correct 예측 — 32개 층 스피어만 상관",
       ["정답 개체 단위 GroupKFold 5(바깥), 알파는 안쪽 GroupKFold 3에서 MSE 최소. 편상관: 순위 변환 후 통제 변수 순위로 회귀한 잔차 상관.",
        "유명도 결측 항목은 편상관에서 제외(커버리지 50% 이하인 강은 길이만 통제)."])


def p4():
    rows = []; cor = []
    lab = L.labels(); lab = lab[lab["그룹"] != "DS"]
    for d in L.DOMS:
        for o in ["R", "H", "U"]:
            x = lab[(lab["도메인"] == L.KR[d]) & (lab["기원"] == o)]
            for k in range(6):
                s = x[x["일치수"].astype(float) == k]
                rows.append({"도메인": L.KR[d], "기원": o, "일치수": k, "n": len(s), "평균 p_correct": s.p_correct.astype(float).mean() if len(s) else np.nan,
                             "정답 개체": s["정답 개체"].nunique()})
            if len(x) >= 10 and x["일치수"].nunique() > 1:
                rho = spearmanr(x["일치수"].astype(float), x.p_correct.astype(float))[0]
            else:
                rho = np.nan
            cor.append({"도메인": L.KR[d], "기원": o, "n": len(x), "스피어만(일치수, p_correct)": rho})
    md(pd.DataFrame(rows), "step57/step57_pcorrect_P4", "P-4 일치 수(유도 프롬프트 P1~P5 중 정답 수)별 평균 p_correct")
    md(pd.DataFrame(cor), "step57/step57_pcorrect_P4_corr", "P-4 일치 수와 p_correct의 스피어만 상관(도메인·기원별)")


def p5():
    rows = []
    for d in L.DOMS:
        meta = L.load(d)
        for t in ["T01", "T04", "T05", "T06"]:
            j = json.load(open(f"{RES}/pairwise/C/{d}__{t}.json"))
            pos, neg = L.TRACKS[t]; pm, nm = L.mask(meta, pos), L.mask(meta, neg); idx = np.where(pm | nm)[0]
            y = pm[idx].astype(int); g = meta.entity_group.to_numpy()[idx]; p = meta.p_correct.to_numpy(float)[idx]
            r = {"도메인": L.KR[d], "트랙": f"{t} {L.TRACK_NAME[t]}", "n 양/음": f"{int(y.sum())}/{int((1 - y).sum())}"}
            if "nested" not in j:
                r.update({"p_correct 단독 AUC": np.nan, "프로브 AUC": np.nan, "비고": j.get("sample_note")}); rows.append(r); continue
            a, _ = E.baseline_auc(p, y, g)
            r.update({"p_correct 단독 AUC": a, "프로브 AUC": j["nested"]["mean_auc"], "프로브 CI": str([round(v, 3) for v in j["ci"]["cluster_ci"]]),
                      "프로브 − p_correct": j["nested"]["mean_auc"] - a if a is not None else np.nan})
            rows.append(r)
    md(pd.DataFrame(rows), "step57/step57_pcorrect_P5", "P-5 p_correct 단독 기준선(같은 그룹 CV 로지스틱) vs 프로브(형식 C)")


if __name__ == "__main__":
    L.progress("작업6 p_correct 분석 시작")
    p1(); p2(); p4(); p5(); p3()
    L.progress("작업6 p_correct 분석 종료")
