# What this script makes: baselines re-trained inside p_correct bins (step64b_bin_cells.csv). Used in the paper: Table S5 (b).
"""step64b: p_correct 구간(T04, 형식 C) 기준선을 구간 안에서 다시 학습(S64-D10~D11).
(1) step57b와 같은 1회 분할(StratifiedGroupKFold 5, random_state 20260827)로 다시 계산해 step57b 값과 일치 확인
(2) 반복 r마다 프로브의 바깥 fold를 구간 문항으로 잘라 그 분할로 구간 안에서 학습 → 5회 평균, 표본 외 예측 저장(문항 ID·반복·fold)
(3) step64와 같은 짝지은 클러스터 부트스트랩(시드 동일)으로 CI·차이 CI·판정. 결과 step64b/."""
import os, sys, time, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "step64"))
import core64 as C  # noqa: E402
import run64 as R6  # noqa: E402  (cell, BINS, minority, rule 그대로)
import numpy as np, pandas as pd  # noqa: E402
OUT = "step64b"; os.makedirs(f"{OUT}/tmp", exist_ok=True)
B57 = pd.read_csv("step57b/step57b_pzero_baselines.csv", keep_default_na=False)
KCOL = {"popularity": "유명도", "surface": "표면특징", "length": "응답 길이", "first_word": "첫 단어"}


def in_bin_oof(c, m):
    """구간 m 안의 문항만으로, 반복 r의 프로브 바깥 fold(구간으로 자름)를 분할로 써서 기준선 학습. 반환 {k: R × n(구간 밖 NaN)}, 저장용 행."""
    y, F = c["y"], c["fold"]; R, n = F.shape; out = {}; rows = []
    for k in C.BL:
        x = c["X"][k]; S = np.full((R, n), np.nan)
        ok = m & (np.ones(n, bool) if k == "first_word" else ~np.isnan(x).any(axis=1))
        if ok.sum() < 20 or len(set(y[ok])) < 2:
            out[k] = None; continue
        for r in range(R):
            for f in np.unique(F[r][ok]):
                te = ok & (F[r] == f); tr = ok & (F[r] != f)
                if te.sum() == 0 or len(set(y[tr])) < 2: continue
                if k == "first_word":
                    S[r, te] = C._fw_fit_pred(x[tr], y[tr], x[te])
                else:
                    S[r, te] = C.GPULogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
                for i in np.where(te)[0]:
                    rows.append({"item_id": c["item_id"][i], "baseline": k, "repeat": r, "fold": int(f), "score": float(S[r, i]), "y": int(y[i])})
        out[k] = S
    return out, rows


if __name__ == "__main__":
    t0 = time.time(); cells, repro, oofrows = [], [], []
    for d in R6.DOMS:
        j, c = C.load_cell(d, "T04", "C")
        nc = np.rint(c["p_correct"] * 15)
        for bn, f in R6.BINS:
            m = f(nc) & ~np.isnan(nc); y, g = c["y"][m], c["g"][m]
            ob = B57[(B57["트랙"].str.startswith("T04")) & (B57["도메인"] == R6.KR[d]) & (B57["구간"] == bn)].iloc[0]
            mn = min(int(y.sum()), int((1 - y).sum()))
            if mn >= 10:  # step57b가 기준선을 계산한 구간만 재현 확인
                for k in C.BL:
                    x = c["X"][k][m]
                    if k == "first_word":
                        a = C.first_word_auc(x, y, g)
                    else:
                        a, cov = C.E.baseline_auc(x, y, g)
                    v57 = ob[KCOL[k]]
                    v57 = None if v57 in ("", "nan") else float(v57)
                    repro.append({"도메인": d, "구간": bn, "기준선": k, "step57b": v57, "1회 재계산": a,
                                  "같음": (v57 is None and (a is None or d == "river")) or (v57 is not None and a is not None and abs(v57 - a) < 1e-9)})
            bo, rows = in_bin_oof(c, m)
            for rr in rows: rr.update({"domain": d, "bin": bn}); oofrows.append(rr)
            cells.append(R6.cell(d, "T04", "C", j, c, bo, sub=m, bin_name=bn))
            print(f"{time.time() - t0:.0f}s {d} {bn}", flush=True)
    A = pd.DataFrame(cells); A.to_csv(f"{OUT}/step64b_bin_cells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(repro).to_csv(f"{OUT}/step64b_baseline_1run_repro.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oofrows)[["domain", "bin", "item_id", "baseline", "repeat", "fold", "y", "score"]].to_csv(f"{OUT}/step64b_bin_baseline_oof.csv.gz", index=False, compression="gzip")
    print("done", time.time() - t0, pd.DataFrame(repro)["같음"].value_counts().to_dict())
