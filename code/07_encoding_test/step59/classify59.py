# What this script makes: name-only country classifier for the easy-to-guess correction (city). Used in the paper: Table 6 (classifier column).
"""step59 4.3 추측 보정 A: 도시 이름 문자열만으로 국가를 맞히는 분류기(S59-D6). 결과: name_classifier.csv, name_classifier.json"""
import os
NT = "8"
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = NT
import json, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
SEED = 20260827


def fit(x, y):
    v = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), lowercase=True, sublinear_tf=True)
    m = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000)
    m.fit(v.fit_transform(x), y)
    return v, m


if __name__ == "__main__":
    t0 = time.time()
    L = pd.read_csv("step57/step57_labels.csv", keep_default_na=False, na_values=[""]); L = L[L["도메인"] == "도시"]
    P = pd.read_csv("data/v13_city_pool.csv", keep_default_na=False, na_values=[]).set_index("geonameid")
    ids = L.item_id.to_numpy(); X = P.loc[ids, "name"].astype(str).to_numpy(); Y = P.loc[ids, "country_code"].astype(str).to_numpy()
    top1 = np.empty(len(X), dtype=object); ptrue = np.zeros(len(X)); fold = np.zeros(len(X), int); conv = []
    for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X)):
        v, m = fit(X[tr], Y[tr]); pr = m.predict_proba(v.transform(X[te])); cl = m.classes_
        top1[te] = cl[pr.argmax(1)]; idx = {c: j for j, c in enumerate(cl)}
        ptrue[te] = [pr[r, idx[y]] if y in idx else 0.0 for r, y in enumerate(Y[te])]; fold[te] = k
        conv.append(int(m.n_iter_.max())); print(f"fold {k} {time.time() - t0:.0f}s", flush=True)
    C = pd.DataFrame({"item_id": ids.astype(str), "name": X, "code": Y, "fold": fold, "pred_top1": top1, "p_true": ptrue})
    C["추측 쉬움"] = C.pred_top1 == C.code
    N = pd.read_csv("step59/step59_nonce_names.csv", keep_default_na=False)
    v, m = fit(X, Y); pr = m.predict_proba(v.transform(N.name.astype(str))); cl = m.classes_
    Nn = pd.DataFrame({"item_id": N.item_id, "name": N.name, "code": N.shape_code, "fold": -1, "pred_top1": cl[pr.argmax(1)],
                       "p_true": [pr[r, list(cl).index(c)] if c in cl else 0.0 for r, c in enumerate(N.shape_code)]})
    Nn["추측 쉬움"] = Nn.pred_top1 == Nn.code
    pd.concat([C, Nn]).to_csv("step59/name_classifier.csv", index=False, encoding="utf-8-sig")
    info = {"도시 문항": len(C), "국가 클래스 수": int(len(set(Y))), "표본 외 top-1 정확도": float(C["추측 쉬움"].mean()),
            "fold별 top-1 정확도": [float(C[C.fold == k]["추측 쉬움"].mean()) for k in range(5)],
            "가짜 이름 모양 국가 1위 비율": float(Nn["추측 쉬움"].mean()), "가짜 이름 앞 500개(step58분) 모양 국가 1위 비율": float(Nn.head(500)["추측 쉬움"].mean()),
            "최빈 국가 비율(다수 클래스 기준선)": float(pd.Series(Y).value_counts(normalize=True).iloc[0]), "최빈 국가": str(pd.Series(Y).value_counts().index[0]),
            "lbfgs 최대 반복(fold별)": conv, "전체 학습 반복": int(m.n_iter_.max()), "max_iter": 2000, "스레드": NT, "소요(초)": round(time.time() - t0, 1)}
    json.dump(info, open("step59/name_classifier.json", "w"), ensure_ascii=False, indent=1); print(info)
