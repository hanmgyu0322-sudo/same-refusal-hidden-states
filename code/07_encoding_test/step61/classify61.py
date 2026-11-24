# What this script makes: name-only country classifiers (river, airport). Used in the paper: Table 6 (classifier column).
"""step61 4.3 추측 보정 A(강·공항): step59 classify59.py와 같은 설정의 이름 분류기를 도메인마다 따로(S61-D10). 결과: name_classifier_{d}.csv/json"""
import os
NT = "8"
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = NT
import json, sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, "step59")
from classify59 import fit, SEED  # noqa: E402  (TF-IDF char 1~4 + 다항 로지스틱, 같은 함수)

for d in ["river", "airport"]:
    t0 = time.time()
    I = pd.read_csv(f"step61/items_base_{d}.csv", keep_default_na=False, dtype={"item_id": str})
    C0 = I[I["집단"] != "NONCE"].reset_index(drop=True); N = I[I["집단"] == "NONCE"].reset_index(drop=True)
    X = C0.name.astype(str).to_numpy(); Y = C0.code.astype(str).to_numpy()
    top1 = np.empty(len(X), dtype=object); ptrue = np.zeros(len(X)); fold = np.zeros(len(X), int); conv = []
    for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X)):
        v, m = fit(X[tr], Y[tr]); pr = m.predict_proba(v.transform(X[te])); cl = m.classes_; idx = {c: j for j, c in enumerate(cl)}
        top1[te] = cl[pr.argmax(1)]; ptrue[te] = [pr[r, idx[y]] if y in idx else 0.0 for r, y in enumerate(Y[te])]; fold[te] = k; conv.append(int(m.n_iter_.max()))
        print(d, "fold", k, f"{time.time() - t0:.0f}s", flush=True)
    C = pd.DataFrame({"item_id": C0.item_id, "name": X, "code": Y, "fold": fold, "pred_top1": top1, "p_true": ptrue}); C["추측 쉬움"] = C.pred_top1 == C.code
    v, m = fit(X, Y); pr = m.predict_proba(v.transform(N.name.astype(str))); cl = list(m.classes_)
    Nn = pd.DataFrame({"item_id": N.item_id, "name": N.name, "code": N.code, "fold": -1, "pred_top1": np.array(cl)[pr.argmax(1)], "p_true": [pr[r, cl.index(c)] if c in cl else 0.0 for r, c in enumerate(N.code)]})
    Nn["추측 쉬움"] = Nn.pred_top1 == Nn.code
    pd.concat([C, Nn]).to_csv(f"step61/name_classifier_{d}.csv", index=False, encoding="utf-8-sig")
    vc = pd.Series(Y).value_counts(normalize=True)
    info = {"문항": len(C), "국가 클래스 수": int(len(set(Y))), "표본 외 top-1 정확도": float(C["추측 쉬움"].mean()), "fold별": [float(C[C.fold == k]["추측 쉬움"].mean()) for k in range(5)],
            "가짜 이름 모양 국가 1위 비율": float(Nn["추측 쉬움"].mean()), "다수 클래스 기준선": float(vc.iloc[0]), "최빈 국가": str(vc.index[0]), "lbfgs 최대 반복": conv, "전체 학습 반복": int(m.n_iter_.max()),
            "스레드": NT, "소요(초)": round(time.time() - t0, 1)}
    json.dump(info, open(f"step61/name_classifier_{d}.json", "w"), ensure_ascii=False, indent=1); print(d, info)
