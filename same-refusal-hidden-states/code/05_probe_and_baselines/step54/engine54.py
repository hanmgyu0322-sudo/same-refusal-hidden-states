# What this script makes: track runner: loads vectors in item order, runs probe + baselines + checks. Used in the paper: Tables 3-5, S1-S4.
"""step54 작업5 세부분석 엔진. step53 engine53(=step49/50 방법론) 함수를 그대로 쓰고, step54 지시서의 1차 산출 원칙을 기본 포함한다.
트랙 1개 = 중첩 그룹 CV(바깥 5 × 안쪽 3, 32레이어, R=5) + 정답 개체 클러스터 CI + 문항 CI + V-1(셔플 20) + V-2(길이 상대차, >15%면 길이 매칭)
          + V-3(언더샘플 5) + 베이스라인(유명도·표면특징·응답 길이) + 응답 첫 단어 단독 AUC + 'The …' 층 AUC(감독/국가/아티스트 클러스터 CI)
          + 길이·유명도 5분위 층화 AUC(분위별 소수 클래스 정답 개체 수 포함) + 소수 클래스 정답 개체 수(<30이면 '판단보류/참고용').
레이어별 곡선은 사용자 결정으로 제외. 결과 JSON + OOF npz, 체크포인트·재개(바깥 fold 단위), heartbeat, STOP 파일(engine53 공용).
"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step53"))
import engine53 as E  # noqa: E402
from firstword_lib import first_word, first_word_auc  # noqa: E402

eng = E.eng
MIN_ENT = 30
DOMAINS = ["city", "river", "airport", "music", "movie"]


def vec_path(d, fmt):
    return f"step54/movie_fix/vectors/{fmt}/movie.npy" if d == "movie" else f"step53/vectors/{fmt}/{d}.npy"


def load_domain(d):
    """메타(벡터 행 순서) + step54 최종 라벨 + 응답 첫 단어."""
    meta = pd.read_csv("step54/movie_fix/meta_movie_fixq.csv" if d == "movie" else f"step53/results/meta_{d}.csv",
                       keep_default_na=False, na_values=[""])
    ids = np.load(f"step53/vectors/C/{d}_item_ids.npy")
    assert np.array_equal(ids, meta.item_id.to_numpy())
    lab = pd.read_csv("step54/step54_g1g4_final.csv", keep_default_na=False)
    lab = lab[lab.domain == d].set_index("item_id").loc[meta.item_id]
    meta["label"] = lab.label.to_numpy(); meta["origin"] = lab.origin.to_numpy()
    meta["v2_mc"] = pd.to_numeric(lab.v2_mc, errors="coerce").to_numpy()
    meta["strict_ge4"] = lab.strict_ge4.astype(str).eq("True").to_numpy()
    resp = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False, usecols=["item_id", "greedy_response"]).set_index("item_id")["greedy_response"]
    meta["first_word"] = [first_word(resp[i]) for i in meta.item_id]
    return meta


def mask(meta, kind, version):
    """kind: K1 / G1 / G2 / G3 / G4 / G2s / G4s ; version: all(K0+K0.5+K1탈락) / k0(K0 출신만). K1은 버전과 무관."""
    if kind == "K1":
        return (meta.label == "K1(DirectRecall)").to_numpy()
    base = kind.rstrip("s")
    m = (meta.label == base).to_numpy()
    if kind.endswith("s"):
        m &= meta.strict_ge4.to_numpy()
    if version == "k0":
        m &= (meta.origin == "K0").to_numpy()
    return m


def ent_counts(groups, y):
    return {"n_groups_pos": int(len(set(groups[y == 1]))), "n_groups_neg": int(len(set(groups[y == 0])))}


def strata_with_entities(y, pool, x, groups, n_q=5):
    x = np.asarray(x, float); ok = ~np.isnan(x)
    if ok.sum() < 20:
        return {"auc": None, "bins": []}
    q = pd.qcut(x[ok], n_q, labels=False, duplicates="drop") if np.unique(x[ok]).size > 5 else x[ok]
    yy, gg = y[ok], groups[ok]
    bins = []
    for b in np.unique(q):
        m = q == b
        npos, nneg = int(yy[m].sum()), int((1 - yy[m]).sum())
        aucs = [roc_auc_score(yy[m], pool[r][ok][m]) for r in range(pool.shape[0])] if npos and nneg else None
        epos, eneg = len(set(gg[m & (yy == 1)])), len(set(gg[m & (yy == 0)]))
        bins.append({"bin": float(b), "range": [float(x[ok][m].min()), float(x[ok][m].max())], "n_pos": npos, "n_neg": nneg,
                     "ent_pos": epos, "ent_neg": eneg, "auc": float(np.mean(aucs)) if aucs else None,
                     "unstable": min(epos, eneg) < MIN_ENT})
    used = [b for b in bins if b["auc"] is not None]
    return {"auc": float(np.average([b["auc"] for b in used], weights=[b["n_pos"] + b["n_neg"] for b in used])) if used else None,
            "auc_stable_only": (float(np.average([b["auc"] for b in used if not b["unstable"]],
                                                 weights=[b["n_pos"] + b["n_neg"] for b in used if not b["unstable"]]))
                                if any(not b["unstable"] for b in used) else None), "bins": bins}


def the_stratum(y, pool, groups, words, d, track, B=500):
    m = words == "the"
    yt, gt, pt = y[m], groups[m], pool[:, m]
    if yt.sum() < 10 or (1 - yt).sum() < 10:
        return {"n_pos": int(yt.sum()), "n_neg": int((1 - yt).sum()), "auc": None, "note": "표본부족"}
    point = float(np.mean([roc_auc_score(yt, pt[r]) for r in range(pool.shape[0])]))
    mem = [np.where(gt == u)[0] for u in np.unique(gt)]; vals = []
    for r in range(pool.shape[0]):
        rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"{d}|{track}|{r}|the_boot".encode()).digest()[:4], "big"))
        for _ in range(B):
            idx = np.concatenate([mem[j] for j in rng.randint(0, len(mem), len(mem))])
            if 0 < yt[idx].sum() < idx.size:
                vals.append(roc_auc_score(yt[idx], pt[r][idx]))
    ep, en = len(set(gt[yt == 1])), len(set(gt[yt == 0]))
    return {"n_pos": int(yt.sum()), "n_neg": int((1 - yt).sum()), "ent_pos": ep, "ent_neg": en, "auc": point,
            "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "unstable": min(ep, en) < MIN_ENT}


def run_track(X, y, groups, meta_sub, d, track, out_dir):
    """X: (n, 32, 4096) 전체 로드된 배열(행 = meta_sub 순서)."""
    out = os.path.join(out_dir, f"{d}__{track}.json")
    if os.path.exists(out):
        E.log(f"[{d}/{track}] 완료본 존재 - 스킵"); return json.load(open(out))
    res = {"domain": d, "track": track, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), **ent_counts(groups, y)}
    minority_ent = min(res["n_groups_pos"], res["n_groups_neg"])
    res["sample_note"] = ("표본부족(소수 클래스 n<10)" if min(res["n_pos"], res["n_neg"]) < 10 else
                          ("참고용(n<30)" if min(res["n_pos"], res["n_neg"]) < 30 else "정상"))
    res["entity_note"] = f"판단보류/참고용(소수 클래스 정답 개체 {minority_ent}개 < {MIN_ENT})" if minority_ent < MIN_ENT else "정상"
    if min(res["n_pos"], res["n_neg"]) < 10:
        json.dump(res, open(out, "w"), indent=2, default=str); E.log(f"[{d}/{track}] 표본부족 기록만"); return res
    t0 = time.time(); f0 = len(E.FIT_LOG)
    E.log(f"[{d}/{track}] n_pos={res['n_pos']} n_neg={res['n_neg']} 개체 {res['n_groups_pos']}/{res['n_groups_neg']} 시작")
    nr, pool, fold_id, layer_of = E.nested_with_oof(X, y, groups, d, track, os.path.join(out_dir, "ckpt", f"{d}__{track}"))
    res["nested"] = nr; res["ci"] = E.cis(pool, y, groups, d, track)
    np.savez_compressed(os.path.join(out_dir, f"{d}__{track}__oof.npz"), item_id=meta_sub.item_id.to_numpy(), y=y,
                        entity_group=groups, y_score=pool, outer_fold=fold_id, layer=layer_of)
    L = nr["representative_layer"] - 1
    res["v1"] = eng.v1_label_shuffle(X, y, groups, L, d, track)
    wc = meta_sub.greedy_response_word_count.to_numpy(float)
    a, b = float(wc[y == 1].mean()), float(wc[y == 0].mean()); rel = abs(a - b) / max(a, b, 1e-9)
    res["v2"] = {"pos_wc": a, "neg_wc": b, "relative_diff": rel, "length_matched_auc": None}
    if rel > 0.15:
        pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
        mn = [ni[np.argmin(np.abs(wc[ni] - wc[p]))] for p in pi]
        keep = np.concatenate([pi, np.array(mn)])
        res["v2"]["length_matched_auc"], _ = eng.group_cv_auc_one_layer(X[keep][:, L, :], y[keep], groups[keep], 3, eng.seed_for(d, track, "v2fit"))
        res["v2"]["matched_unique_neg"] = int(len(set(mn)))
    res["v3"] = eng.v3_undersample(X, y, groups, L, d, track)
    pop = meta_sub.popularity_proxy.to_numpy(float)
    res["baseline"] = {}
    for name, x in [("popularity", pop), ("surface", meta_sub[["name_length", "question_token_len"]].to_numpy(float)), ("length", wc)]:
        auc, cov = E.baseline_auc(x, y, groups); res["baseline"][name] = {"auc": auc, "coverage": cov}
    words = meta_sub.first_word.to_numpy()
    res["first_word_auc"] = first_word_auc(words, y, groups)
    res["the_stratum"] = the_stratum(y, pool, groups, words, d, track)
    res["strata"] = {"length": strata_with_entities(y, pool, wc, groups), "popularity": strata_with_entities(y, pool, pop, groups)}
    fits = E.FIT_LOG[f0:]
    res["fits"] = {"n": len(fits), "timeouts": sum(f["status"] == "timeout" for f in fits),
                   "not_converged": sum(1 for f in fits if f["status"] == "ok" and not f["converged"])}
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"), indent=2, default=str)
    E.log(f"[{d}/{track}] 완료 AUC={nr['mean_auc']:.4f} CI={res['ci']['cluster_ci']} L{nr['representative_layer']} {res['elapsed_seconds']}s")
    return res
