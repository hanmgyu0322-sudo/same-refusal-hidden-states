# What this script makes: probe/baseline engine shared by later stages (nested CV, cluster bootstrap CI). Used in the paper: Tables 3-5, S1-S4.
"""step53 분석 엔진. step49(step71)·step50과 같은 방법론·같은 함수를 그대로 쓴다.
 - 프로브: GPU L2 로지스틱(C=1, balanced, max_iter=2000), 학습 fold에서만 표준화
 - 곡선: 32레이어 × 그룹 5-fold × R=5 (eng.curve_run)
 - 중첩: 바깥 그룹 5-fold × 안쪽 그룹 3-fold × 32레이어, R=5, seed = sha256(도메인|트랙|nested{r}) (eng 규칙)
 - CI: 문항 단위(eng.bootstrap_ci, step49) + 정답 개체 클러스터(s50common.cluster_auc_ci, seed=도메인|트랙|반복|cluster_boot, step50)
 - V-1 라벨 셔플 20회, V-2 응답 길이(>15%면 길이 매칭 재적합), V-3 언더샘플 5회 (eng 함수/로직 그대로)
 - 베이스라인(step50): 유명도·표면특징(이름 길이+질문 토큰 수)·응답 길이 단독, 그룹 5-fold(random_state=20260827), GPU 로지스틱 max_iter=500
 - 층화(step50): 응답 길이·유명도 5분위 안 OOF AUC 평균
안전장치: 스레드 고정, fit별 n_iter/converged/시간 기록, 타임아웃(완료 fit 중앙값×10, 최소 60s, 같은 설정 1회 재시도),
바깥 fold 단위 체크포인트, heartbeat, STOP 파일.
"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import json
import signal
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "step50"))
import step71_analysis_engine as eng  # noqa: E402
from gpu_logreg import GPULogisticRegression  # noqa: E402
from s50common import seed_of, cluster_auc_ci  # noqa: E402

T0 = time.time()
FIT_LOG = []
HB = os.environ.get("STEP53_HB", os.path.join(ROOT, "step53/heartbeat_analysis.txt"))
STOP = os.path.join(ROOT, "step53/STOP")


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def check_threads():
    from threadpoolctl import threadpool_info
    info = threadpool_info()
    assert all(p["num_threads"] == 1 for p in info), info
    return [(p.get("internal_api"), p["num_threads"]) for p in info]


class FitTimeout(Exception):
    pass


def _alarm(*_):
    raise FitTimeout()


signal.signal(signal.SIGALRM, _alarm)


def heartbeat(tag=""):
    with open(HB, "w") as f:
        f.write(f"{time.time()} {tag} fits={len(FIT_LOG)}\n")
    if os.path.exists(STOP):
        log("STOP 파일 발견 - 안전 종료")
        sys.exit(0)


def _limit():
    ok = [f["fit_seconds"] for f in FIT_LOG[-500:] if f["status"] == "ok"]
    return max(60.0, 10 * float(np.median(ok))) if len(ok) >= 5 else 600.0


def fit_predict_logged(Xtr, ytr, Xte, max_iter=2000):
    for attempt in (1, 2):
        lim = _limit(); t = time.time()
        signal.setitimer(signal.ITIMER_REAL, lim)
        try:
            m = GPULogisticRegression(C=1.0, class_weight="balanced", max_iter=max_iter).fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]
            signal.setitimer(signal.ITIMER_REAL, 0)
        except FitTimeout:
            FIT_LOG.append({"status": "timeout", "attempt": attempt, "fit_seconds": time.time() - t, "n_train": len(ytr)})
            log(f"  !! 타임아웃 {lim:.0f}s attempt={attempt}")
            continue
        FIT_LOG.append({"status": "ok", "attempt": attempt, "fit_seconds": time.time() - t, "n_train": len(ytr),
                        "n_iter": int(m.n_iter_[0]), "converged": bool(m.converged_)})
        if len(FIT_LOG) % 25 == 0:
            heartbeat()
        return p, m.n_iter_[0]
    raise RuntimeError("fit 2회 타임아웃")


eng.fit_predict = fit_predict_logged


def nested_with_oof(X, y, groups, domain, track, ckpt_dir):
    """eng.nested_run과 같은 계산 + 바깥 fold 단위 체크포인트 + OOF·fold·선택 레이어 저장."""
    os.makedirs(ckpt_dir, exist_ok=True)
    R, K = eng.R, eng.OUTER_FOLDS
    pool = np.full((R, len(y)), np.nan); fold_id = np.full((R, len(y)), -1); layer_of = np.full((R, len(y)), -1)
    votes, per_rep = {}, []
    for r in range(R):
        seed = eng.seed_for(domain, track, f"nested{r}")
        folds = list(StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=seed).split(X[:, 0, :], y, groups))
        for k, (tr, te) in enumerate(folds):
            ck = os.path.join(ckpt_dir, f"r{r}_f{k}.npz")
            if os.path.exists(ck):
                z = np.load(ck); assert np.array_equal(z["te"], te)
                proba, best = z["proba"], int(z["best_layer"])
            else:
                best, best_score, inner = 0, -1, []
                for layer in range(eng.N_LAYERS):
                    auc, _ = eng.group_cv_auc_one_layer(X[tr][:, layer, :], y[tr], groups[tr], eng.INNER_FOLDS, seed + 1)
                    inner.append(np.nan if auc is None else auc)
                    if auc is not None and auc > best_score:
                        best_score, best = auc, layer
                proba, _ = eng.fit_predict(X[tr][:, best, :], y[tr], X[te][:, best, :])
                np.savez(ck, te=te, proba=proba, best_layer=best, inner_auc=np.array(inner))
                heartbeat(f"{domain}/{track} r{r}f{k}")
            votes[best] = votes.get(best, 0) + 1
            pool[r, te] = proba; fold_id[r, te] = k; layer_of[r, te] = best + 1
        ok = ~np.isnan(pool[r])
        per_rep.append(float(roc_auc_score(y[ok], pool[r, ok])))
        log(f"  [{domain}/{track}] r{r} AUC={per_rep[-1]:.4f}")
    return {"per_repeat_auc": per_rep, "mean_auc": float(np.mean(per_rep)), "sd_auc": float(np.std(per_rep)),
            "representative_layer": max(votes, key=votes.get) + 1, "layer_vote_counts": {int(k) + 1: v for k, v in votes.items()}}, \
        pool, fold_id, layer_of


def cis(pool, y, groups, domain, track):
    ilo, ihi = eng.bootstrap_ci(pool, y)
    clo, chi, inv, tot = cluster_auc_ci(y, pool, groups, eng.N_BOOT, [seed_of(domain, track, r, "cluster_boot") for r in range(pool.shape[0])])
    return {"item_ci": [ilo, ihi], "cluster_ci": [clo, chi], "cluster_invalid": inv, "cluster_total": tot,
            "n_groups_pos": int(len(set(groups[y == 1]))), "n_groups_neg": int(len(set(groups[y == 0]))),
            "significant_cluster_ci": bool(clo is not None and clo > 0.5)}


def baseline_auc(x, y, g):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    ok = ~np.isnan(x).any(axis=1)
    if ok.sum() < 20 or len(set(y[ok])) < 2:
        return None, float(ok.mean())
    X, yy, gg = x[ok], y[ok], g[ok]
    oof = np.full(len(yy), np.nan)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260827).split(X, yy, gg):
        if len(set(yy[tr])) < 2:
            continue
        oof[te] = GPULogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(X[tr], yy[tr]).predict_proba(X[te])[:, 1]
    k = ~np.isnan(oof)
    return (float(roc_auc_score(yy[k], oof[k])) if len(set(yy[k])) > 1 else None), float(ok.mean())


def strata_auc(y, pool, x, n_q=5):
    x = np.asarray(x, dtype=float); ok = ~np.isnan(x)
    if ok.sum() < 20:
        return None, "0/0"
    q = pd.qcut(x[ok], n_q, labels=False, duplicates="drop")
    reps, used = [], (0, 0)
    for r in range(pool.shape[0]):
        s, yy, a = pool[r][ok], y[ok], []
        for b in np.unique(q):
            m = q == b
            if yy[m].sum() >= 1 and (1 - yy[m]).sum() >= 1:
                a.append(roc_auc_score(yy[m], s[m]))
        used = (len(a), len(np.unique(q)))
        if a:
            reps.append(np.mean(a))
    return (float(np.mean(reps)) if reps else None), f"{used[0]}/{used[1]}"


def full_track(X, y, groups, meta, domain, track, out_dir, with_curve=True):
    """작업5 본분석: 곡선 + 중첩 + CI + V1~V3 + 베이스라인 + 층화."""
    out_json = os.path.join(out_dir, f"{domain}__{track}.json")
    if os.path.exists(out_json):
        log(f"[{domain}/{track}] 완료본 존재 - 스킵"); return json.load(open(out_json))
    t0 = time.time(); f0 = len(FIT_LOG)
    res = {"domain": domain, "track": track, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
    log(f"[{domain}/{track}] n_pos={res['n_pos']} n_neg={res['n_neg']} 시작")
    if with_curve:
        res["curve"] = eng.curve_run(X, y, groups, domain, track); heartbeat("curve")
    nr, pool, fold_id, layer_of = nested_with_oof(X, y, groups, domain, track, os.path.join(out_dir, "ckpt", f"{domain}__{track}"))
    res["nested"] = nr; res["ci"] = cis(pool, y, groups, domain, track)
    np.savez_compressed(os.path.join(out_dir, f"{domain}__{track}__oof.npz"), item_id=meta.item_id.to_numpy(), y=y,
                        entity_group=groups, y_score=pool, outer_fold=fold_id, layer=layer_of)
    L = nr["representative_layer"] - 1
    res["v1"] = eng.v1_label_shuffle(X, y, groups, L, domain, track)
    wc = meta.greedy_response_word_count.to_numpy(dtype=float)
    a, b = float(np.mean(wc[y == 1])), float(np.mean(wc[y == 0]))
    rel = abs(a - b) / max(a, b, 1e-9)
    res["v2"] = {"pos_wc": a, "neg_wc": b, "relative_diff": rel, "length_matched_auc": None}
    if rel > 0.15:  # step71 run_track과 같은 길이 매칭(최근접, 복원) + 3-fold 그룹 CV
        pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
        mn = [ni[np.argmin(np.abs(wc[ni] - wc[p]))] for p in pi]
        keep = np.concatenate([pi, np.array(mn)])
        res["v2"]["length_matched_auc"], _ = eng.group_cv_auc_one_layer(X[keep][:, L, :], y[keep], groups[keep], 3, eng.seed_for(domain, track, "v2fit"))
    res["v3"] = eng.v3_undersample(X, y, groups, L, domain, track)
    pop = meta.popularity_proxy.to_numpy(dtype=float)
    res["baseline"] = {}
    for name, x in [("popularity", pop), ("surface", meta[["name_length", "question_token_len"]].to_numpy(dtype=float)), ("length", wc)]:
        auc, cov = baseline_auc(x, y, groups); res["baseline"][name] = {"auc": auc, "coverage": cov}
    res["strata"] = {"length": strata_auc(y, pool, wc), "popularity": strata_auc(y, pool, pop)}
    fits = [f for f in FIT_LOG[f0:]]
    res["fits"] = {"n": len(fits), "timeouts": sum(f["status"] == "timeout" for f in fits),
                   "not_converged": sum(1 for f in fits if f["status"] == "ok" and not f["converged"])}
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(out_json, "w"), indent=2, default=str)
    log(f"[{domain}/{track}] 완료 AUC={nr['mean_auc']:.4f}±{nr['sd_auc']:.4f} 클러스터CI={res['ci']['cluster_ci']} L{nr['representative_layer']} {res['elapsed_seconds']}s")
    return res
