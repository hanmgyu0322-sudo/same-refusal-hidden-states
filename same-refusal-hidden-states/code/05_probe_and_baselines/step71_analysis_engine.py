# What this script makes: analysis engine: entity-grouped nested CV, layer curves, label-shuffle and undersampling checks. Used in the paper: Tables 3-5, S1-S4, Figure 3.
"""
step49 Phase3 — 분석 엔진. 동결된 벡터/라벨만 읽고, 트랙별로
곡선실행 + 중첩실행(레이어선택) + V1~V3 + 베이스라인 + T5 + T6을 계산해
results/{domain}__{track}.json에 저장한다(존재하면 스킵 = 체크포인트/재개).
GPU 로지스틱회귀(gpu_logreg.GPULogisticRegression) 사용(사다리4, 검증완료 step68).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

from gpu_logreg import GPULogisticRegression

FROZEN_DIR = "frozen"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
R = 5
INNER_FOLDS = 3
OUTER_FOLDS = 5
N_BOOT = 500
N_PERM = 1000
N_LAYERS = 32
HEARTBEAT = "heartbeat.txt"
STOP_FILE = "STOP"
PAUSE_FILE = "PAUSE"


def log(msg):
    print(f"[{time.time()-T0:8.1f}s] {msg}", flush=True)


T0 = time.time()


def heartbeat():
    with open(HEARTBEAT, "w") as f:
        f.write(str(time.time()))


def check_stop():
    if os.path.exists(STOP_FILE):
        log("STOP 파일 발견 - 안전 종료")
        sys.exit(0)
    while os.path.exists(PAUSE_FILE):
        log("PAUSE 파일 발견 - 대기 중...")
        time.sleep(30)


def seed_for(domain, track, repeat):
    h = hashlib.sha256(f"{domain}|{track}|{repeat}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def fit_predict(Xtr, ytr, Xte, max_iter=2000):
    m = GPULogisticRegression(C=1.0, class_weight="balanced", max_iter=max_iter)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m.n_iter_[0]


def group_cv_auc_one_layer(Xl, y, groups, n_splits, seed):
    try:
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(skf.split(Xl, y, groups))
    except ValueError:
        return None, None
    oof = np.full(len(y), np.nan)
    fold_aucs = []
    for tr, te in folds:
        if len(set(y[tr])) < 2:
            continue
        proba, _ = fit_predict(Xl[tr], y[tr], Xl[te])
        oof[te] = proba
        if len(set(y[te])) > 1:
            fold_aucs.append(roc_auc_score(y[te], proba))
    valid = ~np.isnan(oof)
    if valid.sum() < len(y) * 0.5 or len(set(y[valid])) < 2:
        return None, oof
    return roc_auc_score(y[valid], oof[valid]), oof


def curve_run(X, y, groups, domain, track):
    """32레이어 x R반복 그룹CV 평균 AUC -> Figure2 곡선."""
    layer_aucs = np.full((R, N_LAYERS), np.nan)
    for r in range(R):
        seed = seed_for(domain, track, f"curve{r}")
        for layer in range(N_LAYERS):
            auc, _ = group_cv_auc_one_layer(X[:, layer, :], y, groups, OUTER_FOLDS, seed)
            layer_aucs[r, layer] = auc if auc is not None else np.nan
        check_stop(); heartbeat()
    mean_auc = np.nanmean(layer_aucs, axis=0)
    sd_auc = np.nanstd(layer_aucs, axis=0)
    return {"layer_mean_auc": mean_auc.tolist(), "layer_sd_auc": sd_auc.tolist(),
            "legacy_max_auc": float(np.nanmax(mean_auc)), "legacy_max_layer": int(np.nanargmax(mean_auc)) + 1}


def nested_run(X, y, groups, domain, track):
    """중첩 그룹CV 레이어선택(선택편향 제거)."""
    all_oof = np.full(len(y), np.nan)
    per_repeat_auc = []
    layer_votes = {}
    for r in range(R):
        seed = seed_for(domain, track, f"nested{r}")
        try:
            outer = StratifiedGroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed)
            outer_folds = list(outer.split(X[:, 0, :], y, groups))
        except ValueError:
            return None
        oof_r = np.full(len(y), np.nan)
        for tr, te in outer_folds:
            inner_seed = seed + 1
            best_layer, best_score = 0, -1
            for layer in range(N_LAYERS):
                auc, _ = group_cv_auc_one_layer(X[tr][:, layer, :], y[tr], groups[tr], INNER_FOLDS, inner_seed)
                if auc is not None and auc > best_score:
                    best_score, best_layer = auc, layer
            layer_votes[best_layer] = layer_votes.get(best_layer, 0) + 1
            proba, _ = fit_predict(X[tr][:, best_layer, :], y[tr], X[te][:, best_layer, :])
            oof_r[te] = proba
            check_stop(); heartbeat()
        valid = ~np.isnan(oof_r)
        if len(set(y[valid])) > 1:
            per_repeat_auc.append(roc_auc_score(y[valid], oof_r[valid]))
        all_oof = oof_r if r == R - 1 else all_oof  # 마지막 반복 OOF를 대표로 bootstrap에 사용(아래서 R회분 풀링)
        if r == 0:
            oof_pool = np.full((R, len(y)), np.nan)
        oof_pool[r] = oof_r
    rep_layer = max(layer_votes, key=layer_votes.get) + 1
    return {"per_repeat_auc": per_repeat_auc, "mean_auc": float(np.mean(per_repeat_auc)),
            "sd_auc": float(np.std(per_repeat_auc)), "representative_layer": rep_layer,
            "layer_vote_counts": {int(k) + 1: v for k, v in layer_votes.items()},
            "oof_pool": oof_pool, "y": y}


def bootstrap_ci(oof_pool, y, n_boot=N_BOOT, seed=20260827):
    rng = np.random.RandomState(seed)
    aucs = []
    n = len(y)
    for r in range(oof_pool.shape[0]):
        oof = oof_pool[r]
        valid = ~np.isnan(oof)
        idx_valid = np.where(valid)[0]
        for _ in range(n_boot):
            bs = rng.choice(idx_valid, size=len(idx_valid), replace=True)
            if len(set(y[bs])) < 2:
                continue
            aucs.append(roc_auc_score(y[bs], oof[bs]))
    if not aucs:
        return None, None
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def v1_label_shuffle(X, y, groups, layer, domain, track, n_shuf=20):
    rng = np.random.RandomState(seed_for(domain, track, "v1"))
    aucs = []
    for i in range(n_shuf):
        y_shuf = y.copy(); rng.shuffle(y_shuf)
        auc, _ = group_cv_auc_one_layer(X[:, layer, :], y_shuf, groups, OUTER_FOLDS, seed_for(domain, track, f"v1_{i}"))
        if auc is not None:
            aucs.append(auc)
    mean_shuf = float(np.mean(aucs)) if aucs else None
    return {"mean_shuffled_auc": mean_shuf, "pass": (mean_shuf is not None and 0.45 <= mean_shuf <= 0.55)}


def v2_length_check(wc_pos, wc_neg, X, y, layer, pos_mask):
    mean_pos, mean_neg = float(np.nanmean(wc_pos)), float(np.nanmean(wc_neg))
    rel = abs(mean_pos - mean_neg) / max(mean_pos, mean_neg, 1e-9)
    result = {"pos_wc": mean_pos, "neg_wc": mean_neg, "relative_diff": rel, "length_matched_auc": None}
    if rel > 0.15:
        wc_all = np.where(pos_mask, wc_pos_full := np.full(len(y), np.nan), np.nan)  # placeholder, filled by caller
    return result


def v3_undersample(X, y, groups, layer, domain, track, n_seeds=5):
    aucs = []
    pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
    n_min = min(len(pos_idx), len(neg_idx))
    for s in range(n_seeds):
        rng = np.random.RandomState(seed_for(domain, track, f"v3_{s}"))
        p = rng.choice(pos_idx, n_min, replace=False); ng = rng.choice(neg_idx, n_min, replace=False)
        keep = np.concatenate([p, ng])
        auc, _ = group_cv_auc_one_layer(X[keep][:, layer, :], y[keep], groups[keep], OUTER_FOLDS,
                                          seed_for(domain, track, f"v3run_{s}"))
        if auc is not None:
            aucs.append(auc)
    return {"undersample_mean_auc": float(np.mean(aucs)) if aucs else None, "n_seeds": n_seeds}


def permutation_test(X, y, groups, layer, real_auc, domain, track, n_perm=N_PERM):
    rng = np.random.RandomState(seed_for(domain, track, "perm"))
    perm_aucs = []
    for i in range(n_perm):
        y_p = y.copy(); rng.shuffle(y_p)
        auc, _ = group_cv_auc_one_layer(X[:, layer, :], y_p, groups, min(OUTER_FOLDS, 3),
                                          seed_for(domain, track, f"perm_{i}"))
        if auc is not None:
            perm_aucs.append(auc)
    if not perm_aucs:
        return {"p_value": None, "n_perm_valid": 0}
    p = (np.sum(np.array(perm_aucs) >= real_auc) + 1) / (len(perm_aucs) + 1)
    return {"p_value": float(p), "n_perm_valid": len(perm_aucs), "min_p": 1 / (len(perm_aucs) + 1)}


def baseline_confound(df, y_mask_pos, y_mask_neg, groups):
    y = np.concatenate([np.ones(y_mask_pos.sum()), np.zeros(y_mask_neg.sum())]).astype(int)
    out = {}
    for feat_name, cols in [("popularity", ["popularity_proxy"]), ("surface", ["name_length", "question_token_len"])]:
        vals_pos = df.loc[y_mask_pos, cols].to_numpy(dtype=float)
        vals_neg = df.loc[y_mask_neg, cols].to_numpy(dtype=float)
        X = np.concatenate([vals_pos, vals_neg], axis=0)
        valid = ~np.isnan(X).any(axis=1)
        if valid.sum() < 20 or len(set(y[valid])) < 2:
            out[feat_name] = {"auc": None, "note": "데이터 부족/결측 다수 - 통제 불가", "coverage": float(valid.mean())}
            continue
        Xv, yv, gv = X[valid], y[valid], groups[valid]
        try:
            skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260827)
            oof = np.full(len(yv), np.nan)
            for tr, te in skf.split(Xv, yv, gv):
                if len(set(yv[tr])) < 2:
                    continue
                m = GPULogisticRegression(C=1.0, class_weight="balanced", max_iter=500)
                m.fit(Xv[tr], yv[tr])
                oof[te] = m.predict_proba(Xv[te])[:, 1]
            ok = ~np.isnan(oof)
            auc = roc_auc_score(yv[ok], oof[ok]) if len(set(yv[ok])) > 1 else None
        except Exception as e:
            auc = None
        out[feat_name] = {"auc": float(auc) if auc is not None else None, "coverage": float(valid.mean())}
    return out


TRACKS = {
    "T1": ("G2", "G1"), "T2": ("G2s", "G1"), "T3": ("G4", "G3"), "T3s": ("G4s", "G3"),
    "C1": ("K1", "G2"), "C2": ("K1", "G1"), "C3": ("K1", "G4"), "C4": ("K1", "G3"),
}


def get_mask(df, kind):
    gl = df["group_label"].to_numpy(); mc = df["match_count"].to_numpy()
    if kind == "K1":
        return gl == "K1"
    if kind == "G1":
        return gl == "G1"
    if kind == "G3":
        return gl == "G3"
    if kind == "G2":
        return gl == "G2"
    if kind == "G4":
        return gl == "G4"
    if kind == "G2s":
        return (gl == "G2") & (mc >= 4)
    if kind == "G4s":
        return (gl == "G4") & (mc >= 4)
    raise ValueError(kind)


def run_track(domain, track, df, vecs):
    out_path = os.path.join(RESULTS_DIR, f"{domain}__{track}.json")
    if os.path.exists(out_path):
        log(f"[{domain}/{track}] 이미 존재 - 스킵")
        return
    pos_kind, neg_kind = TRACKS[track]
    pos_mask = get_mask(df, pos_kind); neg_mask = get_mask(df, neg_kind)
    n_pos, n_neg = int(pos_mask.sum()), int(neg_mask.sum())
    result = {"domain": domain, "track": track, "n_pos": n_pos, "n_neg": n_neg}
    if n_pos < 10 or n_neg < 10:
        result["status"] = f"표본부족(n_pos={n_pos},n_neg={n_neg})"
        json.dump(result, open(out_path, "w"), indent=2, default=str)
        log(f"[{domain}/{track}] 표본부족(n_pos={n_pos},n_neg={n_neg}) - 기록만")
        return
    idx = np.where(pos_mask | neg_mask)[0]
    X = vecs[idx]
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(int)
    # idx는 pos_mask|neg_mask 순서(원본 순서 유지)이므로 y도 그 순서에 맞게 재구성
    y = np.where(pos_mask[idx], 1, 0).astype(int)
    groups = df["entity_group"].astype(str).to_numpy()[idx]
    wc = df["greedy_response_word_count"].to_numpy()[idx]

    log(f"[{domain}/{track}] n_pos={n_pos} n_neg={n_neg} 시작")
    t0 = time.time()
    result["note"] = "참고용(n<30)" if min(n_pos, n_neg) < 30 else "정상"

    cr = curve_run(X, y, groups, domain, track)
    result["curve"] = cr
    check_stop(); heartbeat()

    nr = nested_run(X, y, groups, domain, track)
    if nr is None:
        result["status"] = "그룹CV 분할 실패(그룹 다양성 부족)"
        json.dump(result, open(out_path, "w"), indent=2, default=str)
        log(f"[{domain}/{track}] 그룹CV 실패")
        return
    layer = nr["representative_layer"] - 1
    ci_lo, ci_hi = bootstrap_ci(nr["oof_pool"], y)
    result["nested"] = {k: v for k, v in nr.items() if k not in ("oof_pool", "y")}
    result["nested"]["ci_lo"] = ci_lo; result["nested"]["ci_hi"] = ci_hi
    result["nested"]["significant_ci"] = bool(ci_lo is not None and ci_lo > 0.5)

    v1 = v1_label_shuffle(X, y, groups, layer, domain, track)
    result["v1"] = v1
    wc_pos_mean, wc_neg_mean = float(np.nanmean(wc[y == 1])), float(np.nanmean(wc[y == 0]))
    rel = abs(wc_pos_mean - wc_neg_mean) / max(wc_pos_mean, wc_neg_mean, 1e-9)
    result["v2"] = {"pos_wc": wc_pos_mean, "neg_wc": wc_neg_mean, "relative_diff": rel}
    if rel > 0.15:
        # 길이 구간 매칭(단순 최근접 매칭) 후 재적합
        pos_i = np.where(y == 1)[0]; neg_i = np.where(y == 0)[0]
        rng = np.random.RandomState(seed_for(domain, track, "v2match"))
        matched_neg = []
        for pi in pos_i:
            j = neg_i[np.argmin(np.abs(wc[neg_i] - wc[pi]))]
            matched_neg.append(j)
        keep = np.concatenate([pos_i, np.array(matched_neg)])
        auc_lm, _ = group_cv_auc_one_layer(X[keep][:, layer, :], y[keep], groups[keep], min(OUTER_FOLDS, 3),
                                             seed_for(domain, track, "v2fit"))
        result["v2"]["length_matched_auc"] = auc_lm
    result["v3"] = v3_undersample(X, y, groups, layer, domain, track)

    if n_pos < 100:
        result["permutation"] = permutation_test(X, y, groups, layer, nr["mean_auc"], domain, track)

    result["baseline"] = baseline_confound(df.iloc[idx].reset_index(drop=True),
                                            pd.Series(y == 1).to_numpy(), pd.Series(y == 0).to_numpy(), groups)

    result["elapsed_seconds"] = round(time.time() - t0, 1)
    json.dump(result, open(out_path, "w"), indent=2, default=str)
    log(f"[{domain}/{track}] 완료 mean_auc={nr['mean_auc']:.4f} rep_layer={nr['representative_layer']} "
        f"CI=[{ci_lo},{ci_hi}] {time.time()-t0:.1f}s")


def main():
    domains = ["airport", "movie", "river", "city", "music"]  # 작은 도메인 먼저(파이프라인 문제 조기발견)
    for d in domains:
        df = pd.read_csv(os.path.join(FROZEN_DIR, f"frozen_{d}.csv"))
        vecs = np.load(os.path.join(FROZEN_DIR, "vectors", f"{d}.npy"), mmap_mode="r")
        for track in TRACKS:
            check_stop(); heartbeat()
            run_track(d, track, df, vecs)
    log("Phase3 Tier1 전체 트랙 완료")


if __name__ == "__main__":
    main()
