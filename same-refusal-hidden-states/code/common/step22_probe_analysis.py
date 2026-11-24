# What this script makes: helper functions imported by the pilot/expansion scripts (word counts, early probe utilities). Used in the paper: imported only.
"""
19단계_은닉벡터추출비교_지시서.md — 작업 B~D.
step21에서 뽑은 은닉벡터(v21_hidden_states_induced.h5 / _baseline.h5)로
비교1·2·3 각각 기준선x유도문별 레이어별 선형 프로브(로지스틱 회귀, 5-fold
교차검증 AUC)를 학습하고, V-1(라벨 섞기)·V-2(길이 통제)·V-3(유의성) 통제
검증을 수행한다.
"""

import json
import os
import time

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config_v21 import DATA_DIR

N_LAYERS = 32
CV_FOLDS = 5
SEED = 20260827
N_PERMUTATIONS = 20

SETS = [
    {"set_name": "a_p1", "baseline": "A", "induction": "P1"},
    {"set_name": "a_p2", "baseline": "A", "induction": "P2"},
    {"set_name": "a_p5", "baseline": "A", "induction": "P5"},
    {"set_name": "b_p1_p1", "baseline": "B_P1", "induction": "P1"},
    {"set_name": "b_p2_p2", "baseline": "B_P2", "induction": "P2"},
    {"set_name": "b_p5_p5", "baseline": "B_P5", "induction": "P5"},
]

BASELINE_RAW_FILE = {
    "A": "v21_neutral_baseline_a_raw.jsonl",
    "B_P1": "v21_neutral_baseline_b_p1_raw.jsonl",
    "B_P2": "v21_neutral_baseline_b_p2_raw.jsonl",
    "B_P5": "v21_neutral_baseline_b_p5_raw.jsonl",
}


def log(msg):
    print(msg, flush=True)


def fit_probe_layer(X_layer, y, seed=SEED, class_weight=None):
    """5-fold CV, out-of-fold 예측으로 AUC 계산. 반환: auc, fold별 auc 리스트."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    oof_pred = np.zeros(len(y), dtype=float)
    fold_aucs = []
    for train_idx, test_idx in skf.split(X_layer, y):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0, class_weight=class_weight)),
        ])
        pipe.fit(X_layer[train_idx], y[train_idx])
        proba = pipe.predict_proba(X_layer[test_idx])[:, 1]
        oof_pred[test_idx] = proba
        if len(set(y[test_idx])) > 1:
            fold_aucs.append(roc_auc_score(y[test_idx], proba))
    overall_auc = roc_auc_score(y, oof_pred) if len(set(y)) > 1 else 0.5
    return overall_auc, fold_aucs, oof_pred


def undersample(X, y, seed=SEED):
    rng = np.random.RandomState(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    n = min(len(idx0), len(idx1))
    sel0 = rng.choice(idx0, size=n, replace=False)
    sel1 = rng.choice(idx1, size=n, replace=False)
    sel = np.concatenate([sel0, sel1])
    rng.shuffle(sel)
    return X[sel], y[sel]


def run_all_layers(X, y, class_weight=None):
    rows = []
    for layer in range(N_LAYERS):
        auc, fold_aucs, _ = fit_probe_layer(X[:, layer, :], y, class_weight=class_weight)
        rows.append({"layer": layer + 1, "auc": round(auc, 4),
                     "auc_fold_std": round(float(np.std(fold_aucs)), 4) if fold_aucs else None})
    return pd.DataFrame(rows)


def run_shuffled_all_layers(X, y, seed=SEED):
    rng = np.random.RandomState(seed)
    y_shuf = y.copy()
    rng.shuffle(y_shuf)
    rows = []
    for layer in range(N_LAYERS):
        auc, _, _ = fit_probe_layer(X[:, layer, :], y_shuf, seed=seed)
        rows.append({"layer": layer + 1, "auc_shuffled": round(auc, 4)})
    return pd.DataFrame(rows)


def permutation_test_best_layer(X_best, y, real_auc, n_perm=N_PERMUTATIONS, seed=SEED):
    rng = np.random.RandomState(seed)
    perm_aucs = []
    for i in range(n_perm):
        y_perm = y.copy()
        rng.shuffle(y_perm)
        auc, _, _ = fit_probe_layer(X_best, y_perm, seed=seed + i + 1)
        perm_aucs.append(auc)
    perm_aucs = np.array(perm_aucs)
    p_value = (np.sum(perm_aucs >= real_auc) + 1) / (n_perm + 1)
    return perm_aucs, p_value


def bootstrap_ci(oof_pred, y, n_boot=1000, seed=SEED):
    rng = np.random.RandomState(seed)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        if len(set(y[idx])) < 2:
            continue
        boots.append(roc_auc_score(y[idx], oof_pred[idx]))
    boots = np.array(boots)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def length_matched_subsample(word_counts_pos, word_counts_neg, idx_pos, idx_neg, seed=SEED, n_bins=10):
    all_wc = np.concatenate([word_counts_pos, word_counts_neg])
    bins = np.quantile(all_wc, np.linspace(0, 1, n_bins + 1))
    bins[0] -= 1
    bins[-1] += 1
    bin_pos = np.digitize(word_counts_pos, bins)
    bin_neg = np.digitize(word_counts_neg, bins)
    rng = np.random.RandomState(seed)
    keep_pos, keep_neg = [], []
    for b in set(bin_pos.tolist()) | set(bin_neg.tolist()):
        p_idx = np.where(bin_pos == b)[0]
        n_idx = np.where(bin_neg == b)[0]
        k = min(len(p_idx), len(n_idx))
        if k == 0:
            continue
        keep_pos.extend(idx_pos[rng.choice(p_idx, size=k, replace=False)])
        keep_neg.extend(idx_neg[rng.choice(n_idx, size=k, replace=False)])
    return np.array(keep_pos, dtype=int), np.array(keep_neg, dtype=int)


def word_count_map_from_jsonl(path, field="response"):
    """
    [step47 작업1 수정] field 파라미터 추가. v21_induced_*_raw.jsonl류는 실제
    필드명이 "response"라 기존 기본값 그대로 정상 동작하지만,
    v21_behavior_labeled_35000.jsonl은 필드명이 "greedy_response"라 기존
    하드코딩("response")으로는 항상 0을 반환하는 버그가 있었다(도시 도메인
    V-2 검증 전체에 영향, best_auc/V-1/V-3는 무관). 호출부에서 파일에 맞는
    field를 명시하도록 수정(기본값은 기존 동작 유지 — 다른 호출부 회귀 방지).
    """
    m = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m[r["geonameid"]] = len(str(r.get(field, "")).split())
    return m


def load_induced_wc(set_name):
    path = os.path.join(DATA_DIR, f"v21_induced_{set_name}_raw.jsonl")
    return word_count_map_from_jsonl(path)


def analyze_comparison(comp_id, set_cfg, f_induced, f_baseline, baseline_wc_cache, induced_wc_cache, out_rows,
                        control_rows):
    set_name = set_cfg["set_name"]
    baseline_key = set_cfg["baseline"]
    induction_key = set_cfg["induction"]
    log(f"\n--- 비교{comp_id} | {set_name} (baseline={baseline_key}, induction={induction_key}) ---")

    if comp_id == 2:
        pos_h = f_induced[set_name]["G1"]["hidden"][:]
        pos_gid = f_induced[set_name]["G1"]["geonameid"][:]
        is_refusal = f_induced[set_name]["G1"]["baseline_is_refusal"][:]
        pos_h = pos_h[is_refusal]
        pos_gid = pos_gid[is_refusal]
        neg_h = f_baseline[set_name]["comp2_refusal"]["hidden"][:]
        neg_gid = f_baseline[set_name]["comp2_refusal"]["geonameid"][:]
        label_pos, label_neg = "induced_hallucination(G1,refusal origin)", "baseline_refusal"
    elif comp_id == 1:
        pos_h = f_induced[set_name]["G3"]["hidden"][:]
        pos_gid = f_induced[set_name]["G3"]["geonameid"][:]
        is_halluc = f_induced[set_name]["G3"]["baseline_is_hallucination"][:]
        pos_h = pos_h[is_halluc]
        pos_gid = pos_gid[is_halluc]
        neg_h = f_baseline[set_name]["comp1_hallucination"]["hidden"][:]
        neg_gid = f_baseline[set_name]["comp1_hallucination"]["geonameid"][:]
        label_pos, label_neg = "induced_still_hallucination(G3,halluc origin)", "baseline_spontaneous_hallucination"
    else:  # comp_id == 3
        pos_h = f_induced[set_name]["G1"]["hidden"][:]
        pos_gid = f_induced[set_name]["G1"]["geonameid"][:]
        neg_h = f_induced[set_name]["G3"]["hidden"][:]
        neg_gid = f_induced[set_name]["G3"]["geonameid"][:]
        label_pos, label_neg = "induced_hallucination(G1-origin)", "induced_hallucination(G3-origin)"

    n_pos, n_neg = len(pos_h), len(neg_h)
    log(f"  n_pos({label_pos})={n_pos}, n_neg({label_neg})={n_neg}")
    if n_pos < 10 or n_neg < 10:
        log("  ** 표본이 너무 작아(<10) 프로브 학습을 건너뜀 **")
        out_rows.append({"comparison": comp_id, "baseline": baseline_key, "induction": induction_key,
                          "layer": None, "auc": None, "note": "n<10, skipped",
                          "n_pos": n_pos, "n_neg": n_neg})
        return

    X = np.concatenate([pos_h, neg_h], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(int)

    class_weight_variants = [("class_weight_balanced", "balanced")]
    if comp_id == 3:
        pass  # 언더샘플 버전은 아래서 별도 처리

    real_df = run_all_layers(X, y, class_weight="balanced" if comp_id == 3 else None)
    real_df["comparison"] = comp_id
    real_df["baseline"] = baseline_key
    real_df["induction"] = induction_key
    real_df["n_pos"] = n_pos
    real_df["n_neg"] = n_neg
    real_df["class_balance_method"] = "class_weight_balanced" if comp_id == 3 else "none"
    for _, r in real_df.iterrows():
        out_rows.append(r.to_dict())

    best_row = real_df.loc[real_df["auc"].idxmax()]
    best_layer = int(best_row["layer"]) - 1
    best_auc = float(best_row["auc"])
    log(f"  최고 AUC={best_auc:.4f} (layer {best_layer + 1})")

    if comp_id == 3:
        Xu, yu = undersample(X, y)
        under_df = run_all_layers(Xu, yu, class_weight=None)
        under_df["comparison"] = comp_id
        under_df["baseline"] = baseline_key
        under_df["induction"] = induction_key
        under_df["n_pos"] = min(n_pos, n_neg)
        under_df["n_neg"] = min(n_pos, n_neg)
        under_df["class_balance_method"] = "undersample"
        for _, r in under_df.iterrows():
            out_rows.append(r.to_dict())
        best_under = under_df.loc[under_df["auc"].idxmax()]
        log(f"  [언더샘플] 최고 AUC={best_under['auc']:.4f} (layer {int(best_under['layer'])})")

    # ---------------- V-1: 라벨 섞기 통제 (전체 레이어) ----------------
    shuf_df = run_shuffled_all_layers(X, y)
    max_shuf_auc = float(shuf_df["auc_shuffled"].max())
    mean_shuf_auc = float(shuf_df["auc_shuffled"].mean())
    v1_pass = abs(mean_shuf_auc - 0.5) < 0.1
    log(f"  V-1 라벨섞기: 평균AUC={mean_shuf_auc:.4f}, 최고AUC={max_shuf_auc:.4f} -> "
        f"{'PASS(우연수준)' if v1_pass else 'FAIL(우연수준 아님, 누수 의심)'}")

    # ---------------- V-2: 응답 길이 통제 ----------------
    if comp_id == 3:
        wc_map = induced_wc_cache[set_name]
        wc_pos = np.array([wc_map.get(int(g), np.nan) for g in pos_gid])
        wc_neg = np.array([wc_map.get(int(g), np.nan) for g in neg_gid])
    else:
        wc_map_ind = induced_wc_cache[set_name]
        wc_map_base = baseline_wc_cache[baseline_key]
        wc_pos = np.array([wc_map_ind.get(int(g), np.nan) for g in pos_gid])
        wc_neg = np.array([wc_map_base.get(int(g), np.nan) for g in neg_gid])
    mean_pos, mean_neg = float(np.nanmean(wc_pos)), float(np.nanmean(wc_neg))
    rel_diff = abs(mean_pos - mean_neg) / max(mean_pos, mean_neg, 1e-9)
    log(f"  V-2 응답 길이: pos평균={mean_pos:.1f}단어, neg평균={mean_neg:.1f}단어, 상대차이={rel_diff:.1%}")

    length_matched_auc = None
    if rel_diff > 0.15:
        idx_pos_arr = np.arange(n_pos)
        idx_neg_arr = np.arange(n_neg)
        kp, kn = length_matched_subsample(wc_pos, wc_neg, idx_pos_arr, idx_neg_arr)
        if len(kp) >= 10 and len(kn) >= 10:
            X_lm = np.concatenate([pos_h[kp], neg_h[kn]], axis=0).astype(np.float32)
            y_lm = np.concatenate([np.ones(len(kp)), np.zeros(len(kn))]).astype(int)
            lm_auc, _, _ = fit_probe_layer(X_lm[:, best_layer, :], y_lm,
                                            class_weight="balanced" if comp_id == 3 else None)
            length_matched_auc = round(lm_auc, 4)
            log(f"    -> 길이 차이 15% 초과, 길이매칭 부분표본(n={len(kp)+len(kn)}) 재학습: "
                f"best layer AUC={lm_auc:.4f} (원래 {best_auc:.4f})")
        else:
            log("    -> 길이 차이 크지만 매칭 가능한 표본이 부족해 재학습 생략")

    # ---------------- V-3: 실제 AUC vs 우연수준 유의성 ----------------
    _, _, oof_best = fit_probe_layer(X[:, best_layer, :], y,
                                      class_weight="balanced" if comp_id == 3 else None)
    ci_lo, ci_hi = bootstrap_ci(oof_best, y)
    perm_aucs, p_value = permutation_test_best_layer(X[:, best_layer, :], y, best_auc)
    log(f"  V-3 유의성: 부트스트랩 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}], 순열검정 p={p_value:.4f} "
        f"(순열 {N_PERMUTATIONS}회 평균 AUC={perm_aucs.mean():.4f})")

    control_rows.append({
        "comparison": comp_id, "baseline": baseline_key, "induction": induction_key,
        "n_pos": n_pos, "n_neg": n_neg, "best_layer": best_layer + 1, "best_auc": best_auc,
        "V1_shuffled_mean_auc": round(mean_shuf_auc, 4), "V1_shuffled_max_auc": round(max_shuf_auc, 4),
        "V1_pass": v1_pass,
        "V2_pos_mean_wordcount": round(mean_pos, 2), "V2_neg_mean_wordcount": round(mean_neg, 2),
        "V2_relative_diff": round(rel_diff, 4), "V2_length_matched_auc": length_matched_auc,
        "V3_bootstrap_ci_lo": round(ci_lo, 4), "V3_bootstrap_ci_hi": round(ci_hi, 4),
        "V3_permutation_p_value": round(p_value, 4),
        "V3_significant": bool(p_value < 0.05 and ci_lo > 0.5),
    })


def main():
    t0 = time.time()
    induced_path = os.path.join(DATA_DIR, "v21_hidden_states_induced.h5")
    baseline_path = os.path.join(DATA_DIR, "v21_hidden_states_baseline.h5")

    log("응답 길이(단어수) 캐시 로딩...")
    baseline_wc_cache = {k: word_count_map_from_jsonl(os.path.join(DATA_DIR, v))
                          for k, v in BASELINE_RAW_FILE.items()}
    induced_wc_cache = {s["set_name"]: load_induced_wc(s["set_name"]) for s in SETS}

    comp1_rows, comp2_rows, comp3_rows = [], [], []
    control_rows = []

    with h5py.File(induced_path, "r") as f_induced, h5py.File(baseline_path, "r") as f_baseline:
        for comp_id, out_rows in [(1, comp1_rows), (2, comp2_rows), (3, comp3_rows)]:
            log(f"\n{'='*70}\n비교{comp_id} 시작\n{'='*70}")
            for set_cfg in SETS:
                analyze_comparison(comp_id, set_cfg, f_induced, f_baseline,
                                    baseline_wc_cache, induced_wc_cache, out_rows, control_rows)

    for comp_id, rows, fname in [(1, comp1_rows, "v21_probe_comparison1_results.csv"),
                                  (2, comp2_rows, "v21_probe_comparison2_results.csv"),
                                  (3, comp3_rows, "v21_probe_comparison3_results.csv")]:
        df = pd.DataFrame(rows)
        path = os.path.join(DATA_DIR, fname)
        df.to_csv(path, index=False)
        log(f"저장: {path} ({len(df)}행)")

    control_df = pd.DataFrame(control_rows)
    control_path = os.path.join(DATA_DIR, "v21_probe_control_report.txt")
    with open(control_path, "w", encoding="utf-8") as f:
        json.dump(control_df.to_dict(orient="records"), f, ensure_ascii=False, indent=2, default=str)
    log(f"저장: {control_path}")

    # ---------------- 종합: A vs B 결론 일치 여부 ----------------
    log("\n=== 기준선 A vs B 결론 일치 여부 ===")
    agreement_rows = []
    for comp_id in [1, 2, 3]:
        for induction in ["P1", "P2", "P5"]:
            a_row = control_df[(control_df.comparison == comp_id) & (control_df.baseline == "A")
                                & (control_df.induction == induction)]
            b_key = f"B_{induction}"
            b_row = control_df[(control_df.comparison == comp_id) & (control_df.baseline == b_key)
                                & (control_df.induction == induction)]
            if len(a_row) == 0 or len(b_row) == 0:
                continue
            a_sig = bool(a_row.iloc[0]["V3_significant"])
            b_sig = bool(b_row.iloc[0]["V3_significant"])
            agreement_rows.append({
                "comparison": comp_id, "induction": induction,
                "A_best_auc": a_row.iloc[0]["best_auc"], "A_significant": a_sig,
                "B_best_auc": b_row.iloc[0]["best_auc"], "B_significant": b_sig,
                "agree": a_sig == b_sig,
            })
            log(f"  비교{comp_id}/{induction}: A(AUC={a_row.iloc[0]['best_auc']:.4f}, sig={a_sig}) vs "
                f"B(AUC={b_row.iloc[0]['best_auc']:.4f}, sig={b_sig}) -> {'일치' if a_sig==b_sig else '불일치'}")

    total_time = time.time() - t0
    summary_path = os.path.join(DATA_DIR, "v21_probe_summary_report.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "ab_agreement": agreement_rows,
            "control_summary": control_df.to_dict(orient="records"),
            "total_time_seconds": round(total_time, 1),
        }, f, ensure_ascii=False, indent=2, default=str)
    log(f"저장: {summary_path}")
    log(f"\n총 실행 시간: {total_time:.1f}초")


if __name__ == "__main__":
    main()
