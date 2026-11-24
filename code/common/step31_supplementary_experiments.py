# What this script makes: shared generation helpers: load_model, chat prompt, batched generation. Used in the paper: all generation stages.
"""
step25_supplementary_experiments.md — 작업 A(교차 전이)·B(K=1 대조 확장)·
C(그라데이션 확장)·D(정답 전환율 종합 비교).

기존 데이터(35000/26229/20000/732 규모 각 도메인 산출물)만 재사용한다.
새 프롬프트 생성이나 K판정 재실행은 하지 않는다 — 모든 은닉벡터는
"무프롬프트(질문만)" teacher-forcing 방식으로 신규 추출한다(생성 없음,
순수 forward pass). 도시는 19~20단계에서 이미 저장해 둔 은닉벡터(h5)를
그대로 재사용해 추가 추출이 필요 없다.

§0.1 캡핑 규칙: 프로브 학습(로지스틱 회귀 적합)에 쓰는 각 클래스 표본이
2,000개를 넘으면 SEED=20260827로 무작위 캡핑한다. 캡핑은 "학습"에만
적용하고, 그라데이션(작업C) 평가나 표본 크기 보고에는 원본 크기를 그대로 쓴다.

[설계 선택] 24단계 등 이전 산출물은 학습된 프로브 객체(pickle 등)를
저장해두지 않았다(AUC 결과표만 저장). 따라서 "이미 학습된 프로브를 그대로
불러온다"는 지시서 문구는, 같은 데이터·같은 절차로 G1vG2 은닉벡터에서
다시 적합(fit)하되 그 데이터에는 G3vG4를 절대 섞지 않는 방식으로 구현한다
(적합은 G1vG2로만, 시험은 G3vG4로만 — 원칙은 그대로 지킴).
"""

import os

# [실측] 이 서버는 코어 32개 — numpy/BLAS와 torch가 각자 전체 코어를 스레드로
# 잡으려 하면 로지스틱 회귀 다중 적합(32레이어x5-fold) 시 스레드 과다경합으로
# 사실상 멈추는 현상 확인(§0.1 사고의 원인과 동일 계열, step27b 지시서 참고).
# numpy/torch/sklearn import 이전에 반드시 설정해야 효과가 있다.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import time
from collections import Counter

import h5py
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config_v21 import MODEL, BATCH_GREEDY, DATA_DIR
import step22_probe_analysis as probe_mod
from step22_probe_analysis import (
    run_all_layers, run_shuffled_all_layers, permutation_test_best_layer,
    bootstrap_ci, length_matched_subsample,
)
from step29_geo_domain_expansion import DOMAINS as GEO_DOMAINS, prepare_new_pool

SEED = 20260827
MAX_PER_CLASS = 2000
N_LAYERS = 32
MUSIC_QUESTION = "Who is the artist of the song '{item}'?"

t_script0 = time.time()
timing = {}


def log(msg):
    elapsed = time.time() - t_script0
    print(f"[{elapsed:8.1f}s] {msg}", flush=True)


# 22/24/30단계에서 대용량 표본 시 로지스틱 회귀 수렴이 오래 걸린 사고가 있었음
# (§0.1). 캡핑 규칙과 함께 max_iter를 낮춰 이중으로 안전장치를 둔다.
def fast_fit_probe_layer(X_layer, y, seed=SEED, class_weight=None):
    skf = StratifiedKFold(n_splits=probe_mod.CV_FOLDS, shuffle=True, random_state=seed)
    oof_pred = np.zeros(len(y), dtype=float)
    fold_aucs = []
    for train_idx, test_idx in skf.split(X_layer, y):
        pipe = Pipeline([("scaler", StandardScaler()),
                          ("clf", LogisticRegression(max_iter=300, C=1.0, class_weight=class_weight))])
        pipe.fit(X_layer[train_idx], y[train_idx])
        proba = pipe.predict_proba(X_layer[test_idx])[:, 1]
        oof_pred[test_idx] = proba
        if len(set(y[test_idx])) > 1:
            fold_aucs.append(roc_auc_score(y[test_idx], proba))
    overall_auc = roc_auc_score(y, oof_pred) if len(set(y)) > 1 else 0.5
    return overall_auc, fold_aucs, oof_pred


probe_mod.fit_probe_layer = fast_fit_probe_layer
from step22_probe_analysis import fit_probe_layer  # noqa: E402  (패치 이후 재-import)


# ===========================================================================
# 공통 유틸리티
# ===========================================================================
def load_model():
    log("모델 로딩 시작 (fp16)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
    model.eval()
    log(f"모델 로딩 완료 ({time.time() - t0:.1f}초)")
    return model, tokenizer


def build_prompt(tokenizer, question_template, item):
    question = question_template.format(item=item)
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def extract_hidden_batch(model, tokenizer, prompts):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model(**enc, output_hidden_states=True)
    layer_vecs = [h[:, -1, :].to(torch.float16).cpu().numpy() for h in out.hidden_states[1:]]
    return np.stack(layer_vecs, axis=1)


def extract_for(model, tokenizer, item_lookup, ids, question_template, log_prefix=""):
    ids = list(ids)
    if not ids:
        return np.zeros((0, N_LAYERS, 4096), dtype=np.float16)
    vecs = []
    t0 = time.time()
    for start in range(0, len(ids), BATCH_GREEDY):
        chunk = ids[start:start + BATCH_GREEDY]
        items = [item_lookup[i] for i in chunk]
        prompts = [build_prompt(tokenizer, question_template, it) for it in items]
        vecs.append(extract_hidden_batch(model, tokenizer, prompts))
        done = min(start + BATCH_GREEDY, len(ids))
        if done % (BATCH_GREEDY * 100) == 0 or done == len(ids):
            log(f"    [{log_prefix}] {done}/{len(ids)} 경과={time.time()-t0:.1f}s")
    return np.concatenate(vecs, axis=0)


def cap_indices(n, seed=SEED, max_n=MAX_PER_CLASS):
    """n개 중 max_n개로 캡핑할 인덱스(정렬됨). n<=max_n이면 전체."""
    if n <= max_n:
        return np.arange(n)
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))


def build_match_counts(df):
    """behavior=='correct' 행에서 idx별 고유 prompt_id 개수(dict, 기본 0)."""
    if len(df) == 0:
        return {}
    sub = df[df["behavior"] == "correct"]
    return sub.groupby("idx")["prompt_id"].nunique().to_dict()


# ===========================================================================
# 도메인별 G1(combined)/G3(combined) 풀 + match_count 재구성
# (24/29/30단계 산출물을 재집계 — 새 생성 없음)
# ===========================================================================
def load_pools_city():
    """도시: 19~20단계에서 이미 저장된 은닉벡터(h5)를 그대로 재사용."""
    meta = json.load(open(os.path.join(DATA_DIR, "v21_multicompare_groups_meta.json"), encoding="utf-8"))
    pre = h5py.File(os.path.join(DATA_DIR, "v21_hidden_states_preinduction.h5"), "r")
    g3g4 = h5py.File(os.path.join(DATA_DIR, "v21_g3g4_city_hidden.h5"), "r")
    k1_h5 = h5py.File(os.path.join(DATA_DIR, "v21_hidden_states_k1.h5"), "r")

    g1_clean_h = pre["clean_sample"]["hidden"][:]
    g1_clean_ids = pre["clean_sample"]["geonameid"][:].tolist()
    g1_clean_n_full = meta["clean_ids_all_n"]  # 실제 전체 크기(참고용, 저장본은 이미 high_conf 크기로 표본화됨)

    bucket_h, bucket_mc = [], []
    for k in [1, 2, 3, 4, 5]:
        h = pre[f"bucket_{k}"]["hidden"][:]
        bucket_h.append(h)
        bucket_mc.extend([k] * len(h))
    g2_lenient_h = np.concatenate(bucket_h, axis=0) if bucket_h else np.zeros((0, N_LAYERS, 4096), dtype=np.float16)
    g2_match_count = np.array(bucket_mc, dtype=int)

    g3_all_h = g3g4["hidden"][:]
    g3_match_count = g3g4["match_count"][:]

    k1_h = k1_h5["k1_sample"]["hidden"][:]

    # [step47 작업1 수정] 이 파일의 실제 필드명은 "greedy_response"(기존 기본값 "response"로는 항상 0 반환하던 버그)
    behavior_wc = probe_mod.word_count_map_from_jsonl(os.path.join(DATA_DIR, "v21_behavior_labeled_35000.jsonl"),
                                                        field="greedy_response")
    slick_wc = {}
    with open(os.path.join(DATA_DIR, "v21_slick_raw_35000.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            slick_wc[r["geonameid"]] = len(str(r.get("greedy_response", "")).split())

    wc_g1_clean = np.array([behavior_wc.get(int(g), np.nan) for g in g1_clean_ids])
    bucket_gids = np.concatenate([pre[f"bucket_{k}"]["geonameid"][:] for k in [1, 2, 3, 4, 5]])
    wc_g2 = np.array([behavior_wc.get(int(g), np.nan) for g in bucket_gids])
    wc_k1 = np.array([slick_wc.get(int(g), np.nan) for g in k1_h5["k1_sample"]["geonameid"][:]])

    pre.close(); g3g4.close(); k1_h5.close()

    return {
        "domain": "city",
        "g1_clean_h": g1_clean_h, "g1_clean_n_full": g1_clean_n_full, "wc_g1_clean": wc_g1_clean,
        "g2_h": g2_lenient_h, "g2_match_count": g2_match_count, "wc_g2": wc_g2,
        "g3_h": g3_all_h, "g3_match_count": g3_match_count,
        "k1_h": k1_h, "wc_k1": wc_k1,
    }


def load_pools_river_airport(model, tokenizer, domain_name):
    cfg = GEO_DOMAINS[domain_name]
    question = cfg["question"]

    old_slick = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_slick_raw.jsonl"), lines=True)
    old_groups = pd.read_csv(os.path.join(DATA_DIR, f"domain_{domain_name}_groups.csv"))
    old_induced = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_raw.jsonl"), lines=True)
    induced_g1_new = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g1_new.jsonl"), lines=True)
    induced_g3_all = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g3_all.jsonl"), lines=True)

    g1_old = old_groups[old_groups["group"] == "G1"]["idx"].tolist()
    g3_old = old_groups[old_groups["group"] == "G3"]["idx"].tolist()
    old_item_lookup = old_slick.set_index("idx")["item"].to_dict()
    old_wc_lookup = old_slick.set_index("idx")["greedy_response"].apply(lambda x: len(str(x).split())).to_dict()

    log(f"[{domain_name}] 신규 후보 풀 재구성 중 (prepare_new_pool, SEED={SEED} 고정 재현)...")
    new_pool = prepare_new_pool(domain_name, cfg)
    new_item_lookup = dict(zip(new_pool["idx"], new_pool["item"]))
    all_item_lookup = {**old_item_lookup, **new_item_lookup}

    g1_new = induced_g1_new["idx"].unique().tolist()
    g3_new = [i for i in induced_g3_all["idx"].unique().tolist() if i not in set(g3_old)]
    g1_combined = g1_old + g1_new
    g3_combined = g3_old + g3_new
    log(f"[{domain_name}] G1={len(g1_combined)}(구{len(g1_old)}+신{len(g1_new)}), "
        f"G3={len(g3_combined)}(구{len(g3_old)}+신{len(g3_new)})")

    match_g1_old = build_match_counts(old_induced)
    match_g1_new = build_match_counts(induced_g1_new)
    g1_old_set = set(g1_old)
    match_g1 = {i: (match_g1_old.get(i, 0) if i in g1_old_set else match_g1_new.get(i, 0)) for i in g1_combined}
    match_g3 = build_match_counts(induced_g3_all)
    match_g3 = {i: match_g3.get(i, 0) for i in g3_combined}

    log(f"[{domain_name}] G1 은닉벡터 추출 ({len(g1_combined)}개)...")
    g1_h = extract_for(model, tokenizer, all_item_lookup, g1_combined, question, f"{domain_name}-G1")
    log(f"[{domain_name}] G3 은닉벡터 추출 ({len(g3_combined)}개)...")
    g3_h = extract_for(model, tokenizer, all_item_lookup, g3_combined, question, f"{domain_name}-G3")

    mc1 = np.array([match_g1[i] for i in g1_combined])
    mc3 = np.array([match_g3[i] for i in g3_combined])
    is_g1_clean = mc1 == 0
    is_g2 = mc1 >= 1
    is_g3_clean = mc3 == 0
    is_g4 = mc3 >= 1

    wc1 = np.array([old_wc_lookup.get(i, np.nan) for i in g1_combined])  # 신규분 응답 길이 미보존(29단계 산출물 한계)

    k1_pool = old_slick[old_slick["k_category"] == "HighlyKnown"].reset_index(drop=True)
    log(f"[{domain_name}] K=1 풀={len(k1_pool)}개 (500 파일럿 규모만 보존됨 — 확장분 K판정 원본 미보존)")
    k1_ids = k1_pool["idx"].tolist()
    k1_item_lookup = k1_pool.set_index("idx")["item"].to_dict()
    k1_h = extract_for(model, tokenizer, k1_item_lookup, k1_ids, question, f"{domain_name}-K1")
    wc_k1 = k1_pool["greedy_response"].apply(lambda x: len(str(x).split())).to_numpy()

    return {
        "domain": domain_name,
        "g1_clean_h": g1_h[is_g1_clean], "g1_clean_n_full": int(is_g1_clean.sum()), "wc_g1_clean": wc1[is_g1_clean],
        "g2_h": g1_h[is_g2], "g2_match_count": mc1[is_g2], "wc_g2": wc1[is_g2],
        "g3_h": g3_h, "g3_match_count": mc3,
        "k1_h": k1_h, "wc_k1": wc_k1,
        "_n_g3_clean_full": int(is_g3_clean.sum()), "_n_g4_full": int(is_g4.sum()),
    }


def load_pools_music(model, tokenizer):
    domain_name = "music"
    full_slick = pd.read_json(os.path.join(DATA_DIR, "domain_music_slick_raw_expanded.jsonl"), lines=True)
    old_groups = pd.read_csv(os.path.join(DATA_DIR, "domain_music_groups.csv"))
    old_induced = pd.read_json(os.path.join(DATA_DIR, "domain_music_induced_raw.jsonl"), lines=True)
    induced_new = pd.read_json(os.path.join(DATA_DIR, "domain_music_induced_expanded.jsonl"), lines=True)
    g3_induced = pd.read_json(os.path.join(DATA_DIR, "domain_music_g3_induced_raw.jsonl"), lines=True)

    item_lookup = full_slick.set_index("idx")["item"].to_dict()
    wc_lookup = full_slick.set_index("idx")["greedy_response"].apply(lambda x: len(str(x).split())).to_dict()

    # [주의] idx<500(구 500파일럿) 행은 domain_music_slick_raw_expanded.jsonl에
    # behavior가 NaN으로 남아있음(step27에서 신규분만 behavior를 채움).
    # G1은 step27b와 동일하게 groups.csv(구) + 신규분(behavior 필터)을 합쳐 재구성한다.
    # G3(작업A 시험셋)은 이미 24단계(step30) 산출물이 배포·보고된 기준과 동일하게
    # full_slick 직접 필터(구 40개 미포함, 2099개)를 그대로 유지해 기존 결과와 일치시킨다.
    g1_old_set = set(old_groups[old_groups["group"] == "G1"]["idx"].tolist())
    new_only = full_slick[full_slick["idx"] >= 500]
    g1_new = new_only[(new_only["k_category"] == "Unknown") & (new_only["behavior"] == "refusal")]["idx"].tolist()
    g1_combined = list(g1_old_set) + g1_new
    g3_combined = full_slick[(full_slick["k_category"] == "Unknown") & (full_slick["behavior"] == "hallucination")]["idx"].tolist()
    log(f"[{domain_name}] G1={len(g1_combined)}(구{len(g1_old_set)}+신{len(g1_new)}, step27b 기준 14504와 대조), "
        f"G3={len(g3_combined)}(step30 산출물 기준 2099와 대조)")

    match_g1_old = build_match_counts(old_induced)
    match_g1_new = build_match_counts(induced_new)
    match_g1 = {i: (match_g1_old.get(i, 0) if i in g1_old_set else match_g1_new.get(i, 0)) for i in g1_combined}
    match_g3 = build_match_counts(g3_induced)
    match_g3 = {i: match_g3.get(i, 0) for i in g3_combined}

    log(f"[{domain_name}] G1 은닉벡터 추출 ({len(g1_combined)}개)...")
    g1_h = extract_for(model, tokenizer, item_lookup, g1_combined, MUSIC_QUESTION, f"{domain_name}-G1")
    log(f"[{domain_name}] G3 은닉벡터 추출 ({len(g3_combined)}개)...")
    g3_h = extract_for(model, tokenizer, item_lookup, g3_combined, MUSIC_QUESTION, f"{domain_name}-G3")

    mc1 = np.array([match_g1[i] for i in g1_combined])
    mc3 = np.array([match_g3[i] for i in g3_combined])
    is_g1_clean = mc1 == 0
    is_g2 = mc1 >= 1
    is_g3_clean = mc3 == 0
    is_g4 = mc3 >= 1
    wc1 = np.array([wc_lookup.get(i, np.nan) for i in g1_combined])

    k1_pool = full_slick[full_slick["k_category"] == "HighlyKnown"].reset_index(drop=True)
    log(f"[{domain_name}] K=1 풀={len(k1_pool)}개")
    k1_ids = k1_pool["idx"].tolist()
    k1_h = extract_for(model, tokenizer, item_lookup, k1_ids, MUSIC_QUESTION, f"{domain_name}-K1")
    wc_k1 = k1_pool["greedy_response"].apply(lambda x: len(str(x).split())).to_numpy()

    return {
        "domain": domain_name,
        "g1_clean_h": g1_h[is_g1_clean], "g1_clean_n_full": int(is_g1_clean.sum()), "wc_g1_clean": wc1[is_g1_clean],
        "g2_h": g1_h[is_g2], "g2_match_count": mc1[is_g2], "wc_g2": wc1[is_g2],
        "g3_h": g3_h, "g3_match_count": mc3,
        "k1_h": k1_h, "wc_k1": wc_k1,
        "_n_g3_clean_full": int(is_g3_clean.sum()), "_n_g4_full": int(is_g4.sum()),
    }


# ===========================================================================
# 작업 A: 교차 전이 (G1vG2로 적합, G3vG4로만 시험)
# ===========================================================================
def cap_report(name, n_full, n_capped, cap_rows):
    cap_rows.append({"group": name, "n_full": n_full, "n_capped": n_capped, "capped": n_full > n_capped})


def cross_transfer(pool, cap_rows):
    domain = pool["domain"]
    g1_h, g2_h = pool["g1_clean_h"], pool["g2_h"]
    n1_full, n2_full = len(g1_h), len(g2_h)
    idx1 = cap_indices(n1_full); idx2 = cap_indices(n2_full)
    cap_report(f"{domain}/G1_clean(train)", n1_full, len(idx1), cap_rows)
    cap_report(f"{domain}/G2_lenient(train)", n2_full, len(idx2), cap_rows)

    X_train = np.concatenate([g1_h[idx1], g2_h[idx2]], axis=0).astype(np.float32)
    y_train = np.concatenate([np.zeros(len(idx1)), np.ones(len(idx2))]).astype(int)

    log(f"[{domain}] 작업A: G1vG2 32레이어 CV 스윕 (n={len(y_train)})...")
    t0 = time.time()
    cv_df = run_all_layers(X_train, y_train, class_weight="balanced")
    best_row = cv_df.loc[cv_df["auc"].idxmax()]
    best_layer = int(best_row["layer"]) - 1
    indomain_auc = float(best_row["auc"])
    log(f"[{domain}] G1vG2 in-domain AUC={indomain_auc:.4f} (layer {best_layer+1}), {time.time()-t0:.1f}s")

    pipe = Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"))])
    pipe.fit(X_train[:, best_layer, :], y_train)

    g3_h, g4_mc = pool["g3_h"], pool["g3_match_count"]
    is_g3_clean = g4_mc == 0
    is_g4 = g4_mc >= 1
    n3_full, n4_full = int(is_g3_clean.sum()), int(is_g4.sum())
    idx3 = cap_indices(n3_full); idx4 = cap_indices(n4_full)
    cap_report(f"{domain}/G3_clean(test)", n3_full, len(idx3), cap_rows)
    cap_report(f"{domain}/G4_lenient(test)", n4_full, len(idx4), cap_rows)

    g3_clean_h = g3_h[is_g3_clean][idx3]
    g4_h = g3_h[is_g4][idx4]
    X_test = np.concatenate([g3_clean_h, g4_h], axis=0).astype(np.float32)[:, best_layer, :]
    y_test = np.concatenate([np.zeros(len(idx3)), np.ones(len(idx4))]).astype(int)

    transfer_auc = None
    note = ""
    if len(set(y_test)) < 2 or len(y_test) < 2:
        note = "G3vG4 표본 부족(단일 클래스이거나 n<2) — AUC 계산 불가"
        log(f"[{domain}] 작업A 전이 시험: {note}")
    else:
        proba = pipe.predict_proba(X_test)[:, 1]
        transfer_auc = float(roc_auc_score(y_test, proba))
        if min(np.bincount(y_test)) < 10:
            note = f"양성/음성 표본 중 하나가 10 미만(n_pos={int(y_test.sum())}, n_neg={int((1-y_test).sum())}) — 참고용"
        log(f"[{domain}] 작업A 전이 시험 AUC={transfer_auc:.4f} (n_pos={int(y_test.sum())}, n_neg={int((1-y_test).sum())}) {note}")

    if transfer_auc is None:
        interp = "판정불가(표본부족)"
    elif abs(transfer_auc - 0.5) < abs(transfer_auc - indomain_auc):
        interp = "전이 안됨(우연수준에 가까움) -> 거절/환각 계열이 다른 신호 체계라는 기존 해석 재지지"
    else:
        interp = "전이 됨(원래 AUC에 근접) -> 신호가 출신과 무관하게 공통적, 기존 해석 재검토 필요"

    result = {
        "domain": domain, "n_g1_clean_full": n1_full, "n_g1_clean_capped": len(idx1),
        "n_g2_full": n2_full, "n_g2_capped": len(idx2),
        "n_g3_clean_full": n3_full, "n_g4_full": n4_full,
        "best_layer": best_layer + 1, "g1vg2_indomain_auc": indomain_auc,
        "g3vg4_transfer_auc": transfer_auc, "note": note, "interpretation": interp,
    }
    return result, pipe, best_layer


# ===========================================================================
# 작업 B: K=1 대조 (C1: K1 vs G2lenient, C2: K1 vs G1clean) + V1~V3
# ===========================================================================
def analyze_pair(pos_h_full, neg_h_full, wc_pos_full, wc_neg_full, label, cap_rows):
    n_pos_full, n_neg_full = len(pos_h_full), len(neg_h_full)
    if n_pos_full < 10 or n_neg_full < 10:
        log(f"  [{label}] 표본 부족(pos={n_pos_full}, neg={n_neg_full}) — 프로브 학습 생략")
        return {"tag": label, "n_pos_full": n_pos_full, "n_neg_full": n_neg_full, "skipped": True}

    idx_pos = cap_indices(n_pos_full); idx_neg = cap_indices(n_neg_full)
    cap_report(f"{label}/pos", n_pos_full, len(idx_pos), cap_rows)
    cap_report(f"{label}/neg", n_neg_full, len(idx_neg), cap_rows)
    pos_h, neg_h = pos_h_full[idx_pos], neg_h_full[idx_neg]
    wc_pos, wc_neg = wc_pos_full[idx_pos], wc_neg_full[idx_neg]
    n_pos, n_neg = len(pos_h), len(neg_h)

    X = np.concatenate([pos_h, neg_h], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(int)

    t0 = time.time()
    real_df = run_all_layers(X, y, class_weight="balanced")
    best_row = real_df.loc[real_df["auc"].idxmax()]
    best_layer = int(best_row["layer"]) - 1
    best_auc = float(best_row["auc"])
    log(f"  [{label}] 최고 AUC={best_auc:.4f} (layer {best_layer+1}), n_pos={n_pos}, n_neg={n_neg}, {time.time()-t0:.1f}s")

    shuf_df = run_shuffled_all_layers(X, y)
    mean_shuf = float(shuf_df["auc_shuffled"].mean())
    v1_pass = abs(mean_shuf - 0.5) < 0.1
    log(f"  [{label}] V-1 평균AUC={mean_shuf:.4f} -> {'PASS' if v1_pass else 'FAIL'}")

    mean_pos, mean_neg = float(np.nanmean(wc_pos)), float(np.nanmean(wc_neg))
    rel_diff = abs(mean_pos - mean_neg) / max(mean_pos, mean_neg, 1e-9)
    lm_auc = None
    if rel_diff > 0.15:
        kp, kn = length_matched_subsample(wc_pos, wc_neg, np.arange(n_pos), np.arange(n_neg))
        if len(kp) >= 10 and len(kn) >= 10:
            X_lm = np.concatenate([pos_h[kp], neg_h[kn]], axis=0).astype(np.float32)
            y_lm = np.concatenate([np.ones(len(kp)), np.zeros(len(kn))]).astype(int)
            lm_auc, _, _ = fit_probe_layer(X_lm[:, best_layer, :], y_lm, class_weight="balanced")
            lm_auc = round(lm_auc, 4)
    log(f"  [{label}] V-2 응답길이 pos={mean_pos:.1f} neg={mean_neg:.1f} 상대차이={rel_diff:.1%}"
        + (f" -> 길이매칭 재적합 AUC={lm_auc}" if lm_auc is not None else ""))

    _, _, oof_best = fit_probe_layer(X[:, best_layer, :], y, class_weight="balanced")
    ci_lo, ci_hi = bootstrap_ci(oof_best, y)
    perm_aucs, p_value = permutation_test_best_layer(X[:, best_layer, :], y, best_auc)
    significant = bool(p_value < 0.05 and ci_lo > 0.5)
    log(f"  [{label}] V-3 CI=[{ci_lo:.4f},{ci_hi:.4f}] p={p_value:.4f} -> {'유의' if significant else '비유의'}")

    return {
        "tag": label, "n_pos_full": n_pos_full, "n_neg_full": n_neg_full,
        "n_pos": n_pos, "n_neg": n_neg, "best_layer": best_layer + 1, "best_auc": best_auc,
        "V1_shuffled_mean_auc": round(mean_shuf, 4), "V1_pass": v1_pass,
        "V2_pos_wc": mean_pos, "V2_neg_wc": mean_neg, "V2_relative_diff": rel_diff, "V2_length_matched_auc": lm_auc,
        "V3_ci_lo": round(ci_lo, 4), "V3_ci_hi": round(ci_hi, 4), "V3_p_value": round(p_value, 4),
        "V3_significant": significant, "skipped": False,
    }


def k1_contrast(pool, cap_rows):
    domain = pool["domain"]
    rows = []
    log(f"[{domain}] 작업B: C1 (K=1 vs G2 완화)...")
    rows.append({"domain": domain, "pair": "C1_k1_vs_g2_lenient",
                 **analyze_pair(pool["k1_h"], pool["g2_h"], pool["wc_k1"], pool["wc_g2"],
                                 f"{domain}/C1", cap_rows)})
    log(f"[{domain}] 작업B: C2 (K=1 vs G1 안회수)...")
    rows.append({"domain": domain, "pair": "C2_k1_vs_g1_clean",
                 **analyze_pair(pool["k1_h"], pool["g1_clean_h"], pool["wc_k1"], pool["wc_g1_clean"],
                                 f"{domain}/C2", cap_rows)})
    return rows


def load_city_reference_C():
    """도시 C1/C2는 24단계에 이미 존재(단, 엄격기준=G2 strict). 참고용으로 병기."""
    try:
        c_df = pd.read_csv(os.path.join(DATA_DIR, "v21_multicompare_C_results.csv"))
        control = json.load(open(os.path.join(DATA_DIR, "v21_multicompare_validation_report.txt"), encoding="utf-8"))
        control_map = {r["tag"]: r for r in control["control_rows"]}
        rows = []
        for tag in ("C1_k1_vs_highconf", "C2_k1_vs_clean"):  # v21_multicompare_C_results.csv는 레이어당 1행(32행/tag) - 요약만 1행씩 사용
            if tag in control_map:
                rows.append({"domain": "city(24단계,strict G2 기준)", "pair": tag, "tag": tag, **control_map[tag]})
        return rows
    except Exception as e:
        log(f"도시 기존 C1/C2 참고자료 로드 실패(무시하고 진행): {e}")
        return []


# ===========================================================================
# 작업 C: 그라데이션 (작업A에서 적합한 G1vG2 프로브 재사용, 신규 학습 없음)
# ===========================================================================
def gradient_scores(pool, pipe, best_layer):
    domain = pool["domain"]
    rows = []
    h0 = pool["g1_clean_h"][:, best_layer, :].astype(np.float32)
    proba0 = pipe.predict_proba(h0)[:, 1]
    rows.append({"domain": domain, "match_count": 0, "n": len(h0),
                  "mean_proba": round(float(proba0.mean()), 4), "std_proba": round(float(proba0.std()), 4),
                  "median_proba": round(float(np.median(proba0)), 4)})
    mc = pool["g2_match_count"]
    for k in [1, 2, 3, 4, 5]:
        sel = mc == k
        n = int(sel.sum())
        if n == 0:
            rows.append({"domain": domain, "match_count": k, "n": 0, "mean_proba": None,
                          "std_proba": None, "median_proba": None})
            continue
        h = pool["g2_h"][sel][:, best_layer, :].astype(np.float32)
        proba = pipe.predict_proba(h)[:, 1]
        rows.append({"domain": domain, "match_count": k, "n": n,
                      "mean_proba": round(float(proba.mean()), 4), "std_proba": round(float(proba.std()), 4),
                      "median_proba": round(float(np.median(proba)), 4)})
    log(f"[{domain}] 작업C 그라데이션: " + ", ".join(f"k={r['match_count']}(n={r['n']})->{r['mean_proba']}" for r in rows))
    return rows


def load_city_reference_E():
    try:
        e_df = pd.read_csv(os.path.join(DATA_DIR, "v21_multicompare_E_results.csv"))
        e_df["domain"] = "city(24단계,strict axis 기준)"
        return e_df.rename(columns={"match_count": "match_count"}).to_dict(orient="records")
    except Exception as e:
        log(f"도시 기존 작업E 참고자료 로드 실패(무시하고 진행): {e}")
        return []


# ===========================================================================
# 작업 D: 정답 전환율 도메인 간 종합 비교 (기존 산출물 재집계만, 신규 생성 없음)
# ===========================================================================
def prompt_rate_from_df(df, total_n, id_col="idx"):
    rows = []
    for p in ["P1", "P2", "P3", "P4", "P5"]:
        sub = df[df["prompt_id"] == p]
        n_correct = int((sub["behavior"] == "correct").sum())
        rate = n_correct / total_n if total_n else None
        rows.append({"prompt_id": p, "n_total": total_n, "n_correct": n_correct,
                      "rate": round(rate, 4) if rate is not None else None})
    return rows


def conversion_rate_table():
    rows = []

    # ---- 도시 ----
    city_full = pd.read_json(os.path.join(DATA_DIR, "v21_induced_full_raw.jsonl"), lines=True)
    for origin in ["G1", "G3"]:
        sub = city_full[city_full["origin"] == origin]
        total_n = sub["geonameid"].nunique()
        for r in prompt_rate_from_df(sub, total_n):
            rows.append({"domain": "city", "origin": origin, **r})

    # ---- 강/공항 ----
    for domain_name in ["river", "airport"]:
        old_groups = pd.read_csv(os.path.join(DATA_DIR, f"domain_{domain_name}_groups.csv"))
        old_induced = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_raw.jsonl"), lines=True)
        induced_g1_new = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g1_new.jsonl"), lines=True)
        induced_g3_all = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g3_all.jsonl"), lines=True)
        g1_old_n = (old_groups["group"] == "G1").sum()
        g1_new_n = induced_g1_new["idx"].nunique()
        g1_total = int(g1_old_n + g1_new_n)
        g1_combined_induced = pd.concat([old_induced, induced_g1_new], ignore_index=True)
        for r in prompt_rate_from_df(g1_combined_induced, g1_total):
            rows.append({"domain": domain_name, "origin": "G1", **r})
        g3_total = induced_g3_all["idx"].nunique()
        for r in prompt_rate_from_df(induced_g3_all, g3_total):
            rows.append({"domain": domain_name, "origin": "G3", **r})

    # ---- 음악 (G1은 기존 산출물 그대로 재사용) ----
    music_report = json.load(open(os.path.join(DATA_DIR, "domain_music_expansion_report.txt"), encoding="utf-8"))
    for r in music_report["induction_rates_combined"]:
        rows.append({"domain": "music", "origin": "G1", "prompt_id": r["prompt_id"],
                      "n_total": r["n_g1_combined"], "n_correct": r["correct_n_combined"], "rate": r["correct_rate_combined"]})
    g3_induced = pd.read_json(os.path.join(DATA_DIR, "domain_music_g3_induced_raw.jsonl"), lines=True)
    g3_total = g3_induced["idx"].nunique()
    for r in prompt_rate_from_df(g3_induced, g3_total):
        rows.append({"domain": "music", "origin": "G3", **r})

    # ---- 영화 (G1 자체가 없음 — N/A로 명시) ----
    for p in ["P1", "P2", "P3", "P4", "P5"]:
        rows.append({"domain": "movie", "origin": "G1", "prompt_id": p, "n_total": 0, "n_correct": None, "rate": None})
    movie_g3 = pd.read_json(os.path.join(DATA_DIR, "domain_movie_g3_induced_raw.jsonl"), lines=True)
    g3_total = movie_g3["idx"].nunique()
    for r in prompt_rate_from_df(movie_g3, g3_total):
        rows.append({"domain": "movie", "origin": "G3", **r})

    df = pd.DataFrame(rows)

    log("\n=== 작업D: '환각 출신은 유도가 덜 먹힌다' 패턴 도메인별 재현 여부 ===")
    pattern_rows = []
    for domain_name in ["city", "river", "airport", "music", "movie"]:
        g1_rows = df[(df.domain == domain_name) & (df.origin == "G1")]
        g3_rows = df[(df.domain == domain_name) & (df.origin == "G3")]
        g1_mean = g1_rows["rate"].mean() if g1_rows["rate"].notna().any() else None
        g3_mean = g3_rows["rate"].mean() if g3_rows["rate"].notna().any() else None
        if g1_mean is None or g3_mean is None:
            verdict = "판정불가(G1 또는 G3 데이터 없음)"
        elif g1_mean > g3_mean:
            verdict = "패턴 재현(G1출신이 더 잘 유도됨)"
        else:
            verdict = "패턴 불일치(G3출신이 더 잘/같이 유도됨)"
        pattern_rows.append({"domain": domain_name, "g1_mean_rate": g1_mean, "g3_mean_rate": g3_mean, "verdict": verdict})
        log(f"  {domain_name}: G1평균={g1_mean}, G3평균={g3_mean} -> {verdict}")

    return df, pattern_rows


# ===========================================================================
# 메인
# ===========================================================================
def main():
    cap_rows = []
    all_transfer = []
    all_k1 = []
    all_gradient = []
    fitted = {}

    log("=" * 70)
    log("작업 D: 정답 전환율 종합 비교 (GPU 불필요, 먼저 실행)")
    log("=" * 70)
    conv_df, pattern_rows = conversion_rate_table()
    conv_df.to_csv(os.path.join(DATA_DIR, "conversion_rate_all_domains_summary.csv"), index=False)
    log(f"저장: data/conversion_rate_all_domains_summary.csv ({len(conv_df)}행)")
    timing["D"] = round(time.time() - t_script0, 1)

    log("=" * 70)
    log("도시 풀 로딩 (기존 은닉벡터 h5 재사용, 신규 추출 없음)")
    log("=" * 70)
    t0 = time.time()
    pools = {"city": load_pools_city()}
    timing["city_pool_load"] = round(time.time() - t0, 1)

    model, tokenizer = load_model()

    log("=" * 70); log("공항 풀 구성 (은닉벡터 신규 추출)"); log("=" * 70)
    t0 = time.time()
    pools["airport"] = load_pools_river_airport(model, tokenizer, "airport")
    timing["airport_pool_load"] = round(time.time() - t0, 1)

    log("=" * 70); log("강 풀 구성 (은닉벡터 신규 추출)"); log("=" * 70)
    t0 = time.time()
    pools["river"] = load_pools_river_airport(model, tokenizer, "river")
    timing["river_pool_load"] = round(time.time() - t0, 1)

    log("=" * 70); log("음악 풀 구성 (은닉벡터 신규 추출)"); log("=" * 70)
    t0 = time.time()
    pools["music"] = load_pools_music(model, tokenizer)
    timing["music_pool_load"] = round(time.time() - t0, 1)

    # ---------------- 작업 A ----------------
    log("=" * 70); log("작업 A: 교차 전이 검증 (도시/강/공항/음악)"); log("=" * 70)
    t0 = time.time()
    for domain_name in ["city", "airport", "river", "music"]:
        result, pipe, best_layer = cross_transfer(pools[domain_name], cap_rows)
        all_transfer.append(result)
        fitted[domain_name] = (pipe, best_layer)
        pd.DataFrame(all_transfer).to_csv(os.path.join(DATA_DIR, "cross_transfer_results.csv"), index=False)
    timing["A"] = round(time.time() - t0, 1)
    log(f"저장: data/cross_transfer_results.csv (중간/최종)")

    # ---------------- 작업 B ----------------
    log("=" * 70); log("작업 B: K=1 대조 확장 (강/공항/음악, 도시는 신규 lenient로 재계산)"); log("=" * 70)
    t0 = time.time()
    for domain_name in ["city", "airport", "river", "music"]:
        all_k1.extend(k1_contrast(pools[domain_name], cap_rows))
        pd.DataFrame(all_k1).to_csv(os.path.join(DATA_DIR, "k1_contrast_river_airport_music.csv"), index=False)
    all_k1_with_ref = all_k1 + load_city_reference_C()
    pd.DataFrame(all_k1_with_ref).to_csv(os.path.join(DATA_DIR, "k1_contrast_river_airport_music.csv"), index=False)
    timing["B"] = round(time.time() - t0, 1)
    log(f"저장: data/k1_contrast_river_airport_music.csv")

    # ---------------- 작업 C ----------------
    log("=" * 70); log("작업 C: 그라데이션 확장 (작업A 프로브 재사용, 신규 학습 없음)"); log("=" * 70)
    t0 = time.time()
    for domain_name in ["city", "airport", "river", "music"]:
        pipe, best_layer = fitted[domain_name]
        all_gradient.extend(gradient_scores(pools[domain_name], pipe, best_layer))
    all_gradient_with_ref = all_gradient + load_city_reference_E()
    pd.DataFrame(all_gradient_with_ref).to_csv(os.path.join(DATA_DIR, "gradient_river_airport_music.csv"), index=False)
    timing["C"] = round(time.time() - t0, 1)
    log(f"저장: data/gradient_river_airport_music.csv")

    # ---------------- 종합 보고 ----------------
    total_time = time.time() - t_script0
    report = {
        "cross_transfer": all_transfer,
        "k1_contrast": all_k1,
        "k1_contrast_city_reference(strict_G2)": load_city_reference_C(),
        "gradient": all_gradient,
        "conversion_rate_pattern": pattern_rows,
        "capping_log": cap_rows,
        "timing_seconds": timing,
        "total_time_seconds": round(total_time, 1),
        "seed": SEED, "max_per_class": MAX_PER_CLASS,
    }
    report_path = os.path.join(DATA_DIR, "supplementary_experiments_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log(f"저장: {report_path}")
    log(f"\n총 실행 시간: {total_time:.1f}초 ({total_time/60:.1f}분)")


if __name__ == "__main__":
    main()
