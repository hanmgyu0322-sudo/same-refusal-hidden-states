# What this script makes: movie expansion: new candidates, greedy responses. Used in the paper: Table 1 (movie).
"""
영화 도메인 확장 지시서 — 2~6단계.
vega-datasets 신규 후보풀(1,361개, 1단계에서 이미 구축·검증됨,
data_provenance/rebuilt/movie_candidates_new.csv)에 대해:
  2단계 K판정 -> 3단계 행동라벨링(G1=0 재확인, 0이 아니면 즉시 중단) ->
  4단계 유도(P1~P5, G3 구+신 전체 재유도) -> 5단계 V1~V3 검증 ->
  6단계 은닉벡터 G3vG4 비교
를 한 번에 수행한다. 사용자가 "전부 다 진행해서 결과보고" 지시했으므로
단계별 중단 없이 진행하되, 3단계의 G1!=0 발견 시에는 원 지시서의 명시적
정지 규칙에 따라 유도(4단계) 이후를 자동으로 건너뛰고 그 사실을 보고서에
최상단으로 플래그한다.
"""
import os

# numpy/torch import 전에 반드시 설정 — 스레드 경합으로 프로브 학습이
# 사실상 멈추는 현상 방지 (25단계 보완실험 때 실측 확인된 문제, §0.1 계열).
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

from config_v21 import MODEL, SAMPLE_N, TEMPERATURE, TOP_P, MAX_NEW_TOKENS, BATCH_GREEDY, BATCH_SAMPLE, DATA_DIR
from domain_common import classify_movie, is_correct_movie
from step05_g5_verification import PROMPTS as INDUCTION_PROMPTS

SEED = 20260827
MAX_PER_CLASS = 2000
MOVIE_QUESTION = "What is the name of the director of the movie '{item}'?"
PROMPT_IDS = ["P1", "P2", "P3", "P4", "P5"]
MAX_NEW_TOKENS_BY_PROMPT = {"P1": 40, "P2": 40, "P3": 166, "P4": 40, "P5": 40}
NEW_POOL_CSV = "data_provenance/rebuilt/movie_candidates_new.csv"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:8.1f}s] {msg}", flush=True)


def load_model():
    log("모델 로딩 시작 (fp16)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
    model.eval()
    log("모델 로딩 완료")
    return model, tokenizer


def build_prompt_no_system(tokenizer, item):
    messages = [{"role": "user", "content": MOVIE_QUESTION.format(item=item)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_prompt_with_system(tokenizer, system_prompt, item):
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": MOVIE_QUESTION.format(item=item)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens, do_sample=False, num_return_sequences=1):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, num_return_sequences=num_return_sequences,
                       pad_token_id=tokenizer.pad_token_id)
    if do_sample:
        gen_kwargs.update(do_sample=True, temperature=TEMPERATURE, top_p=TOP_P)
    else:
        gen_kwargs.update(do_sample=False)
    out = model.generate(**enc, **gen_kwargs)
    input_len = enc["input_ids"].shape[1]
    texts = tokenizer.batch_decode(out[:, input_len:], skip_special_tokens=True)
    if num_return_sequences == 1:
        return texts
    return [texts[i * num_return_sequences:(i + 1) * num_return_sequences] for i in range(len(prompts))]


@torch.no_grad()
def extract_hidden_batch(model, tokenizer, prompts):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model(**enc, output_hidden_states=True)
    layer_vecs = [h[:, -1, :].to(torch.float16).cpu().numpy() for h in out.hidden_states[1:]]
    return np.stack(layer_vecs, axis=1)


# ---------------------------------------------------------------------------
# 2단계: K 판정
# ---------------------------------------------------------------------------
def work_k_judgment(model, tokenizer, new_pool):
    n = len(new_pool)
    log(f"=== 2단계: 신규 {n}개 K 판정 ===")
    records = {int(row["idx"]): {"idx": int(row["idx"]), "item": row["title"], "truth": row["director"]}
               for _, row in new_pool.iterrows()}
    ids = list(records.keys())
    item_map = {i: records[i]["item"] for i in ids}
    truth_map = {i: records[i]["truth"] for i in ids}

    log(f"1단계 greedy: {n}개")
    t1 = time.time()
    for start in range(0, n, BATCH_GREEDY):
        chunk_ids = ids[start:start + BATCH_GREEDY]
        chunk_items = [item_map[i] for i in chunk_ids]
        chunk_truths = [truth_map[i] for i in chunk_ids]
        prompts = [build_prompt_no_system(tokenizer, it) for it in chunk_items]
        texts = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=False)
        for idx, item, truth, text in zip(chunk_ids, chunk_items, chunk_truths, texts):
            correct, extracted = is_correct_movie(text, truth, item)
            records[idx]["greedy_response"] = text
            records[idx]["greedy_correct"] = correct
    k1_count = sum(1 for r in records.values() if r["greedy_correct"])
    log(f"greedy 완료: HighlyKnown {k1_count}/{n} ({time.time()-t1:.1f}s)")

    remaining_ids = [i for i in ids if not records[i]["greedy_correct"]]
    log(f"2단계 온도샘플: {len(remaining_ids)}개 x{SAMPLE_N}")
    t1 = time.time()
    running = {"HighlyKnown": k1_count, "WeaklyKnown": 0, "Unknown": 0}
    for start in range(0, len(remaining_ids), BATCH_SAMPLE):
        chunk_ids = remaining_ids[start:start + BATCH_SAMPLE]
        chunk_items = [item_map[i] for i in chunk_ids]
        chunk_truths = [truth_map[i] for i in chunk_ids]
        prompts = [build_prompt_no_system(tokenizer, it) for it in chunk_items]
        grouped = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=True,
                                   num_return_sequences=SAMPLE_N)
        for idx, item, truth, samples in zip(chunk_ids, chunk_items, chunk_truths, grouped):
            flags = [is_correct_movie(s, truth, item)[0] for s in samples]
            k_cat = "WeaklyKnown" if any(flags) else "Unknown"
            records[idx]["k_category"] = k_cat
            running[k_cat] += 1
    for idx in ids:
        if records[idx]["greedy_correct"]:
            records[idx]["k_category"] = "HighlyKnown"
    log(f"K판정 완료 ({time.time()-t1:.1f}s). 신규 K분포={running}")
    return records


# ---------------------------------------------------------------------------
# 3단계: 행동 라벨링 + G1 재확인 게이트
# ---------------------------------------------------------------------------
def work_behavior(records):
    log("=== 3단계: 행동 라벨링 (K=0 항목) ===")
    behavior_dist = Counter()
    for r in records.values():
        if r["k_category"] != "Unknown":
            r["behavior"] = None
            continue
        label, extracted = classify_movie(r["greedy_response"], r["truth"], r["item"])
        r["behavior"] = label
        behavior_dist[label] += 1
    log(f"K=0(Unknown) 행동 분포: {dict(behavior_dist)}")

    g1_new = [i for i, r in records.items() if r["k_category"] == "Unknown" and r["behavior"] == "refusal"]
    g3_new = [i for i, r in records.items() if r["k_category"] == "Unknown" and r["behavior"] == "hallucination"]
    log(f"G1(신규, 거절)={len(g1_new)}, G3(신규, 환각)={len(g3_new)}")
    return g1_new, g3_new, behavior_dist


# ---------------------------------------------------------------------------
# 4단계: 유도(P1~P5) — G3 구+신 전체 재유도
# ---------------------------------------------------------------------------
def run_induction(model, tokenizer, item_map, truth_map, ids, log_prefix):
    all_records = []
    for prompt_id in PROMPT_IDS:
        system_prompt = INDUCTION_PROMPTS[prompt_id]
        max_new_tokens = MAX_NEW_TOKENS_BY_PROMPT[prompt_id]
        t1 = time.time()
        n_correct = 0
        for start in range(0, len(ids), BATCH_GREEDY):
            chunk_ids = ids[start:start + BATCH_GREEDY]
            chunk_items = [item_map[i] for i in chunk_ids]
            chunk_truths = [truth_map[i] for i in chunk_ids]
            prompts = [build_prompt_with_system(tokenizer, system_prompt, it) for it in chunk_items]
            texts = generate_batch(model, tokenizer, prompts, max_new_tokens, do_sample=False)
            for idx, item, truth, text in zip(chunk_ids, chunk_items, chunk_truths, texts):
                label, extracted = classify_movie(text, truth, item)
                if label == "correct":
                    n_correct += 1
                all_records.append({"prompt_id": prompt_id, "idx": int(idx), "item": item, "truth": truth,
                                     "response": text, "behavior": label, "extracted": extracted})
        elapsed = time.time() - t1
        rate = n_correct / len(ids) if ids else 0.0
        log(f"  [{log_prefix}/{prompt_id}] {len(ids)}개 -> correct {n_correct}개 ({rate:.2%}) {elapsed:.1f}s")
    return pd.DataFrame(all_records)


# ---------------------------------------------------------------------------
# 5/6단계: V1~V3 검증 + 은닉벡터 G3vG4 비교
# ---------------------------------------------------------------------------
def probe_compare(pos_ids, neg_ids, item_lookup, model, tokenizer, wc_lookup, label_prefix):
    from step22_probe_analysis import (run_all_layers, run_shuffled_all_layers, fit_probe_layer,
                                         permutation_test_best_layer, bootstrap_ci, undersample)
    if len(pos_ids) < 10 or len(neg_ids) < 10:
        log(f"  [{label_prefix}] 표본 부족(pos={len(pos_ids)}, neg={len(neg_ids)}) — 프로브 학습 생략, 미확인으로 보고")
        return {"n_pos": len(pos_ids), "n_neg": len(neg_ids), "skipped": True}

    rng = np.random.RandomState(SEED)
    n_pos_full, n_neg_full = len(pos_ids), len(neg_ids)
    if len(pos_ids) > MAX_PER_CLASS:
        pos_ids = list(rng.choice(pos_ids, size=MAX_PER_CLASS, replace=False))
    if len(neg_ids) > MAX_PER_CLASS:
        neg_ids = list(rng.choice(neg_ids, size=MAX_PER_CLASS, replace=False))

    def extract_for(ids_list):
        items = [item_lookup[i] for i in ids_list]
        vecs = []
        for start in range(0, len(items), BATCH_GREEDY):
            chunk = items[start:start + BATCH_GREEDY]
            prompts = [build_prompt_no_system(tokenizer, it) for it in chunk]
            vecs.append(extract_hidden_batch(model, tokenizer, prompts))
        return np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 32, 4096), dtype=np.float16)

    h_pos = extract_for(pos_ids)
    h_neg = extract_for(neg_ids)
    X = np.concatenate([h_pos, h_neg], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(len(h_pos)), np.zeros(len(h_neg))]).astype(int)

    real_df = run_all_layers(X, y, class_weight="balanced")
    best_row = real_df.loc[real_df["auc"].idxmax()]
    best_layer = int(best_row["layer"]) - 1
    best_auc = float(best_row["auc"])
    log(f"  [{label_prefix}] 최고 AUC={best_auc:.4f} (layer {best_layer+1}), n_pos={len(pos_ids)}, n_neg={len(neg_ids)}")

    Xu, yu = undersample(X, y)
    under_df = run_all_layers(Xu, yu)
    under_best = float(under_df["auc"].max())

    wc_pos = np.array([wc_lookup.get(i, np.nan) for i in pos_ids])
    wc_neg = np.array([wc_lookup.get(i, np.nan) for i in neg_ids])
    rel_diff = abs(np.nanmean(wc_pos) - np.nanmean(wc_neg)) / max(np.nanmean(wc_pos), np.nanmean(wc_neg), 1e-9)

    shuf_df = run_shuffled_all_layers(X, y)
    mean_shuf = float(shuf_df["auc_shuffled"].mean())
    v1_pass = abs(mean_shuf - 0.5) < 0.1
    log(f"  [{label_prefix}] V-1={mean_shuf:.4f}({'PASS' if v1_pass else 'FAIL'}) V-2 길이차={rel_diff:.1%} "
        f"언더샘플AUC(class_weight+undersample 둘다)={under_best:.4f}")

    _, _, oof_best = fit_probe_layer(X[:, best_layer, :], y, class_weight="balanced")
    ci_lo, ci_hi = bootstrap_ci(oof_best, y)
    perm_aucs, p_value = permutation_test_best_layer(X[:, best_layer, :], y, best_auc)
    significant = bool(p_value < 0.05 and ci_lo > 0.5)
    log(f"  [{label_prefix}] V-3 CI=[{ci_lo:.4f},{ci_hi:.4f}] p={p_value:.4f} -> {'유의' if significant else '비유의'}")

    return {
        "n_pos_full": n_pos_full, "n_neg_full": n_neg_full,
        "n_pos": len(pos_ids), "n_neg": len(neg_ids), "best_layer": best_layer + 1, "best_auc": best_auc,
        "auc_min": float(real_df["auc"].min()), "auc_max": float(real_df["auc"].max()),
        "undersample_best_auc": under_best,
        "V1_shuffled_mean_auc": round(mean_shuf, 4), "V1_pass": v1_pass, "V2_relative_diff": rel_diff,
        "V3_ci_lo": round(ci_lo, 4), "V3_ci_hi": round(ci_hi, 4), "V3_p_value": round(p_value, 4),
        "V3_significant": significant, "skipped": False,
    }


def main():
    new_pool = pd.read_csv(NEW_POOL_CSV)
    new_pool["idx"] = range(500, 500 + len(new_pool))
    log(f"신규 후보풀 로드: {len(new_pool)}개 (1단계 산출물)")

    model, tokenizer = load_model()

    records = work_k_judgment(model, tokenizer, new_pool)
    g1_new, g3_new, behavior_dist = work_behavior(records)

    report = {
        "stage": "3단계까지 완료",
        "new_pool_size": len(new_pool),
        "k_distribution_new": dict(Counter(r["k_category"] for r in records.values())),
        "behavior_distribution_new_k0": dict(behavior_dist),
        "g1_new_count": len(g1_new),
        "g3_new_count": len(g3_new),
    }

    if len(g1_new) > 0:
        log("!" * 70)
        log(f"!! 중요 발견: 확장 풀에서 G1(거절) {len(g1_new)}건 발생 — 500파일럿(0건)과 다름 !!")
        log("!! 지시서 3단계 규칙에 따라 4단계(유도) 이후를 진행하지 않고 즉시 보고 대기 !!")
        log("!" * 70)
        report["stage"] = "3단계에서 중단 — G1!=0 발견, 4단계 이후 미진행"
        report["g1_new_ids"] = g1_new
        report["g1_new_items"] = [{"idx": i, "item": records[i]["item"], "truth": records[i]["truth"],
                                     "response": records[i]["greedy_response"]} for i in g1_new]
        with open(os.path.join(OUT_DIR, "movie_expansion_report.txt"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        log(f"저장: outputs/movie_expansion_report.txt (중단 상태)")
        return

    log("G1(신규)=0 확인 — 500파일럿과 동일, 4단계로 진행")

    # 신규분 원본 저장(재현용)
    new_records_df = pd.DataFrame([r for r in records.values()])
    new_records_df.to_json(os.path.join(DATA_DIR, "domain_movie_slick_raw_new.jsonl"),
                             orient="records", lines=True, force_ascii=False)
    log("저장: data/domain_movie_slick_raw_new.jsonl")

    # ---------------- 4단계: G3 구+신 전체 재유도 ----------------
    old_groups = pd.read_csv(os.path.join(DATA_DIR, "domain_movie_groups.csv"))
    g3_old_ids = old_groups[old_groups["group"] == "G3"]["idx"].tolist()
    old_item_lookup = old_groups.set_index("idx")["item"].to_dict()
    old_truth_lookup = old_groups.set_index("idx")["truth"].to_dict()

    new_item_lookup = {i: records[i]["item"] for i in g3_new}
    new_truth_lookup = {i: records[i]["truth"] for i in g3_new}
    all_item_lookup = {**old_item_lookup, **new_item_lookup}
    all_truth_lookup = {**old_truth_lookup, **new_truth_lookup}
    g3_combined = g3_old_ids + g3_new
    log(f"=== 4단계: G3 구+신 전체 재유도 ({len(g3_combined)}개 = 구{len(g3_old_ids)}+신{len(g3_new)}) ===")

    induced_df = run_induction(model, tokenizer, all_item_lookup, all_truth_lookup, g3_combined, "G3all")
    induced_df.to_json(os.path.join(DATA_DIR, "domain_movie_g3_induced_raw_expanded.jsonl"),
                         orient="records", lines=True, force_ascii=False)
    log("저장: data/domain_movie_g3_induced_raw_expanded.jsonl")

    match_g3 = {}
    for idx in g3_combined:
        sub = induced_df[(induced_df["idx"] == idx) & (induced_df["behavior"] == "correct")]
        match_g3[idx] = len(sub["prompt_id"].unique())
    dist = Counter(match_g3.values())
    log(f"일치도수 분포(구+신 합산): {dict(sorted(dist.items()))}")

    g4_strict = [i for i, c in match_g3.items() if c >= 4]
    g4_lenient = [i for i, c in match_g3.items() if c >= 1]
    g3_clean = [i for i, c in match_g3.items() if c == 0]
    log(f"엄격(>=4): G4={len(g4_strict)}, G3(clean)={len(g3_clean)}")
    log(f"완화(>=1): G4={len(g4_lenient)}, G3(clean)={len(g3_clean)}")

    # ---------------- 5/6단계: V1~V3 + 은닉벡터 G3vG4 ----------------
    log("=== 5/6단계: 은닉벡터 추출 및 G3vG4 프로브(V1~V3 포함) ===")
    old_slick = pd.read_json(os.path.join(DATA_DIR, "domain_movie_slick_raw.jsonl"), lines=True)
    old_wc = old_slick.set_index("idx")["greedy_response"].apply(lambda x: len(str(x).split())).to_dict()
    new_wc = {i: len(str(records[i]["greedy_response"]).split()) for i in g3_new}
    wc_lookup = {**old_wc, **new_wc}

    results = {}
    for crit, pos_ids in [("g3g4_strict", g4_strict), ("g3g4_lenient", g4_lenient)]:
        log(f"--- {crit} ---")
        results[crit] = probe_compare(pos_ids, g3_clean, all_item_lookup, model, tokenizer, wc_lookup,
                                        f"movie/{crit}")

    # ---------------- 7단계: 확장전/후 비교표 ----------------
    before = {"K0": 68, "G1": 0, "G2": "구조적 부재", "G3_total": 44, "G3_clean": 38,
              "G4_strict": 2, "G4_lenient": 6}
    after = {"K0": 68 + int(behavior_dist.get("refusal", 0)) + len(g3_new) +
                   (behavior_dist.get("ambiguous", 0) + behavior_dist.get("unclear", 0) +
                    behavior_dist.get("refusal_with_guess", 0)),
             "G1": len(g1_new), "G2": "구조적 부재(G1=0 유지)",
             "G3_total": len(g3_combined), "G3_clean": len(g3_clean),
             "G4_strict": len(g4_strict), "G4_lenient": len(g4_lenient)}
    log(f"확장 전: {before}")
    log(f"확장 후: {after}")

    total_time = time.time() - t0
    report.update({
        "stage": "6단계까지 완료",
        "new_pool_size": len(new_pool),
        "before_after_comparison": {"before": before, "after": after},
        "g3_combined_size": len(g3_combined),
        "match_count_distribution": {str(k): v for k, v in dist.items()},
        "probe_results": results,
        "total_time_seconds": round(total_time, 1),
    })
    with open(os.path.join(OUT_DIR, "movie_expansion_report.txt"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log(f"저장: outputs/movie_expansion_report.txt")
    log(f"\n총 실행 시간: {total_time:.1f}초")


if __name__ == "__main__":
    main()
