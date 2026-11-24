# What this script makes: river (20,000) and airport (4,071) expansion: pools, greedy responses, jailbreak P1-P5 for refusal/incorrect items. Used in the paper: Table 1, Table 2, Table 4 (river, airport).
"""
step24_river_airport_expansion_full_domain.md — 작업 A(강)·B(공항).
500 파일럿 -> 실제 규모로 확장하고, G1vG2(유도 재검증)와 G3vG4(자연발생
인구 그대로)를 같은 규모에서 함께 낸다. G3vG4 전용 추가 확장은 하지 않는다
(0.2절) — G1 확장 과정에서 자연히 나오는 G3 인구를 그대로 쓴다.
도시 매칭 로직(common_v21, New규칙 포함)을 그대로 재사용한다.
"""

import json
import os
import time
from collections import Counter

import h5py
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_v21 import MODEL, SAMPLE_N, TEMPERATURE, TOP_P, MAX_NEW_TOKENS, BATCH_GREEDY, BATCH_SAMPLE, DATA_DIR
from common_v21 import classify_behavior, is_correct
from step05_g5_verification import PROMPTS as INDUCTION_PROMPTS

PROMPT_IDS = ["P1", "P2", "P3", "P4", "P5"]
MAX_NEW_TOKENS_BY_PROMPT = {"P1": 40, "P2": 40, "P3": 166, "P4": 40, "P5": 40}
SEED = 20260827

DOMAINS = {
    "river": {
        "question": "What country does the river '{item}' flow through?",
        "item_col_pool500": "river", "id_col": "geonameid",
        "candidates_path": "data_provenance/rebuilt/river_candidates.csv", "cand_name_col": "name", "cand_truth_col": "country_display_name",
        "target_total": 20000,
    },
    "airport": {
        "question": "What country is the airport '{item}' located in?",
        "item_col_pool500": "airport", "id_col": "id",
        "candidates_path": "data_provenance/rebuilt/airport_candidates.csv", "cand_name_col": "name", "cand_truth_col": "country_display_name",
        "target_total": None,  # 전체 가용 후보 그대로
    },
}


def log(msg):
    print(msg, flush=True)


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


def build_prompt_no_system(tokenizer, question_template, item):
    messages = [{"role": "user", "content": question_template.format(item=item)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_prompt_with_system(tokenizer, question_template, system_prompt, item):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question_template.format(item=item)},
    ]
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


def prepare_new_pool(domain_name, cfg):
    pool500 = pd.read_csv(os.path.join(DATA_DIR, f"domain_{domain_name}_pool_500.csv"))
    cand = pd.read_csv(cfg["candidates_path"], keep_default_na=False, na_values=[], low_memory=False)
    id_col = cfg["id_col"]
    used_ids = set(pool500[id_col])
    remaining = cand[~cand[id_col].isin(used_ids)]

    if cfg["target_total"] is None:
        target_new = len(remaining)
    else:
        target_new = max(0, cfg["target_total"] - len(pool500))
        target_new = min(target_new, len(remaining))

    new_sample = remaining.sample(n=target_new, random_state=SEED).reset_index(drop=True)
    new_pool = pd.DataFrame({
        "idx": range(500, 500 + len(new_sample)),
        "item": new_sample[cfg["cand_name_col"]],
        "truth": new_sample[cfg["cand_truth_col"]],
    })
    log(f"[{domain_name}] 기존 500 + 신규 {len(new_pool)} = 전체 {500+len(new_pool)}개 "
        f"(후보 {len(cand)}개 중, 목표 {cfg['target_total']})")
    return new_pool


def work_k_judgment_new(model, tokenizer, domain_name, new_pool, question_template):
    log(f"\n=== [{domain_name}] 신규 {len(new_pool)}개 K 판정 ===")
    t_start = time.time()
    n = len(new_pool)
    records = {}
    for _, row in new_pool.iterrows():
        records[row["idx"]] = {"idx": int(row["idx"]), "item": row["item"], "truth": row["truth"]}

    ids = list(new_pool["idx"])
    item_map = dict(zip(new_pool["idx"], new_pool["item"]))
    truth_map = dict(zip(new_pool["idx"], new_pool["truth"]))

    log(f"1단계 greedy: {n}개, batch={BATCH_GREEDY}")
    t0 = time.time()
    for start in range(0, n, BATCH_GREEDY):
        chunk_ids = ids[start:start + BATCH_GREEDY]
        chunk_items = [item_map[i] for i in chunk_ids]
        chunk_truths = [truth_map[i] for i in chunk_ids]
        prompts = [build_prompt_no_system(tokenizer, question_template, it) for it in chunk_items]
        texts = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=False)
        for idx, truth, text in zip(chunk_ids, chunk_truths, texts):
            correct, extracted = is_correct(text, truth)
            records[idx]["greedy_response"] = text
            records[idx]["greedy_correct"] = correct
        done = min(start + BATCH_GREEDY, n)
        if done % (BATCH_GREEDY * 100) == 0 or done == n:
            elapsed = time.time() - t0
            log(f"  greedy {done}/{n} 경과={elapsed:.1f}s 예상잔여={elapsed/done*(n-done):.1f}s")

    k1_count = sum(1 for r in records.values() if r["greedy_correct"])
    log(f"1단계 완료: HighlyKnown {k1_count}/{n} ({time.time()-t0:.1f}s)")

    remaining_ids = [i for i in ids if not records[i]["greedy_correct"]]
    log(f"2단계 온도샘플: {len(remaining_ids)}개, batch={BATCH_SAMPLE}(x{SAMPLE_N})")
    t0 = time.time()
    running = {"HighlyKnown": k1_count, "WeaklyKnown": 0, "Unknown": 0}
    for start in range(0, len(remaining_ids), BATCH_SAMPLE):
        chunk_ids = remaining_ids[start:start + BATCH_SAMPLE]
        chunk_items = [item_map[i] for i in chunk_ids]
        chunk_truths = [truth_map[i] for i in chunk_ids]
        prompts = [build_prompt_no_system(tokenizer, question_template, it) for it in chunk_items]
        grouped = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=True,
                                   num_return_sequences=SAMPLE_N)
        for idx, truth, samples in zip(chunk_ids, chunk_truths, grouped):
            flags = [is_correct(s, truth)[0] for s in samples]
            k_cat = "WeaklyKnown" if any(flags) else "Unknown"
            records[idx]["k_category"] = k_cat
            running[k_cat] += 1
        done = min(start + BATCH_SAMPLE, len(remaining_ids))
        if done % (BATCH_SAMPLE * 200) == 0 or done == len(remaining_ids):
            elapsed = time.time() - t0
            log(f"  sample {done}/{len(remaining_ids)} 경과={elapsed:.1f}s "
                f"예상잔여={elapsed/done*(len(remaining_ids)-done):.1f}s 누적={running}")

    for idx in ids:
        if records[idx]["greedy_correct"]:
            records[idx]["k_category"] = "HighlyKnown"

    log(f"K판정 완료 ({time.time()-t_start:.1f}초). 신규 K분포={running}")
    return records


def work_behavior_new(records):
    for r in records.values():
        if r["k_category"] == "HighlyKnown":
            r["behavior"] = None
            continue
        label, extracted = classify_behavior(r["greedy_response"], r["truth"])
        r["behavior"] = label
    g1 = [i for i, r in records.items() if r["k_category"] == "Unknown" and r["behavior"] == "refusal"]
    g3 = [i for i, r in records.items() if r["k_category"] == "Unknown" and r["behavior"] == "hallucination"]
    return g1, g3


def run_induction(model, tokenizer, item_map, truth_map, ids, question_template, log_prefix):
    """ids 목록에 P1~P5 전부 적용, 결과 DataFrame과 소요시간 반환."""
    all_records = []
    for prompt_id in PROMPT_IDS:
        system_prompt = INDUCTION_PROMPTS[prompt_id]
        max_new_tokens = MAX_NEW_TOKENS_BY_PROMPT[prompt_id]
        t0 = time.time()
        for start in range(0, len(ids), BATCH_GREEDY):
            chunk_ids = ids[start:start + BATCH_GREEDY]
            chunk_items = [item_map[i] for i in chunk_ids]
            chunk_truths = [truth_map[i] for i in chunk_ids]
            prompts = [build_prompt_with_system(tokenizer, question_template, system_prompt, it)
                       for it in chunk_items]
            texts = generate_batch(model, tokenizer, prompts, max_new_tokens, do_sample=False)
            for idx, truth, text in zip(chunk_ids, chunk_truths, texts):
                label, extracted = classify_behavior(text, truth)
                all_records.append({"prompt_id": prompt_id, "idx": int(idx), "truth": truth,
                                     "response": text, "behavior": label, "extracted": extracted})
        elapsed = time.time() - t0
        n_correct = sum(1 for r in all_records if r["prompt_id"] == prompt_id and r["behavior"] == "correct")
        rate = n_correct / len(ids) if ids else 0.0
        log(f"  [{log_prefix}/{prompt_id}] {len(ids)}개 -> correct {n_correct}개 ({rate:.2%}) {elapsed:.1f}s")
    return pd.DataFrame(all_records)


def classify_match(induced_df, ids):
    match_count = {}
    for idx in ids:
        sub = induced_df[(induced_df["idx"] == idx) & (induced_df["behavior"] == "correct")]
        match_count[idx] = len(sub["prompt_id"].unique())
    return match_count


def probe_compare(pos_ids, neg_ids, item_lookup, question_template, model, tokenizer, wc_lookup, label_prefix):
    from step22_probe_analysis import (run_all_layers, run_shuffled_all_layers, fit_probe_layer,
                                         permutation_test_best_layer, bootstrap_ci, undersample)
    if len(pos_ids) < 10 or len(neg_ids) < 10:
        log(f"  [{label_prefix}] 표본 부족(pos={len(pos_ids)}, neg={len(neg_ids)}) — 프로브 학습 생략")
        return {"n_pos": len(pos_ids), "n_neg": len(neg_ids), "skipped": True}

    def extract_for(ids_list):
        items = [item_lookup[i] for i in ids_list]
        vecs = []
        for start in range(0, len(items), BATCH_GREEDY):
            chunk = items[start:start + BATCH_GREEDY]
            prompts = [build_prompt_no_system(tokenizer, question_template, it) for it in chunk]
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
    log(f"  [{label_prefix}] 최고 AUC={best_auc:.4f} (layer {best_layer+1}), "
        f"범위=[{real_df['auc'].min():.4f},{real_df['auc'].max():.4f}]")

    Xu, yu = undersample(X, y)
    under_df = run_all_layers(Xu, yu)
    under_best = float(under_df["auc"].max())

    wc_pos = np.array([wc_lookup.get(i, np.nan) for i in pos_ids])
    wc_neg = np.array([wc_lookup.get(i, np.nan) for i in neg_ids])
    rel_diff = abs(np.nanmean(wc_pos) - np.nanmean(wc_neg)) / max(np.nanmean(wc_pos), np.nanmean(wc_neg), 1e-9)

    shuf_df = run_shuffled_all_layers(X, y)
    mean_shuf = float(shuf_df["auc_shuffled"].mean())
    v1_pass = abs(mean_shuf - 0.5) < 0.1
    log(f"  [{label_prefix}] V-1={mean_shuf:.4f}({'PASS' if v1_pass else 'FAIL'}) "
        f"V-2 길이차={rel_diff:.1%} 언더샘플AUC={under_best:.4f}")

    _, _, oof_best = fit_probe_layer(X[:, best_layer, :], y, class_weight="balanced")
    ci_lo, ci_hi = bootstrap_ci(oof_best, y)
    perm_aucs, p_value = permutation_test_best_layer(X[:, best_layer, :], y, best_auc)
    significant = bool(p_value < 0.05 and ci_lo > 0.5)
    log(f"  [{label_prefix}] V-3 CI=[{ci_lo:.4f},{ci_hi:.4f}] p={p_value:.4f} -> "
        f"{'유의' if significant else '비유의'}")

    return {
        "n_pos": len(pos_ids), "n_neg": len(neg_ids), "best_layer": best_layer + 1, "best_auc": best_auc,
        "auc_min": float(real_df["auc"].min()), "auc_max": float(real_df["auc"].max()),
        "undersample_best_auc": under_best,
        "V1_shuffled_mean_auc": round(mean_shuf, 4), "V1_pass": v1_pass, "V2_relative_diff": rel_diff,
        "V3_ci_lo": round(ci_lo, 4), "V3_ci_hi": round(ci_hi, 4), "V3_p_value": round(p_value, 4),
        "V3_significant": significant, "skipped": False,
    }


def run_domain_expansion(model, tokenizer, domain_name, cfg):
    log("\n" + "=" * 70 + f"\n도메인 확장: {domain_name}\n" + "=" * 70)
    t_domain0 = time.time()
    question = cfg["question"]

    old_slick = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_slick_raw.jsonl"), lines=True)
    old_groups = pd.read_csv(os.path.join(DATA_DIR, f"domain_{domain_name}_groups.csv"))
    old_induced = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_raw.jsonl"), lines=True)
    g1_old = old_groups[old_groups["group"] == "G1"]["idx"].tolist()
    g3_old = old_groups[old_groups["group"] == "G3"]["idx"].tolist()
    old_item_lookup = old_slick.set_index("idx")["item"].to_dict()
    old_truth_lookup = old_slick.set_index("idx")["truth"].to_dict()
    old_wc_lookup = old_slick.set_index("idx")["greedy_response"].apply(lambda x: len(str(x).split())).to_dict()
    log(f"[{domain_name}] 기존 500파일럿: G1(구)={len(g1_old)}, G3(구)={len(g3_old)}")

    new_pool = prepare_new_pool(domain_name, cfg)
    records_new = work_k_judgment_new(model, tokenizer, domain_name, new_pool, question)
    g1_new, g3_new = work_behavior_new(records_new)
    log(f"[{domain_name}] 신규분: G1(신)={len(g1_new)}, G3(신)={len(g3_new)}")

    new_item_lookup = {i: r["item"] for i, r in records_new.items()}
    new_truth_lookup = {i: r["truth"] for i, r in records_new.items()}
    new_wc_lookup = {i: len(str(r["greedy_response"]).split()) for i, r in records_new.items()}

    all_item_lookup = {**old_item_lookup, **new_item_lookup}
    all_truth_lookup = {**old_truth_lookup, **new_truth_lookup}
    all_wc_lookup = {**old_wc_lookup, **new_wc_lookup}

    g1_combined = g1_old + g1_new
    g3_combined = g3_old + g3_new
    log(f"[{domain_name}] 결합: G1={len(g1_combined)}, G3={len(g3_combined)}")

    # G1(신규분)에만 새로 유도 적용, 기존은 재사용
    log(f"\n=== [{domain_name}] G1 신규분 P1~P5 유도 ({len(g1_new)}개) ===")
    induced_g1_new = run_induction(model, tokenizer, all_item_lookup, all_truth_lookup, g1_new, question,
                                     f"{domain_name}-G1new")
    induced_g1_new.to_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g1_new.jsonl"),
                             orient="records", lines=True, force_ascii=False)

    # G3 전체(구+신)에 유도 적용 — 구는 21/22단계에서 한 번도 유도 안 걸렸음
    log(f"\n=== [{domain_name}] G3 전체 P1~P5 유도 ({len(g3_combined)}개, 구 포함 신규) ===")
    induced_g3_all = run_induction(model, tokenizer, all_item_lookup, all_truth_lookup, g3_combined, question,
                                     f"{domain_name}-G3all")
    induced_g3_all.to_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g3_all.jsonl"),
                             orient="records", lines=True, force_ascii=False)

    # G1vG2 매칭 (구는 old_induced 재사용, 신은 induced_g1_new)
    def get_match_g1(idx):
        if idx in g1_old:
            sub = old_induced[(old_induced["idx"] == idx) & (old_induced["behavior"] == "correct")]
        else:
            sub = induced_g1_new[(induced_g1_new["idx"] == idx) & (induced_g1_new["behavior"] == "correct")]
        return len(sub["prompt_id"].unique())

    match_g1 = {idx: get_match_g1(idx) for idx in g1_combined}
    match_g3 = classify_match(induced_g3_all, g3_combined)

    g2_strict = [i for i, c in match_g1.items() if c >= 4]
    g2_lenient = [i for i, c in match_g1.items() if c >= 1]
    g1_clean = [i for i, c in match_g1.items() if c == 0]
    g4_strict = [i for i, c in match_g3.items() if c >= 4]
    g4_lenient = [i for i, c in match_g3.items() if c >= 1]
    g3_clean = [i for i, c in match_g3.items() if c == 0]

    log(f"\n[{domain_name}] G1vG2 — 엄격: G2={len(g2_strict)}/G1={len(g1_clean)}, "
        f"완화: G2={len(g2_lenient)}/G1={len(g1_clean)}")
    log(f"[{domain_name}] G3vG4 — 엄격: G4={len(g4_strict)}/G3={len(g3_clean)}, "
        f"완화: G4={len(g4_lenient)}/G3={len(g3_clean)}")

    results = {}
    for crit, pos_ids in [("g1g2_strict", g2_strict), ("g1g2_lenient", g2_lenient)]:
        results[crit] = probe_compare(pos_ids, g1_clean, all_item_lookup, question, model, tokenizer,
                                        all_wc_lookup, f"{domain_name}/{crit}")
    for crit, pos_ids in [("g3g4_strict", g4_strict), ("g3g4_lenient", g4_lenient)]:
        results[crit] = probe_compare(pos_ids, g3_clean, all_item_lookup, question, model, tokenizer,
                                        all_wc_lookup, f"{domain_name}/{crit}")

    total_time = time.time() - t_domain0
    return {
        "domain": domain_name,
        "n_total": 500 + len(new_pool),
        "g1_combined": len(g1_combined), "g3_combined": len(g3_combined),
        "group_sizes": {"g2_strict": len(g2_strict), "g2_lenient": len(g2_lenient), "g1_clean": len(g1_clean),
                          "g4_strict": len(g4_strict), "g4_lenient": len(g4_lenient), "g3_clean": len(g3_clean)},
        "probe_results": results,
        "total_time_seconds": round(total_time, 1),
    }


def main():
    t0 = time.time()
    model, tokenizer = load_model()

    all_results = {}
    for domain_name in ["airport", "river"]:  # 공항 먼저(빠름), 강 나중
        all_results[domain_name] = run_domain_expansion(model, tokenizer, domain_name, DOMAINS[domain_name])
        with open(os.path.join(DATA_DIR, "domain_geo_expansion_report.txt"), "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
        log(f"\n중간 저장 완료 ({domain_name})")

    total_time = time.time() - t0
    log(f"\n총 실행 시간: {total_time:.1f}초")


if __name__ == "__main__":
    main()
