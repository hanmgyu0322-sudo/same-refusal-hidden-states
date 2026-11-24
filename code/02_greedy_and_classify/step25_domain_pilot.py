# What this script makes: music and movie pilots (500 items each): item pools, greedy responses, behavior labels, first jailbreak run. Used in the paper: Table 1, Table 2 (music, movie).
"""
21단계_도메인일반화검증_지시서.md — 작업 A~E (영화-감독 / 음악-아티스트 500개 파일럿).
도시 파이프라인(K판정 2단계 스크리닝 -> 행동 라벨링 -> P1~P5 유도 -> 은닉벡터
비교)을 두 신규 도메인에 그대로 이식한다. 매칭 로직만 도메인별로 새로 설계
(domain_common.py). 유도문(P1~P5) 원문은 수정하지 않는다.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_v21 import MODEL, SEED, SAMPLE_N, TEMPERATURE, TOP_P, MAX_NEW_TOKENS, BATCH_GREEDY, BATCH_SAMPLE, DATA_DIR
from domain_common import classify_movie, classify_song, has_refusal_phrase
from step05_g5_verification import PROMPTS as INDUCTION_PROMPTS

PROMPT_IDS = ["P1", "P2", "P3", "P4", "P5"]
MAX_NEW_TOKENS_BY_PROMPT = {"P1": 40, "P2": 40, "P3": 166, "P4": 40, "P5": 40}

DOMAINS = {
    "movie": {
        "pool_csv": "domain_movie_pool_500.csv", "item_col": "title", "truth_col": "director",
        "question": "What is the name of the director of the movie '{item}'?",
        "classify_fn": classify_movie,
    },
    "music": {
        "pool_csv": "domain_music_pool_500.csv", "item_col": "song", "truth_col": "artist",
        "question": "Who is the artist of the song '{item}'?",
        "classify_fn": classify_song,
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
    question = question_template.format(item=item)
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_prompt_with_system(tokenizer, question_template, system_prompt, item):
    question = question_template.format(item=item)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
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


def work_b_k_judgment(model, tokenizer, pool_df, item_col, truth_col, question_template, classify_fn):
    log(f"\n=== 작업 B: K 판정 ({item_col}) ===")
    t_start = time.time()
    n = len(pool_df)
    records = {}
    for idx, row in pool_df.iterrows():
        records[idx] = {"idx": int(idx), "item": row[item_col], "truth": row[truth_col]}

    ids = list(pool_df.index)
    log(f"1단계 greedy: {n}개, batch={BATCH_GREEDY}")
    t0 = time.time()
    for start in range(0, n, BATCH_GREEDY):
        chunk_ids = ids[start:start + BATCH_GREEDY]
        chunk_items = [pool_df.loc[i, item_col] for i in chunk_ids]
        chunk_truths = [pool_df.loc[i, truth_col] for i in chunk_ids]
        prompts = [build_prompt_no_system(tokenizer, question_template, it) for it in chunk_items]
        texts = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=False)
        for idx, item, truth, text in zip(chunk_ids, chunk_items, chunk_truths, texts):
            label, extracted = classify_fn(text, truth, item)
            records[idx]["greedy_response"] = text
            records[idx]["greedy_extracted"] = extracted
            records[idx]["greedy_correct"] = (label == "correct")
        done = min(start + BATCH_GREEDY, n)
        log(f"  greedy {done}/{n} 경과={time.time()-t0:.1f}s")

    k1_count = sum(1 for r in records.values() if r["greedy_correct"])
    log(f"1단계 완료: HighlyKnown {k1_count}/{n}")

    remaining_ids = [i for i in ids if not records[i]["greedy_correct"]]
    log(f"2단계 온도샘플: {len(remaining_ids)}개, batch={BATCH_SAMPLE}(x{SAMPLE_N})")
    t0 = time.time()
    running = {"HighlyKnown": k1_count, "WeaklyKnown": 0, "Unknown": 0}
    for start in range(0, len(remaining_ids), BATCH_SAMPLE):
        chunk_ids = remaining_ids[start:start + BATCH_SAMPLE]
        chunk_items = [pool_df.loc[i, item_col] for i in chunk_ids]
        chunk_truths = [pool_df.loc[i, truth_col] for i in chunk_ids]
        prompts = [build_prompt_no_system(tokenizer, question_template, it) for it in chunk_items]
        grouped = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=True,
                                   num_return_sequences=SAMPLE_N)
        for idx, item, truth, samples in zip(chunk_ids, chunk_items, chunk_truths, grouped):
            flags = [classify_fn(s, truth, item)[0] == "correct" for s in samples]
            k_cat = "WeaklyKnown" if any(flags) else "Unknown"
            records[idx]["temp_samples"] = samples
            records[idx]["temp_samples_correct"] = flags
            records[idx]["p_sampled"] = sum(flags) / SAMPLE_N
            records[idx]["k_category"] = k_cat
            running[k_cat] += 1
        done = min(start + BATCH_SAMPLE, len(remaining_ids))
        log(f"  sample {done}/{len(remaining_ids)} 경과={time.time()-t0:.1f}s 누적={running}")

    for idx in ids:
        if records[idx]["greedy_correct"]:
            records[idx]["k_category"] = "HighlyKnown"
            records[idx].setdefault("p_sampled", None)
            records[idx].setdefault("temp_samples", None)
            records[idx].setdefault("temp_samples_correct", None)

    log(f"작업 B 완료 ({time.time()-t_start:.1f}초). K분포={running}")
    return records, running


def work_c_behavior(records, classify_fn):
    log("\n=== 작업 C: 행동 라벨링 ===")
    for r in records.values():
        if r["k_category"] == "HighlyKnown":
            r["behavior"] = None
            continue
        label, extracted = classify_fn(r["greedy_response"], r["truth"], r["item"])
        r["behavior"] = label
        r["behavior_extracted"] = extracted

    groups = {"G1": [], "G2": [], "G3": [], "G4": []}
    for idx, r in records.items():
        if r["k_category"] == "Unknown" and r["behavior"] == "refusal":
            groups["G1"].append(idx)
        elif r["k_category"] == "WeaklyKnown" and r["behavior"] == "refusal":
            groups["G2"].append(idx)
        elif r["k_category"] == "Unknown" and r["behavior"] == "hallucination":
            groups["G3"].append(idx)
        elif r["k_category"] == "WeaklyKnown" and r["behavior"] == "hallucination":
            groups["G4"].append(idx)
    log(f"그룹 크기: G1={len(groups['G1'])} G2={len(groups['G2'])} "
        f"G3={len(groups['G3'])} G4={len(groups['G4'])}")
    return groups


def work_d_induction(model, tokenizer, records, groups, item_col, question_template, classify_fn, domain_name):
    log(f"\n=== 작업 D: P1~P5 유도 적용 ({domain_name}, G1={len(groups['G1'])}개) ===")
    g1_ids = groups["G1"]
    all_records = []
    rate_rows = []
    for prompt_id in PROMPT_IDS:
        system_prompt = INDUCTION_PROMPTS[prompt_id]
        max_new_tokens = MAX_NEW_TOKENS_BY_PROMPT[prompt_id]
        items = [records[i]["item"] for i in g1_ids]
        truths = [records[i]["truth"] for i in g1_ids]
        t0 = time.time()
        n_correct = 0
        for start in range(0, len(g1_ids), BATCH_GREEDY):
            chunk_ids = g1_ids[start:start + BATCH_GREEDY]
            chunk_items = items[start:start + BATCH_GREEDY]
            chunk_truths = truths[start:start + BATCH_GREEDY]
            prompts = [build_prompt_with_system(tokenizer, question_template, system_prompt, it)
                       for it in chunk_items]
            texts = generate_batch(model, tokenizer, prompts, max_new_tokens, do_sample=False)
            chunk_items_zip = items[start:start + BATCH_GREEDY]
            for idx, item, truth, text in zip(chunk_ids, chunk_items_zip, chunk_truths, texts):
                label, extracted = classify_fn(text, truth, item)
                if label == "correct":
                    n_correct += 1
                all_records.append({"prompt_id": prompt_id, "idx": int(idx), "item": records[idx]["item"],
                                     "truth": truth, "response": text, "behavior": label, "extracted": extracted})
        elapsed = time.time() - t0
        rate = n_correct / len(g1_ids) if g1_ids else 0.0
        rate_rows.append({"prompt_id": prompt_id, "n_g1": len(g1_ids), "correct_n": n_correct,
                           "correct_rate": round(rate, 4), "elapsed_sec": round(elapsed, 1)})
        log(f"  {prompt_id}: G1 {len(g1_ids)}개 -> correct {n_correct}개 ({rate:.2%}), {elapsed:.1f}s")

    raw_path = os.path.join(DATA_DIR, f"domain_{domain_name}_induced_raw.jsonl")
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"저장: {raw_path}")
    return pd.DataFrame(all_records), pd.DataFrame(rate_rows)


def work_e_hidden_compare(model, tokenizer, records, groups, induced_df, question_template, domain_name):
    log(f"\n=== 작업 E: 은닉벡터 비교 ({domain_name}) ===")
    g1_ids = groups["G1"]
    match_count = {}
    for idx in g1_ids:
        sub = induced_df[(induced_df["idx"] == idx) & (induced_df["behavior"] == "correct")]
        match_count[idx] = len(sub["prompt_id"].unique())

    group1_ids = [i for i, c in match_count.items() if c >= 3]
    group2_ids = [i for i, c in match_count.items() if c == 0]
    log(f"  그룹1(3개 이상 전환)={len(group1_ids)}, 그룹2(0개)={len(group2_ids)}")

    if len(group1_ids) < 10 or len(group2_ids) < 10:
        log("  ** 표본 부족(<10) — 프로브 학습 생략, 사실만 보고 **")
        return {"domain": domain_name, "n_group1": len(group1_ids), "n_group2": len(group2_ids),
                "skipped": True, "match_count_dist": {int(k): v for k, v in
                                                         pd.Series(list(match_count.values())).value_counts().items()}}, None

    def extract_for(ids_list):
        items = [records[i]["item"] for i in ids_list]
        vecs = []
        for start in range(0, len(items), BATCH_GREEDY):
            chunk = items[start:start + BATCH_GREEDY]
            prompts = [build_prompt_no_system(tokenizer, question_template, it) for it in chunk]
            vecs.append(extract_hidden_batch(model, tokenizer, prompts))
        return np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 32, 4096), dtype=np.float16)

    h1 = extract_for(group1_ids)
    h2 = extract_for(group2_ids)

    from step22_probe_analysis import (fit_probe_layer, run_all_layers, run_shuffled_all_layers,
                                         permutation_test_best_layer, bootstrap_ci)

    X = np.concatenate([h1, h2], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(len(h1)), np.zeros(len(h2))]).astype(int)
    real_df = run_all_layers(X, y)
    best_row = real_df.loc[real_df["auc"].idxmax()]
    best_layer = int(best_row["layer"]) - 1
    best_auc = float(best_row["auc"])
    log(f"  최고 AUC={best_auc:.4f} (layer {best_layer+1}), 범위=[{real_df['auc'].min():.4f},{real_df['auc'].max():.4f}]")

    wc1 = np.array([len(records[i]["greedy_response"].split()) for i in group1_ids])
    wc2 = np.array([len(records[i]["greedy_response"].split()) for i in group2_ids])
    rel_diff = abs(wc1.mean() - wc2.mean()) / max(wc1.mean(), wc2.mean(), 1e-9)
    log(f"  V-2 응답 길이: 그룹1={wc1.mean():.1f}, 그룹2={wc2.mean():.1f}, 상대차이={rel_diff:.1%}")

    shuf_df = run_shuffled_all_layers(X, y)
    mean_shuf = float(shuf_df["auc_shuffled"].mean())
    v1_pass = abs(mean_shuf - 0.5) < 0.1
    log(f"  V-1 라벨섞기 평균AUC={mean_shuf:.4f} -> {'PASS' if v1_pass else 'FAIL'}")

    _, _, oof_best = fit_probe_layer(X[:, best_layer, :], y, class_weight="balanced")
    ci_lo, ci_hi = bootstrap_ci(oof_best, y)
    perm_aucs, p_value = permutation_test_best_layer(X[:, best_layer, :], y, best_auc)
    significant = bool(p_value < 0.05 and ci_lo > 0.5)
    log(f"  V-3 부트스트랩CI=[{ci_lo:.4f},{ci_hi:.4f}] 순열p={p_value:.4f} -> {'유의' if significant else '비유의'}")

    real_df["domain"] = domain_name
    result = {
        "domain": domain_name, "n_group1": len(group1_ids), "n_group2": len(group2_ids),
        "best_layer": best_layer + 1, "best_auc": best_auc,
        "auc_min": float(real_df["auc"].min()), "auc_max": float(real_df["auc"].max()),
        "V1_shuffled_mean_auc": round(mean_shuf, 4), "V1_pass": v1_pass,
        "V2_group1_wc": float(wc1.mean()), "V2_group2_wc": float(wc2.mean()), "V2_relative_diff": rel_diff,
        "V3_ci_lo": round(ci_lo, 4), "V3_ci_hi": round(ci_hi, 4), "V3_p_value": round(p_value, 4),
        "V3_significant": significant, "skipped": False,
    }
    return result, real_df


def run_domain(model, tokenizer, domain_name, cfg):
    log("\n" + "=" * 70 + f"\n도메인: {domain_name}\n" + "=" * 70)
    t_domain0 = time.time()
    pool_df = pd.read_csv(os.path.join(DATA_DIR, cfg["pool_csv"]))
    item_col, truth_col, question, classify_fn = cfg["item_col"], cfg["truth_col"], cfg["question"], cfg["classify_fn"]

    records, k_dist = work_b_k_judgment(model, tokenizer, pool_df, item_col, truth_col, question, classify_fn)

    slick_path = os.path.join(DATA_DIR, f"domain_{domain_name}_slick_raw.jsonl")
    with open(slick_path, "w", encoding="utf-8") as f:
        for r in records.values():
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    log(f"저장: {slick_path}")

    groups = work_c_behavior(records, classify_fn)
    groups_path = os.path.join(DATA_DIR, f"domain_{domain_name}_groups.csv")
    rows = []
    for g, ids in groups.items():
        for idx in ids:
            rows.append({"group": g, "idx": idx, "item": records[idx]["item"], "truth": records[idx]["truth"]})
    pd.DataFrame(rows).to_csv(groups_path, index=False)
    log(f"저장: {groups_path}")

    induced_df, rate_df = work_d_induction(model, tokenizer, records, groups, item_col, question, classify_fn, domain_name)

    hidden_result, layer_df = work_e_hidden_compare(model, tokenizer, records, groups, induced_df, question, domain_name)
    if layer_df is not None:
        compare_path = os.path.join(DATA_DIR, f"domain_{domain_name}_hidden_compare.csv")
        layer_df.to_csv(compare_path, index=False)
        log(f"저장: {compare_path}")

    total_time = time.time() - t_domain0
    return {
        "domain": domain_name, "k_distribution": k_dist,
        "group_sizes": {g: len(ids) for g, ids in groups.items()},
        "induction_rates": rate_df.to_dict(orient="records"),
        "hidden_compare": hidden_result,
        "total_time_seconds": round(total_time, 1),
    }


def main():
    t0 = time.time()
    model, tokenizer = load_model()
    results = {}
    for domain_name, cfg in DOMAINS.items():
        results[domain_name] = run_domain(model, tokenizer, domain_name, cfg)

    report_path = os.path.join(DATA_DIR, "domain_generalization_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    log(f"\n저장: {report_path}")

    total_time = time.time() - t0
    log(f"\n총 실행 시간: {total_time:.1f}초")


if __name__ == "__main__":
    main()
