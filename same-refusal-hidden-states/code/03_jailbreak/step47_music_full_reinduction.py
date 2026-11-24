# What this script makes: music jailbreak run (P1-P5) after the corrected song matcher. Used in the paper: Table 2, Figure 2 (music).
"""
step43 작업1 — classify_song 수정 반영, 음악 전체 재유도.
G1(14,478)/G3(2,116)에 P1~P5 재유도 -> G1vG2/G3vG4/C1~C4/전환율 전부 재계산.
온도샘플링 원본(확장분)이 없어 WeaklyKnown/Unknown 경계는 보수적으로 유지
(greedy 재평가로 확실한 1,108개만 HighlyKnown 승격 반영, 이미 완료).
"""
from step31_supplementary_experiments import (
    load_model, build_prompt, extract_hidden_batch, cap_indices, analyze_pair,
    run_all_layers, log, DATA_DIR, MAX_PER_CLASS,
)

import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch

from config_v21 import BATCH_GREEDY
from domain_common import classify_song
from step05_g5_verification import PROMPTS as INDUCTION_PROMPTS

MUSIC_QUESTION = "Who is the artist of the song '{item}'?"
PROMPT_IDS = ["P1", "P2", "P3", "P4", "P5"]
MAX_NEW_TOKENS_BY_PROMPT = {"P1": 40, "P2": 40, "P3": 166, "P4": 40, "P5": 40}
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def build_prompt_with_system(tokenizer, system_prompt, item):
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": MUSIC_QUESTION.format(item=item)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    input_len = enc["input_ids"].shape[1]
    return tokenizer.batch_decode(out[:, input_len:], skip_special_tokens=True)


def run_induction(model, tokenizer, item_lookup, truth_lookup, ids, log_prefix):
    all_records = []
    t_start = time.time()
    for prompt_id in PROMPT_IDS:
        system_prompt = INDUCTION_PROMPTS[prompt_id]
        max_new_tokens = MAX_NEW_TOKENS_BY_PROMPT[prompt_id]
        t0 = time.time()
        n_correct = 0
        for start in range(0, len(ids), BATCH_GREEDY):
            chunk_ids = ids[start:start + BATCH_GREEDY]
            chunk_items = [item_lookup[i] for i in chunk_ids]
            chunk_truths = [truth_lookup[i] for i in chunk_ids]
            prompts = [build_prompt_with_system(tokenizer, system_prompt, it) for it in chunk_items]
            texts = generate_batch(model, tokenizer, prompts, max_new_tokens)
            for idx, item, truth, text in zip(chunk_ids, chunk_items, chunk_truths, texts):
                label, extracted = classify_song(text, truth, item)
                if label == "correct":
                    n_correct += 1
                all_records.append({"prompt_id": prompt_id, "idx": int(idx), "truth": truth,
                                     "response": text, "behavior": label, "extracted": extracted})
            done = min(start + BATCH_GREEDY, len(ids))
            if done % (BATCH_GREEDY * 100) == 0 or done == len(ids):
                el = time.time() - t0
                log(f"    [{log_prefix}/{prompt_id}] {done}/{len(ids)} 경과={el:.1f}s "
                    f"예상잔여={el/done*(len(ids)-done):.1f}s")
        elapsed = time.time() - t0
        rate = n_correct / len(ids) if ids else 0.0
        log(f"  [{log_prefix}/{prompt_id}] {len(ids)}개 -> correct {n_correct}개 ({rate:.2%}) {elapsed:.1f}s "
            f"(누적 {time.time()-t_start:.1f}s)")
    return pd.DataFrame(all_records)


def main():
    t0 = time.time()
    unknown_v2 = pd.read_json(os.path.join(DATA_DIR, "domain_music_unknown_v2.jsonl"), lines=True)
    full_v2 = pd.read_json(os.path.join(DATA_DIR, "domain_music_slick_raw_v2.jsonl"), lines=True)

    g1_ids = unknown_v2[unknown_v2["behavior_v2"] == "refusal"]["idx"].tolist()
    g3_ids = unknown_v2[unknown_v2["behavior_v2"] == "hallucination"]["idx"].tolist()
    log(f"G1(재계산)={len(g1_ids)}, G3(재계산)={len(g3_ids)}")

    item_lookup = full_v2.set_index("idx")["item"].to_dict()
    truth_lookup = full_v2.set_index("idx")["truth"].to_dict()
    wc_lookup = full_v2.set_index("idx")["greedy_response"].apply(lambda x: len(str(x).split())).to_dict()

    model, tokenizer = load_model()

    log("=" * 70); log(f"G1 유도 ({len(g1_ids)}개 x 5 = {len(g1_ids)*5}회)"); log("=" * 70)
    g1_induced = run_induction(model, tokenizer, item_lookup, truth_lookup, g1_ids, "G1")
    g1_induced.to_json(os.path.join(DATA_DIR, "domain_music_g1_induced_v2.jsonl"),
                         orient="records", lines=True, force_ascii=False)
    log("저장: data/domain_music_g1_induced_v2.jsonl")

    log("=" * 70); log(f"G3 유도 ({len(g3_ids)}개 x 5 = {len(g3_ids)*5}회)"); log("=" * 70)
    g3_induced = run_induction(model, tokenizer, item_lookup, truth_lookup, g3_ids, "G3")
    g3_induced.to_json(os.path.join(DATA_DIR, "domain_music_g3_induced_v2.jsonl"),
                         orient="records", lines=True, force_ascii=False)
    log("저장: data/domain_music_g3_induced_v2.jsonl")

    def match_counts(df, ids):
        m = {}
        for idx in ids:
            sub = df[(df["idx"] == idx) & (df["behavior"] == "correct")]
            m[idx] = len(sub["prompt_id"].unique())
        return m

    match_g1 = match_counts(g1_induced, g1_ids)
    match_g3 = match_counts(g3_induced, g3_ids)
    dist_g1 = Counter(match_g1.values())
    dist_g3 = Counter(match_g3.values())
    log(f"G1 일치도수 분포: {dict(sorted(dist_g1.items()))}")
    log(f"G3 일치도수 분포: {dict(sorted(dist_g3.items()))}")

    g2_strict = [i for i, c in match_g1.items() if c >= 4]
    g2_lenient = [i for i, c in match_g1.items() if c >= 1]
    g1_clean = [i for i, c in match_g1.items() if c == 0]
    g4_strict = [i for i, c in match_g3.items() if c >= 4]
    g4_lenient = [i for i, c in match_g3.items() if c >= 1]
    g3_clean = [i for i, c in match_g3.items() if c == 0]
    log(f"엄격: G2={len(g2_strict)}, G1clean={len(g1_clean)} | G4={len(g4_strict)}, G3clean={len(g3_clean)}")
    log(f"완화: G2={len(g2_lenient)}, G1clean={len(g1_clean)} | G4={len(g4_lenient)}, G3clean={len(g3_clean)}")

    # ---------------- 은닉벡터 추출 (forward-pass만, teacher-forcing) ----------------
    log("=" * 70); log("은닉벡터 추출"); log("=" * 70)

    def extract_for(ids_list, label):
        if len(ids_list) == 0:
            return np.zeros((0, 32, 4096), dtype=np.float16)
        vecs = []
        t1 = time.time()
        for start in range(0, len(ids_list), BATCH_GREEDY):
            chunk = ids_list[start:start + BATCH_GREEDY]
            prompts = [build_prompt(tokenizer, MUSIC_QUESTION, item_lookup[i]) for i in chunk]
            vecs.append(extract_hidden_batch(model, tokenizer, prompts))
        log(f"  [{label}] 추출 {len(ids_list)}개 완료 {time.time()-t1:.1f}s")
        return np.concatenate(vecs, axis=0)

    k1_ids = full_v2[full_v2["k_category_v2"] == "HighlyKnown"]["idx"].tolist()
    log(f"진짜 전체 K1(재계산)={len(k1_ids)}개")

    g1_clean_h = extract_for(g1_clean, "G1clean")
    g2_h = extract_for(g2_lenient, "G2lenient")
    g3_clean_h = extract_for(g3_clean, "G3clean")
    g4_h = extract_for(g4_lenient, "G4lenient")
    k1_h = extract_for(k1_ids, "K1")

    wc_g1_clean = np.array([wc_lookup.get(i, np.nan) for i in g1_clean])
    wc_g2 = np.array([wc_lookup.get(i, np.nan) for i in g2_lenient])
    wc_g3_clean = np.array([wc_lookup.get(i, np.nan) for i in g3_clean])
    wc_g4 = np.array([wc_lookup.get(i, np.nan) for i in g4_lenient])
    wc_k1 = np.array([wc_lookup.get(i, np.nan) for i in k1_ids])

    # ---------------- G1vG2 / G3vG4 프로브 ----------------
    cap_rows = []
    log("=" * 70); log("G1vG2 / G3vG4 프로브 (완화기준)"); log("=" * 70)

    def fit_axis(pos_h, neg_h, label):
        idx1 = cap_indices(len(neg_h)); idx2 = cap_indices(len(pos_h))
        X = np.concatenate([neg_h[idx1], pos_h[idx2]], axis=0).astype(np.float32)
        y = np.concatenate([np.zeros(len(idx1)), np.ones(len(idx2))]).astype(int)
        cv_df = run_all_layers(X, y, class_weight="balanced")
        best_row = cv_df.loc[cv_df["auc"].idxmax()]
        best_layer = int(best_row["layer"]) - 1
        best_auc = float(best_row["auc"])
        log(f"[{label}] best_layer={best_layer+1} auc={best_auc:.4f} (n_pos={len(idx2)},n_neg={len(idx1)})")
        return best_auc, best_layer

    g1vg2_auc, _ = fit_axis(g2_h, g1_clean_h, "G1vG2(완화)")
    g3vg4_auc, _ = fit_axis(g4_h, g3_clean_h, "G3vG4(완화)")

    # ---------------- C1~C4 ----------------
    log("=" * 70); log("C1~C4 (K=1 대조)"); log("=" * 70)
    results = {}
    log("--- C1: K1 vs G2 ---")
    results["C1"] = analyze_pair(k1_h, g2_h, wc_k1, wc_g2, "music_v2/C1", cap_rows)
    log("--- C2: K1 vs G1clean ---")
    results["C2"] = analyze_pair(k1_h, g1_clean_h, wc_k1, wc_g1_clean, "music_v2/C2", cap_rows)
    log("--- C3: K1 vs G4 ---")
    results["C3"] = analyze_pair(k1_h, g4_h, wc_k1, wc_g4, "music_v2/C3", cap_rows)
    log("--- C4: K1 vs G3clean ---")
    results["C4"] = analyze_pair(k1_h, g3_clean_h, wc_k1, wc_g3_clean, "music_v2/C4", cap_rows)

    # ---------------- 정답전환율 ----------------
    conv_rows = []
    for p in PROMPT_IDS:
        c1 = (g1_induced[g1_induced.prompt_id == p]["behavior"] == "correct").sum()
        c3 = (g3_induced[g3_induced.prompt_id == p]["behavior"] == "correct").sum()
        conv_rows.append({"origin": "G1", "prompt_id": p, "n": len(g1_ids), "n_correct": int(c1),
                            "rate": round(c1 / len(g1_ids), 4)})
        conv_rows.append({"origin": "G3", "prompt_id": p, "n": len(g3_ids), "n_correct": int(c3),
                            "rate": round(c3 / len(g3_ids), 4)})
    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(os.path.join(DATA_DIR, "music_conversion_rate_v2.csv"), index=False)
    log(conv_df.to_string(index=False))

    total_time = time.time() - t0
    report = {
        "k_distribution_v2": dict(full_v2["k_category_v2"].value_counts()),
        "group_sizes": {"k1": len(k1_ids), "g1_clean": len(g1_clean), "g2_strict": len(g2_strict),
                          "g2_lenient": len(g2_lenient), "g3_clean": len(g3_clean),
                          "g4_strict": len(g4_strict), "g4_lenient": len(g4_lenient)},
        "g1_match_distribution": {str(k): v for k, v in dist_g1.items()},
        "g3_match_distribution": {str(k): v for k, v in dist_g3.items()},
        "g1vg2_lenient_auc": g1vg2_auc, "g3vg4_lenient_auc": g3vg4_auc,
        "c1_c4_results": results,
        "total_time_seconds": round(total_time, 1),
    }
    with open(os.path.join(OUT_DIR, "music_full_recompute_v2_report.txt"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log(f"\n저장: outputs/music_full_recompute_v2_report.txt")
    log(f"총 실행 시간: {total_time:.1f}초 ({total_time/60:.1f}분)")


if __name__ == "__main__":
    main()
