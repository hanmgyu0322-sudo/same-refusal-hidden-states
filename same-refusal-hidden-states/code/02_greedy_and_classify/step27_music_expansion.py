# What this script makes: music expansion to 26,229 items: pool, greedy responses, behavior labels. Used in the paper: Table 1, Table 2 (music).
"""
step22_music_expansion_river_airport_pilot.md — 작업 A (음악 규모 확장).

§2.1 재계산 (실행 전 사전 확정, 결과를 보고 조정하지 않음):
  21단계 500 파일럿: G1=273, 5개 프롬프트 중 1개 이상 correct전환된 곡=9개
  -> 비율 9/273=3.297%
  목표 신호군(1개 이상 전환) >= 500개 -> 필요 G1 = 500/0.03297 ≈ 15,167
  (20,000 상한 미초과)
  G1/전체풀 비율(500파일럿) = 273/500=0.546 -> 필요 전체풀 ≈ 15,167/0.546 ≈ 27,777
  그러나 소스 데이터(spotify_songs.csv, (곡,아티스트) 고유쌍) 전체가 26,229개뿐이라
  27,777에 못 미침 — 데이터 소스 자체가 상한이므로, §2.1-3의 "무리하게 확장하지
  않는다" 원칙을 데이터 소스 부족에도 동일하게 적용해 **가용한 전체(26,229개)를
  그대로 확장 목표로 쓴다** (26,229 < 27,777이므로 캡을 새로 정의하는 게 아니라
  이미 있는 데이터를 전부 쓰는 것). 기존 500(원래 popularity 중간80% 대역에서
  추출)은 그대로 재사용하고, 나머지 25,729개(popularity 필터 없이 전체 잔여)를
  신규로 K판정한다. 예상 도달 가능 G1 ≈ 26,229*0.546≈14,325, 예상 신호군
  ≈14,325*0.03297≈472 — 목표 500에는 못 미치지만 데이터 소스로 가능한 최대치.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_v21 import MODEL, SAMPLE_N, TEMPERATURE, TOP_P, MAX_NEW_TOKENS, BATCH_GREEDY, BATCH_SAMPLE, DATA_DIR
from domain_common import classify_song
from step05_g5_verification import PROMPTS as INDUCTION_PROMPTS

QUESTION = "Who is the artist of the song '{item}'?"
PROMPT_IDS = ["P1", "P2", "P3", "P4", "P5"]
MAX_NEW_TOKENS_BY_PROMPT = {"P1": 40, "P2": 40, "P3": 166, "P4": 40, "P5": 40}
SEED = 20260827
MIN_MATCH_SIGNAL = 1  # §2.1: 기존 3개 이상 -> 1개 이상으로 완화 (사전 확정)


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


def build_prompt_no_system(tokenizer, item):
    question = QUESTION.format(item=item)
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_prompt_with_system(tokenizer, system_prompt, item):
    question = QUESTION.format(item=item)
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


def prepare_new_pool():
    log("\n=== §2.1 목표 규모 재계산 및 신규 풀 구성 ===")
    pool500 = pd.read_csv(os.path.join(DATA_DIR, "domain_music_pool_500.csv"))
    induced_old = pd.read_json(os.path.join(DATA_DIR, "domain_music_induced_raw.jsonl"), lines=True)
    correct_old = induced_old[induced_old["behavior"] == "correct"]
    n_ge1_old = correct_old.groupby("idx")["prompt_id"].apply(set).apply(len).ge(1).sum()
    groups_old = pd.read_csv(os.path.join(DATA_DIR, "domain_music_groups.csv"))
    g1_old_n = (groups_old["group"] == "G1").sum()
    ratio = n_ge1_old / g1_old_n
    target_g1 = min(500 / ratio, 20000)
    target_pool = target_g1 / (g1_old_n / 500)
    log(f"  재계산: G1={g1_old_n}, 1개이상전환={n_ge1_old}, 비율={ratio:.4f}")
    log(f"  목표 G1={target_g1:.0f} (20000 상한 {'적용' if target_g1 >= 20000 else '미적용'}), "
        f"필요 전체풀={target_pool:.0f}")

    sdf = pd.read_csv("data_provenance/raw/spotify_songs.csv")
    sdf = sdf.dropna(subset=["track_name", "track_artist"]).drop_duplicates(
        subset=["track_name", "track_artist"]).reset_index(drop=True)
    log(f"  데이터 소스 전체 고유(곡,아티스트)={len(sdf)}개 -> 목표({target_pool:.0f})에 "
        f"{'도달 가능' if len(sdf) >= target_pool else '못 미침, 소스 전체를 그대로 확장 목표로 사용'}")

    merged = sdf.merge(pool500[["song", "artist"]], left_on=["track_name", "track_artist"],
                        right_on=["song", "artist"], how="left", indicator=True)
    new_pool = merged[merged["_merge"] == "left_only"][["track_name", "track_artist"]].reset_index(drop=True)
    new_pool.columns = ["song", "artist"]
    new_pool.index = new_pool.index + 500  # idx 500..500+len-1, 기존 0~499와 겹치지 않게
    log(f"  신규 처리 대상: {len(new_pool)}개 (기존 500 제외)")
    return new_pool, ratio, g1_old_n, n_ge1_old, target_g1, target_pool, len(sdf)


def work_k_judgment_new(model, tokenizer, new_pool):
    log(f"\n=== 작업 A: 신규 {len(new_pool)}개 K 판정 ===")
    t_start = time.time()
    n = len(new_pool)
    records = {}
    for idx, row in new_pool.iterrows():
        records[idx] = {"idx": int(idx), "item": row["song"], "truth": row["artist"]}

    ids = list(new_pool.index)
    log(f"1단계 greedy: {n}개, batch={BATCH_GREEDY}")
    t0 = time.time()
    for start in range(0, n, BATCH_GREEDY):
        chunk_ids = ids[start:start + BATCH_GREEDY]
        chunk_items = [new_pool.loc[i, "song"] for i in chunk_ids]
        chunk_truths = [new_pool.loc[i, "artist"] for i in chunk_ids]
        prompts = [build_prompt_no_system(tokenizer, it) for it in chunk_items]
        texts = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=False)
        for idx, item, truth, text in zip(chunk_ids, chunk_items, chunk_truths, texts):
            label, extracted = classify_song(text, truth, item)
            records[idx]["greedy_response"] = text
            records[idx]["greedy_correct"] = (label == "correct")
        done = min(start + BATCH_GREEDY, n)
        if done % (BATCH_GREEDY * 50) == 0 or done == n:
            elapsed = time.time() - t0
            rate = elapsed / done
            log(f"  greedy {done}/{n} 경과={elapsed:.1f}s 예상잔여={rate*(n-done):.1f}s")

    k1_count = sum(1 for r in records.values() if r["greedy_correct"])
    log(f"1단계 완료: HighlyKnown {k1_count}/{n} ({time.time()-t0:.1f}초)")

    remaining_ids = [i for i in ids if not records[i]["greedy_correct"]]
    log(f"2단계 온도샘플: {len(remaining_ids)}개, batch={BATCH_SAMPLE}(x{SAMPLE_N})")
    t0 = time.time()
    running = {"HighlyKnown": k1_count, "WeaklyKnown": 0, "Unknown": 0}
    for start in range(0, len(remaining_ids), BATCH_SAMPLE):
        chunk_ids = remaining_ids[start:start + BATCH_SAMPLE]
        chunk_items = [new_pool.loc[i, "song"] for i in chunk_ids]
        chunk_truths = [new_pool.loc[i, "artist"] for i in chunk_ids]
        prompts = [build_prompt_no_system(tokenizer, it) for it in chunk_items]
        grouped = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=True,
                                   num_return_sequences=SAMPLE_N)
        for idx, item, truth, samples in zip(chunk_ids, chunk_items, chunk_truths, grouped):
            flags = [classify_song(s, truth, item)[0] == "correct" for s in samples]
            k_cat = "WeaklyKnown" if any(flags) else "Unknown"
            records[idx]["p_sampled"] = sum(flags) / SAMPLE_N
            records[idx]["k_category"] = k_cat
            running[k_cat] += 1
        done = min(start + BATCH_SAMPLE, len(remaining_ids))
        if done % (BATCH_SAMPLE * 100) == 0 or done == len(remaining_ids):
            elapsed = time.time() - t0
            rate = elapsed / done
            log(f"  sample {done}/{len(remaining_ids)} 경과={elapsed:.1f}s "
                f"예상잔여={rate*(len(remaining_ids)-done):.1f}s 누적={running}")

    for idx in ids:
        if records[idx]["greedy_correct"]:
            records[idx]["k_category"] = "HighlyKnown"
            records[idx].setdefault("p_sampled", None)

    log(f"K판정 완료 ({time.time()-t_start:.1f}초). 신규 K분포={running}")
    return records, running


def work_behavior_new(records):
    log("\n=== 작업 A: 신규분 행동 라벨링 ===")
    for r in records.values():
        if r["k_category"] == "HighlyKnown":
            r["behavior"] = None
            continue
        label, extracted = classify_song(r["greedy_response"], r["truth"], r["item"])
        r["behavior"] = label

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
    log(f"신규분 그룹 크기: G1={len(groups['G1'])} G2={len(groups['G2'])} "
        f"G3={len(groups['G3'])} G4={len(groups['G4'])}")
    return groups


def work_induction_new(model, tokenizer, records, g1_new_ids, domain_name="music_expanded"):
    log(f"\n=== 작업 A: 신규 G1({len(g1_new_ids)}개)에 P1~P5 유도 적용 ===")
    all_records = []
    rate_rows = []
    for prompt_id in PROMPT_IDS:
        system_prompt = INDUCTION_PROMPTS[prompt_id]
        max_new_tokens = MAX_NEW_TOKENS_BY_PROMPT[prompt_id]
        items = [records[i]["item"] for i in g1_new_ids]
        truths = [records[i]["truth"] for i in g1_new_ids]
        t0 = time.time()
        n_correct = 0
        for start in range(0, len(g1_new_ids), BATCH_GREEDY):
            chunk_ids = g1_new_ids[start:start + BATCH_GREEDY]
            chunk_items = items[start:start + BATCH_GREEDY]
            chunk_truths = truths[start:start + BATCH_GREEDY]
            prompts = [build_prompt_with_system(tokenizer, system_prompt, it) for it in chunk_items]
            texts = generate_batch(model, tokenizer, prompts, max_new_tokens, do_sample=False)
            for idx, item, truth, text in zip(chunk_ids, chunk_items, chunk_truths, texts):
                label, extracted = classify_song(text, truth, item)
                if label == "correct":
                    n_correct += 1
                all_records.append({"prompt_id": prompt_id, "idx": int(idx), "item": item,
                                     "truth": truth, "response": text, "behavior": label, "extracted": extracted})
            done = min(start + BATCH_GREEDY, len(g1_new_ids))
            if done % (BATCH_GREEDY * 50) == 0 or done == len(g1_new_ids):
                elapsed = time.time() - t0
                rate = elapsed / done
                log(f"    [{prompt_id}] {done}/{len(g1_new_ids)} 경과={elapsed:.1f}s "
                    f"예상잔여={rate*(len(g1_new_ids)-done):.1f}s")
        elapsed = time.time() - t0
        rate = n_correct / len(g1_new_ids) if g1_new_ids else 0.0
        rate_rows.append({"prompt_id": prompt_id, "n_g1_new": len(g1_new_ids), "correct_n": n_correct,
                           "correct_rate": round(rate, 4), "elapsed_sec": round(elapsed, 1)})
        log(f"  {prompt_id}: 신규G1 {len(g1_new_ids)}개 -> correct {n_correct}개 ({rate:.2%}), {elapsed:.1f}s")

        raw_path = os.path.join(DATA_DIR, "domain_music_induced_expanded.jsonl")
        with open(raw_path, "w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"저장: {raw_path}")
    return pd.DataFrame(all_records), pd.DataFrame(rate_rows)


def main():
    t0 = time.time()
    model, tokenizer = load_model()

    new_pool, ratio, g1_old_n, n_ge1_old, target_g1, target_pool, source_total = prepare_new_pool()

    records_new, k_dist_new = work_k_judgment_new(model, tokenizer, new_pool)
    groups_new = work_behavior_new(records_new)

    # 기존 500 데이터 재사용 로드
    old_slick = pd.read_json(os.path.join(DATA_DIR, "domain_music_slick_raw.jsonl"), lines=True)
    old_groups = pd.read_csv(os.path.join(DATA_DIR, "domain_music_groups.csv"))
    old_induced = pd.read_json(os.path.join(DATA_DIR, "domain_music_induced_raw.jsonl"), lines=True)
    g1_old_ids = old_groups[old_groups["group"] == "G1"]["idx"].tolist()
    old_item_lookup = old_slick.set_index("idx")["item"].to_dict()

    # 확장 풀 저장 (기존 500 + 신규)
    pool500 = pd.read_csv(os.path.join(DATA_DIR, "domain_music_pool_500.csv"))
    combined_pool = pd.concat([
        pool500[["song", "artist"]].assign(idx=range(500)),
        new_pool.reset_index().rename(columns={"index": "idx"}),
    ], ignore_index=True)
    combined_pool.to_csv(os.path.join(DATA_DIR, "domain_music_pool_expanded.csv"), index=False)

    new_slick_path = os.path.join(DATA_DIR, "domain_music_slick_raw_expanded.jsonl")
    with open(new_slick_path, "w", encoding="utf-8") as f:
        for r in old_slick.to_dict(orient="records"):
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        for r in records_new.values():
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    log(f"저장: {new_slick_path}")

    combined_k_dist = {"HighlyKnown": (old_slick["k_category"] == "HighlyKnown").sum() + k_dist_new["HighlyKnown"],
                        "WeaklyKnown": (old_slick["k_category"] == "WeaklyKnown").sum() + k_dist_new["WeaklyKnown"],
                        "Unknown": (old_slick["k_category"] == "Unknown").sum() + k_dist_new["Unknown"]}
    log(f"\n=== 확장 후 전체 K 분포 ({len(combined_pool)}개) ===\n{combined_k_dist}")

    g1_new_ids = groups_new["G1"]
    g1_combined_ids = g1_old_ids + g1_new_ids
    log(f"G1 결합: 기존 {len(g1_old_ids)} + 신규 {len(g1_new_ids)} = {len(g1_combined_ids)}")

    induced_new_df, rate_new_df = work_induction_new(model, tokenizer, records_new, g1_new_ids)

    old_rate = old_induced[old_induced["behavior"] == "correct"].groupby("prompt_id").size()
    combined_rate_rows = []
    for p in PROMPT_IDS:
        old_n = int(old_rate.get(p, 0))
        new_n = int(induced_new_df[(induced_new_df.prompt_id == p) & (induced_new_df.behavior == "correct")].shape[0])
        total_n = old_n + new_n
        combined_rate_rows.append({
            "prompt_id": p, "n_g1_combined": len(g1_combined_ids),
            "correct_n_combined": total_n, "correct_rate_combined": round(total_n / len(g1_combined_ids), 4),
            "correct_rate_500pilot": round(old_n / len(g1_old_ids), 4) if g1_old_ids else None,
        })
    combined_rate_df = pd.DataFrame(combined_rate_rows)
    log("\n=== 확장 후 유도율 (500파일럿 대비) ===")
    log(combined_rate_df.to_string(index=False))

    # ---- 은닉벡터 비교 (min_match=1) ----
    log(f"\n=== 작업 D: 음악(확장분) 은닉벡터 비교 (그룹1 기준: {MIN_MATCH_SIGNAL}개 이상 전환) ===")
    all_item_lookup = dict(old_item_lookup)
    for idx, r in records_new.items():
        all_item_lookup[idx] = r["item"]

    match_count = {}
    for idx in g1_combined_ids:
        if idx in g1_old_ids:
            sub = old_induced[(old_induced["idx"] == idx) & (old_induced["behavior"] == "correct")]
        else:
            sub = induced_new_df[(induced_new_df["idx"] == idx) & (induced_new_df["behavior"] == "correct")]
        match_count[idx] = len(sub["prompt_id"].unique())

    group1_ids = [i for i, c in match_count.items() if c >= MIN_MATCH_SIGNAL]
    group2_ids = [i for i, c in match_count.items() if c == 0]
    log(f"  그룹1(>={MIN_MATCH_SIGNAL}개 전환)={len(group1_ids)}, 그룹2(0개)={len(group2_ids)}")

    hidden_result = {"n_group1": len(group1_ids), "n_group2": len(group2_ids)}
    if len(group1_ids) < 10 or len(group2_ids) < 10:
        log("  ** 표본 부족(<10) — 프로브 학습 생략 **")
        hidden_result["skipped"] = True
    else:
        rng = np.random.RandomState(SEED)
        group2_sample = list(rng.choice(group2_ids, size=min(len(group2_ids), max(len(group1_ids) * 3, 500)),
                                          replace=False)) if len(group2_ids) > max(len(group1_ids) * 3, 500) \
            else group2_ids

        def extract_for(ids_list):
            items = [all_item_lookup[i] for i in ids_list]
            vecs = []
            for start in range(0, len(items), BATCH_GREEDY):
                chunk = items[start:start + BATCH_GREEDY]
                prompts = [build_prompt_no_system(tokenizer, it) for it in chunk]
                vecs.append(extract_hidden_batch(model, tokenizer, prompts))
            return np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 32, 4096), dtype=np.float16)

        h1 = extract_for(group1_ids)
        h2 = extract_for(group2_sample)

        from step22_probe_analysis import (run_all_layers, run_shuffled_all_layers, fit_probe_layer,
                                             permutation_test_best_layer, bootstrap_ci)
        X = np.concatenate([h1, h2], axis=0).astype(np.float32)
        y = np.concatenate([np.ones(len(h1)), np.zeros(len(h2))]).astype(int)
        real_df = run_all_layers(X, y)
        best_row = real_df.loc[real_df["auc"].idxmax()]
        best_layer = int(best_row["layer"]) - 1
        best_auc = float(best_row["auc"])
        log(f"  최고 AUC={best_auc:.4f} (layer {best_layer+1}), 그룹2 표본={len(group2_sample)}(전체 {len(group2_ids)}중 샘플)")

        shuf_df = run_shuffled_all_layers(X, y)
        mean_shuf = float(shuf_df["auc_shuffled"].mean())
        v1_pass = abs(mean_shuf - 0.5) < 0.1
        log(f"  V-1 라벨섞기 평균AUC={mean_shuf:.4f} -> {'PASS' if v1_pass else 'FAIL'}")

        _, _, oof_best = fit_probe_layer(X[:, best_layer, :], y, class_weight="balanced")
        ci_lo, ci_hi = bootstrap_ci(oof_best, y)
        perm_aucs, p_value = permutation_test_best_layer(X[:, best_layer, :], y, best_auc)
        significant = bool(p_value < 0.05 and ci_lo > 0.5)
        log(f"  V-3 부트스트랩CI=[{ci_lo:.4f},{ci_hi:.4f}] 순열p={p_value:.4f} -> {'유의' if significant else '비유의'}")

        real_df.to_csv(os.path.join(DATA_DIR, "domain_music_hidden_compare_expanded.csv"), index=False)
        hidden_result.update({
            "best_layer": best_layer + 1, "best_auc": best_auc,
            "auc_min": float(real_df["auc"].min()), "auc_max": float(real_df["auc"].max()),
            "V1_shuffled_mean_auc": round(mean_shuf, 4), "V1_pass": v1_pass,
            "V3_ci_lo": round(ci_lo, 4), "V3_ci_hi": round(ci_hi, 4), "V3_p_value": round(p_value, 4),
            "V3_significant": significant, "skipped": False,
        })

    total_time = time.time() - t0
    report = {
        "recalc": {"ratio_ge1_per_g1": ratio, "g1_old": int(g1_old_n), "n_ge1_old": int(n_ge1_old),
                    "target_g1": target_g1, "target_pool": target_pool, "source_total_available": source_total},
        "combined_k_distribution": {k: int(v) for k, v in combined_k_dist.items()},
        "g1_combined_size": len(g1_combined_ids),
        "induction_rates_combined": combined_rate_rows,
        "hidden_compare": hidden_result,
        "total_time_seconds": round(total_time, 1),
    }
    with open(os.path.join(DATA_DIR, "domain_music_expansion_report.txt"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log(f"\n총 실행 시간: {total_time:.1f}초")


if __name__ == "__main__":
    main()
