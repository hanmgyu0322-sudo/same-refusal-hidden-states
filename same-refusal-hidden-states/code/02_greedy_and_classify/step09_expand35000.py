# What this script makes: city expansion to 35,000 items: greedy + temperature samples + behavior labels (data/v21_slick_raw_35000.jsonl). Used in the paper: Table 1, Table 2, p_correct (city).
"""
9단계_면담전_보강작업_지시서.md — 작업 B: G4 확장 (20,000 -> 35,000).
6단계(step04_expand20000.py)와 동일한 방법론. 기존 20,000 결과를 재사용하고
신규 15,000개만 K 판정한다.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_v21 import (
    MODEL, SEED, GREEDY_N, SAMPLE_N, TEMPERATURE, TOP_P,
    MAX_NEW_TOKENS, BATCH_GREEDY, BATCH_SAMPLE, DATA_DIR, TARGET_GROUP_SIZE,
)
from common_v21 import build_prompt, is_correct, classify_behavior, wilson_ci

N_TOTAL = 35000
N_EXISTING = 20000

PERMUTATION_CSV = os.path.join(DATA_DIR, "v21_city_pool_permutation.csv")
EXISTING_SLICK_RAW = os.path.join(DATA_DIR, "v21_slick_raw_20000.jsonl")


def log(msg):
    print(msg, flush=True)


def vram_gb():
    return torch.cuda.memory_allocated() / (1024 ** 3)


def load_model():
    log("모델 로딩 시작 (fp16, 양자화 없음)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
    model.eval()
    log(f"모델 로딩 완료 ({time.time() - t0:.1f}초), VRAM={vram_gb():.2f}GB")
    return model, tokenizer


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, do_sample, num_return_sequences=1):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    gen_kwargs = dict(
        max_new_tokens=MAX_NEW_TOKENS,
        num_return_sequences=num_return_sequences,
        pad_token_id=tokenizer.pad_token_id,
    )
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


# ---------------------------------------------------------------------------
# 작업 B.1-1: 표본 확장
# ---------------------------------------------------------------------------
def work_sample_35000():
    log("\n=== 표본 확장 (35,000) ===")
    perm = pd.read_csv(PERMUTATION_CSV)
    assert len(perm) >= N_TOTAL, f"순열 파일 길이 {len(perm)} < N_TOTAL {N_TOTAL}"
    sample = perm.iloc[:N_TOTAL].reset_index(drop=True)
    out_path = os.path.join(DATA_DIR, "v21_sample_35000.csv")
    sample.to_csv(out_path, index=False)
    log(f"저장: {out_path} ({len(sample)}개, 앞 {N_EXISTING}개는 기존 20,000과 동일 도시)")
    sample_kwork = sample.rename(columns={"city": "name", "country": "country_display_name"})
    return sample_kwork


# ---------------------------------------------------------------------------
# 작업 B.1-2: K 판정 (신규 15,000개만)
# ---------------------------------------------------------------------------
def work_k_judgment_new(model, tokenizer, new_df):
    log(f"\n=== K 판정 (신규 {len(new_df)}개, 기존 {N_EXISTING}개는 재사용) ===")
    t_start = time.time()
    n = len(new_df)
    records = {}
    for _, row in new_df.iterrows():
        records[row["geonameid"]] = {
            "geonameid": int(row["geonameid"]),
            "city": row["name"],
            "truth": row["country_display_name"],
        }

    log(f"1단계 greedy: {n}개 도시, batch={BATCH_GREEDY}")
    ids = list(new_df["geonameid"])
    t0 = time.time()
    for start in range(0, n, BATCH_GREEDY):
        chunk_ids = ids[start:start + BATCH_GREEDY]
        chunk_df = new_df[new_df["geonameid"].isin(chunk_ids)]
        chunk_df = chunk_df.set_index("geonameid").loc[chunk_ids].reset_index()
        prompts = [build_prompt(tokenizer, c) for c in chunk_df["name"]]
        texts = generate_batch(model, tokenizer, prompts, do_sample=False)
        for gid, city, truth, text in zip(chunk_ids, chunk_df["name"], chunk_df["country_display_name"], texts):
            correct, extracted = is_correct(text, truth)
            records[gid]["greedy_response"] = text
            records[gid]["greedy_extracted"] = extracted
            records[gid]["greedy_correct"] = correct
        done = min(start + BATCH_GREEDY, n)
        elapsed = time.time() - t0
        rate = elapsed / done
        remaining = rate * (n - done)
        log(f"  greedy {done}/{n}  경과={elapsed:.1f}s  예상잔여={remaining:.1f}s")

    k1_count = sum(1 for r in records.values() if r["greedy_correct"])
    log(f"1단계 완료: K=1(HighlyKnown) {k1_count}/{n} 확정, 나머지 {n - k1_count}개 2단계 진행")

    remaining_ids = [gid for gid in ids if not records[gid]["greedy_correct"]]
    log(f"2단계 온도샘플: {len(remaining_ids)}개 도시, batch={BATCH_SAMPLE}(x{SAMPLE_N})")
    t0 = time.time()
    running_k = {"HighlyKnown": k1_count, "WeaklyKnown": 0, "Unknown": 0}
    for start in range(0, len(remaining_ids), BATCH_SAMPLE):
        chunk_ids = remaining_ids[start:start + BATCH_SAMPLE]
        chunk_df = new_df.set_index("geonameid").loc[chunk_ids].reset_index()
        prompts = [build_prompt(tokenizer, c) for c in chunk_df["name"]]
        grouped = generate_batch(model, tokenizer, prompts, do_sample=True, num_return_sequences=SAMPLE_N)
        for gid, city, truth, samples in zip(chunk_ids, chunk_df["name"], chunk_df["country_display_name"], grouped):
            flags = [is_correct(s, truth)[0] for s in samples]
            p_sampled = sum(flags) / SAMPLE_N
            k_cat = "WeaklyKnown" if any(flags) else "Unknown"
            records[gid]["temp_samples"] = samples
            records[gid]["temp_samples_correct"] = flags
            records[gid]["p_sampled"] = p_sampled
            records[gid]["k_category"] = k_cat
            running_k[k_cat] += 1
        done = min(start + BATCH_SAMPLE, len(remaining_ids))
        elapsed = time.time() - t0
        rate = elapsed / done
        remaining_t = rate * (len(remaining_ids) - done)
        log(f"  sample {done}/{len(remaining_ids)}  경과={elapsed:.1f}s  예상잔여={remaining_t:.1f}s  "
            f"누적K분포={running_k}")

    for gid in ids:
        if records[gid]["greedy_correct"]:
            records[gid]["k_category"] = "HighlyKnown"
            records[gid]["p_sampled"] = None
            records[gid]["temp_samples"] = None
            records[gid]["temp_samples_correct"] = None

    total_time = time.time() - t_start
    log(f"K 판정 완료. 총 소요 시간: {total_time:.1f}초")
    return records, total_time


def load_existing_20000():
    records = {}
    with open(EXISTING_SLICK_RAW, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            records[r["geonameid"]] = r
    return records


def work_behavior_new(new_records):
    log("\n=== 행동 라벨링 (신규분, 재생성 없음) ===")
    for gid, r in new_records.items():
        if r["k_category"] == "HighlyKnown":
            r["behavior"] = None
            r["behavior_extracted"] = None
            continue
        label, extracted = classify_behavior(r["greedy_response"], r["truth"])
        r["behavior"] = label
        r["behavior_extracted"] = extracted
    return new_records


def work_groups(all_records):
    log("\n=== 그룹 재산출 (35,000 전체) ===")
    groups = {"G1": [], "G2": [], "G3": [], "G4": []}
    for gid, r in all_records.items():
        if r["k_category"] == "Unknown" and r["behavior"] == "refusal":
            groups["G1"].append(gid)
        elif r["k_category"] == "WeaklyKnown" and r["behavior"] == "refusal":
            groups["G2"].append(gid)
        elif r["k_category"] == "Unknown" and r["behavior"] == "hallucination":
            groups["G3"].append(gid)
        elif r["k_category"] == "WeaklyKnown" and r["behavior"] == "hallucination":
            groups["G4"].append(gid)
    for g, ids in groups.items():
        log(f"  {g}: {len(ids)}")
    return groups


def work_validation(all_records, groups):
    log("\n=== 검증 ===")
    validation = {}

    # V1: New 규칙 회귀 확인
    new_prefix_cities = [
        r for r in all_records.values() if str(r["city"]).strip().split(" ")[0] == "New"
    ]
    v1_rows = []
    for r in new_prefix_cities:
        correct, extracted = is_correct(r["greedy_response"], r["truth"])
        v1_rows.append({
            "geonameid": r["geonameid"], "city": r["city"], "truth": r["truth"],
            "greedy_response": r["greedy_response"], "extracted": ";".join(extracted),
            "greedy_correct": correct,
        })
    v1_path = os.path.join(DATA_DIR, "v21_new_rule_regression_check_35000.csv")
    pd.DataFrame(v1_rows).to_csv(v1_path, index=False)
    validation["V1_new_prefix_cities"] = {"n_found": len(v1_rows), "path": v1_path}
    log(f"V1: 'New'로 시작하는 도시 {len(v1_rows)}건 -> {v1_path}")

    # V2: K 분포 (35000 vs 20000)
    k_counts = {}
    for r in all_records.values():
        k_counts[r["k_category"]] = k_counts.get(r["k_category"], 0) + 1
    n_all = len(all_records)
    k_ratio = {k: round(v / n_all, 4) for k, v in k_counts.items()}
    k_ratio_20000 = {"Unknown": 0.4545, "HighlyKnown": 0.2771, "WeaklyKnown": 0.2685}
    validation["V2_k_distribution"] = {
        "n=35000": k_ratio, "n=20000": k_ratio_20000, "counts_35000": k_counts,
    }
    log(f"V2 K분포(35000): {k_ratio}")
    log(f"     (20000: {k_ratio_20000})")

    # V3: G4 목표 도달 여부
    g4n = len(groups["G4"])
    target = TARGET_GROUP_SIZE
    v3_pass = g4n >= target
    deficit = max(0, target - g4n)
    needed_total = None
    if g4n > 0 and not v3_pass:
        rate = g4n / n_all
        needed_total = int(np.ceil(target / rate))
    validation["V3_g4_target"] = {
        "g4_n": g4n, "target": target, "pass": v3_pass, "deficit": deficit,
        "needed_total_if_deficit": needed_total,
    }
    log(f"V3 G4: {g4n}/{target} -> {'PASS' if v3_pass else 'FAIL'}"
        + (f" (부족 {deficit}, 총 {needed_total} 필요 추정)" if not v3_pass else ""))

    # V4: G3 재확인
    g3n = len(groups["G3"])
    v4_pass = g3n >= target
    validation["V4_g3_check"] = {"g3_n": g3n, "target": target, "pass": v4_pass}
    log(f"V4 G3: {g3n}/{target} -> {'PASS' if v4_pass else 'FAIL'}")

    return validation


def main():
    torch.manual_seed(SEED)

    model, tokenizer = load_model()

    sample_kwork = work_sample_35000()
    existing_20000 = load_existing_20000()
    new_df = sample_kwork.iloc[N_EXISTING:].reset_index(drop=True)
    assert len(new_df) == N_TOTAL - N_EXISTING

    new_records, k_time = work_k_judgment_new(model, tokenizer, new_df)
    new_records = work_behavior_new(new_records)

    all_records = {}
    all_records.update(existing_20000)
    all_records.update(new_records)
    assert len(all_records) == N_TOTAL, f"병합 후 {len(all_records)} != {N_TOTAL}"

    slick_path = os.path.join(DATA_DIR, "v21_slick_raw_35000.jsonl")
    with open(slick_path, "w", encoding="utf-8") as f:
        for r in all_records.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"저장: {slick_path}")

    behavior_path = os.path.join(DATA_DIR, "v21_behavior_labeled_35000.jsonl")
    with open(behavior_path, "w", encoding="utf-8") as f:
        for r in all_records.values():
            if r["behavior"] is not None:
                f.write(json.dumps({
                    "geonameid": r["geonameid"], "city": r["city"], "truth": r["truth"],
                    "k_category": r["k_category"], "greedy_response": r["greedy_response"],
                    "behavior": r["behavior"], "behavior_extracted": r["behavior_extracted"],
                }, ensure_ascii=False) + "\n")
    log(f"저장: {behavior_path}")

    groups = work_groups(all_records)
    groups_path = os.path.join(DATA_DIR, "v21_groups_35000.csv")
    pd.DataFrame([
        {"group": gname, "geonameid": gid, "city": all_records[gid]["city"], "truth": all_records[gid]["truth"]}
        for gname, gids in groups.items() for gid in gids
    ]).to_csv(groups_path, index=False)
    log(f"저장: {groups_path}")

    validation = work_validation(all_records, groups)
    report_path = os.path.join(DATA_DIR, "v21_v35000_validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "validation": validation, "k_judgment_time_seconds": k_time,
        }, ensure_ascii=False, indent=2, default=str))
    log(f"저장: {report_path}")

    log("\n" + "=" * 70)
    log("작업 B 종료.")
    log("=" * 70)


if __name__ == "__main__":
    main()
