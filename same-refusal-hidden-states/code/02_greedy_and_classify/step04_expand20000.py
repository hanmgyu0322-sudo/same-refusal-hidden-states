# What this script makes: city expansion to 20,000 items: greedy + temperature samples + behavior labels. Used in the paper: Table 1, Table 2 (city).
"""
6단계_20000확장_G5시험_지시서.md — 작업 A~F.
표본을 20,000개로 확장해 K판정/행동라벨/G1~G4를 재산출한다.
기존 500개(5단계 버그수정본)는 재사용하고, 신규 19,500개만 새로 K판정한다.
G5(작업 E)는 v18_prompt_candidates.json 부재로 스킵한다 (§0.4, 확인 결과
서버 전체에서 파일을 찾지 못함 — 임의 재구성하지 않고 여기서 멈춰 보고).
작업 F가 끝나면 멈추고 보고한다.
"""

import json
import os
import random
import statistics
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_v21 import (
    MODEL, SEED, GREEDY_N, SAMPLE_N, TEMPERATURE, TOP_P,
    MAX_NEW_TOKENS, BATCH_GREEDY, BATCH_SAMPLE, CITY_POOL_CSV, DATA_DIR,
    TARGET_GROUP_SIZE,
)
from common_v21 import (
    build_prompt, is_correct, classify_behavior, extract_countries,
    canonicalize, wilson_ci,
)

N_TOTAL = 20000                 # [설계] 6단계 지시서 §2
N_PILOT_EXISTING = 500          # 기존 파일럿, 재사용 대상

PERMUTATION_CSV = os.path.join(DATA_DIR, "v21_city_pool_permutation.csv")
EXISTING_SLICK_RAW = os.path.join(DATA_DIR, "v21_slick_raw_fixed.jsonl")
EXISTING_BEHAVIOR = os.path.join(DATA_DIR, "v21_behavior_labeled_fixed.jsonl")
V18_PROMPT_FILE = os.path.join(DATA_DIR, "v18_prompt_candidates.json")

# G5 파라미터 (§2.1) — 참고용으로 남겨둠. 실행은 V18_PROMPT_FILE 존재 시에만.
N_G5_SUBSET = 1000
G5_PROMPTS = ["P1", "P2", "P4", "P5"]
G5_GREEDY_N = 1
G5_MAX_NEW_TOKENS = 40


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
def generate_batch(model, tokenizer, prompts, do_sample, num_return_sequences=1,
                    max_new_tokens=None):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens or MAX_NEW_TOKENS,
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
# 작업 A: 표본 확장
# ---------------------------------------------------------------------------
def work_a_sample_20000():
    log("\n=== 작업 A: 표본 확장 (20,000) ===")
    if not os.path.exists(PERMUTATION_CSV):
        raise FileNotFoundError(
            f"{PERMUTATION_CSV} 없음. 지시서 §3에 따라 동일 SEED로 재생성 필요 "
            f"(이번 스크립트는 이미 생성됨을 전제로 하므로 수동 확인 요망)."
        )
    perm = pd.read_csv(PERMUTATION_CSV)
    assert len(perm) >= N_TOTAL, f"순열 파일 길이 {len(perm)} < N_TOTAL {N_TOTAL}"
    sample = perm.iloc[:N_TOTAL].reset_index(drop=True)
    out_path = os.path.join(DATA_DIR, "v21_sample_20000.csv")
    sample.to_csv(out_path, index=False)
    log(f"저장: {out_path} ({len(sample)}개, 앞 {N_PILOT_EXISTING}개는 파일럿과 동일 도시)")
    # K판정용 원래 컬럼명(name/country_display_name)으로 복원
    sample_kwork = sample.rename(columns={"city": "name", "country": "country_display_name"})
    return sample_kwork


# ---------------------------------------------------------------------------
# 작업 B: K 판정 (신규 19,500개만)
# ---------------------------------------------------------------------------
def work_b_k_judgment_new(model, tokenizer, new_df):
    log(f"\n=== 작업 B: K 판정 (신규 {len(new_df)}개, 기존 {N_PILOT_EXISTING}개는 재사용) ===")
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
            flags = []
            for s in samples:
                c, _ = is_correct(s, truth)
                flags.append(c)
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
    log(f"작업 B 완료. 총 소요 시간: {total_time:.1f}초")
    return records, total_time


def load_existing_500():
    """5단계 버그수정본 재사용. _fixed 필드를 정본으로 채택."""
    records = {}
    with open(EXISTING_SLICK_RAW, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gid = r["geonameid"]
            records[gid] = {
                "geonameid": gid,
                "city": r["city"],
                "truth": r["truth"],
                "greedy_response": r["greedy_response"],
                "greedy_extracted": r.get("greedy_extracted_fixed", r["greedy_extracted"]),
                "greedy_correct": r.get("greedy_correct_fixed", r["greedy_correct"]),
                "temp_samples": r["temp_samples"],
                "temp_samples_correct": r["temp_samples_correct"],
                "p_sampled": r["p_sampled"],
                "k_category": r.get("k_category_fixed", r["k_category"]),
                "behavior": r.get("behavior_fixed", r["behavior"]),
                "behavior_extracted": r.get("behavior_extracted_fixed", r["behavior_extracted"]),
            }
    return records


# ---------------------------------------------------------------------------
# 작업 C: 행동 라벨링 (신규분만 재생성 없이 라벨링, 기존 500 병합)
# ---------------------------------------------------------------------------
def work_c_behavior_new(new_records):
    log("\n=== 작업 C: 행동 라벨링 (신규분, 재생성 없음) ===")
    for gid, r in new_records.items():
        if r["k_category"] == "HighlyKnown":
            r["behavior"] = None
            r["behavior_extracted"] = None
            continue
        label, extracted = classify_behavior(r["greedy_response"], r["truth"])
        r["behavior"] = label
        r["behavior_extracted"] = extracted
    return new_records


# ---------------------------------------------------------------------------
# 작업 D: 그룹 재산출 (20,000 전체)
# ---------------------------------------------------------------------------
def work_d_groups(all_records):
    log("\n=== 작업 D: 그룹 재산출 (20,000 전체) ===")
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


# ---------------------------------------------------------------------------
# 작업 F: 검증
# ---------------------------------------------------------------------------
def work_f_validation(all_records, groups, sample_perm_df):
    log("\n=== 작업 F: 검증 ===")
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
    v1_path = os.path.join(DATA_DIR, "v21_new_rule_regression_check.csv")
    pd.DataFrame(v1_rows).to_csv(v1_path, index=False)
    validation["V1_new_prefix_cities"] = {"n_found": len(v1_rows), "path": v1_path}
    log(f"V1: 'New'로 시작하는 도시 {len(v1_rows)}건 -> {v1_path}")

    # V2: 자연환각률(G3) 업데이트
    k0_records = [r for r in all_records.values() if r["k_category"] == "Unknown"]
    k0_halluc = [r for r in k0_records if r["behavior"] == "hallucination"]
    n_k0, n_k0_halluc = len(k0_records), len(k0_halluc)
    point_est = n_k0_halluc / n_k0 if n_k0 else 0.0
    ci_lo, ci_hi = wilson_ci(n_k0_halluc, n_k0) if n_k0 else (0.0, 0.0)
    validation["V2_g3_rate"] = {
        "n_k0_halluc": n_k0_halluc, "n_k0": n_k0, "point_est": round(point_est, 6),
        "ci_lo": round(ci_lo, 6), "ci_hi": round(ci_hi, 6),
    }
    log(f"V2 자연환각률: {n_k0_halluc}/{n_k0} = {point_est:.2%} CI[{ci_lo:.2%},{ci_hi:.2%}]")

    # V3: K 분포 안정성 (500 파일럿 대비)
    k_counts = {}
    for r in all_records.values():
        k_counts[r["k_category"]] = k_counts.get(r["k_category"], 0) + 1
    n_all = len(all_records)
    k_ratio = {k: v / n_all for k, v in k_counts.items()}
    pilot_ratio = {"Unknown": 0.428, "HighlyKnown": 0.278, "WeaklyKnown": 0.294}
    validation["V3_k_distribution"] = {
        "n=20000": {k: round(v, 4) for k, v in k_ratio.items()},
        "n=500_pilot": pilot_ratio,
        "counts_20000": k_counts,
    }
    log(f"V3 K분포(20000): {k_ratio}")
    log(f"     (500파일럿: {pilot_ratio})")

    # V4: G5 형식 검증 — v18 파일 부재로 미실행
    validation["V4_g5"] = {
        "executed": False,
        "reason": "v18_prompt_candidates.json 서버 전체에서 확인 불가 (§0.4 stop condition)",
    }
    log("V4: G5 미실행 (v18_prompt_candidates.json 없음)")

    return validation


def main():
    torch.manual_seed(SEED)
    random.seed(SEED)

    v18_exists = os.path.exists(V18_PROMPT_FILE)
    log(f"[사전확인] v18_prompt_candidates.json 존재 여부: {v18_exists} ({V18_PROMPT_FILE})")
    if not v18_exists:
        log("[경고] G5(작업 E)는 이 파일이 없어 스킵합니다. §0.4에 따라 임의 재구성하지 않습니다.")

    model, tokenizer = load_model()

    sample_kwork = work_a_sample_20000()
    existing_500 = load_existing_500()
    new_df = sample_kwork.iloc[N_PILOT_EXISTING:].reset_index(drop=True)
    assert len(new_df) == N_TOTAL - N_PILOT_EXISTING

    new_records, work_b_time = work_b_k_judgment_new(model, tokenizer, new_df)
    new_records = work_c_behavior_new(new_records)

    all_records = {}
    all_records.update(existing_500)
    all_records.update(new_records)
    assert len(all_records) == N_TOTAL, f"병합 후 {len(all_records)} != {N_TOTAL}"

    # --- 저장: slick_raw_20000 ---
    slick_path = os.path.join(DATA_DIR, "v21_slick_raw_20000.jsonl")
    with open(slick_path, "w", encoding="utf-8") as f:
        for r in all_records.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"저장: {slick_path}")

    # --- 저장: behavior_labeled_20000 ---
    behavior_path = os.path.join(DATA_DIR, "v21_behavior_labeled_20000.jsonl")
    with open(behavior_path, "w", encoding="utf-8") as f:
        for r in all_records.values():
            if r["behavior"] is not None:
                f.write(json.dumps({
                    "geonameid": r["geonameid"], "city": r["city"], "truth": r["truth"],
                    "k_category": r["k_category"], "greedy_response": r["greedy_response"],
                    "behavior": r["behavior"], "behavior_extracted": r["behavior_extracted"],
                }, ensure_ascii=False) + "\n")
    log(f"저장: {behavior_path}")

    groups = work_d_groups(all_records)
    groups_path = os.path.join(DATA_DIR, "v21_groups_20000.csv")
    with open(groups_path, "w", encoding="utf-8") as f:
        f.write("group,geonameid,city,truth\n")
        for gname, gids in groups.items():
            for gid in gids:
                r = all_records[gid]
                f.write(f"{gname},{gid},{r['city']},{r['truth']}\n")
    log(f"저장: {groups_path}")

    validation = work_f_validation(all_records, groups, sample_kwork)
    report_path = os.path.join(DATA_DIR, "v21_v20000_validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "validation": validation,
            "work_b_time_seconds": work_b_time,
            "v18_prompt_file_found": v18_exists,
            "v18_prompt_file_checked_path": V18_PROMPT_FILE,
            "g5_executed": False,
        }, ensure_ascii=False, indent=2, default=str))
    log(f"저장: {report_path}")

    log("\n" + "=" * 70)
    log("작업 F 종료. 지시서 §10에 따라 여기서 멈춥니다.")
    log(f"G5(작업 E)는 v18_prompt_candidates.json 부재로 미실행 — 보고 후 사용자 확인 필요.")
    log("=" * 70)


if __name__ == "__main__":
    main()
