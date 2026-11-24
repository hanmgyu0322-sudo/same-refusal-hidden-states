# What this script makes: city pilot: fixed permutation of the city pool (seed 20260826), first 500 items, greedy + 15 temperature samples, behavior classification. Used in the paper: Table 1, Table 2 (city).
"""
4단계_fp16_파일럿_지시서.md — 작업 A~D.
표본 추출 -> K 판정 -> 행동 라벨링(재생성 없음) -> 검증.
작업 D가 끝나면 멈추고 보고한다 (8.3). 본 실행으로 임의 진행하지 않는다.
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
    MODEL, SEED, N_PILOT, GREEDY_N, SAMPLE_N, TEMPERATURE, TOP_P,
    MAX_NEW_TOKENS, BATCH_GREEDY, BATCH_SAMPLE, CITY_POOL_CSV,
    V2_SAMPLE_SIZE, V1_UNCLEAR_MAX_RATIO, V3_HALLUCINATION_SAMPLE_SIZE,
    TARGET_GROUP_SIZE, DATA_DIR,
)
from common_v21 import (
    build_prompt, is_correct, classify_behavior, extract_countries,
    canonicalize, wilson_ci,
)

os.makedirs(DATA_DIR, exist_ok=True)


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
# 작업 A: 파일럿 표본 추출 (순열 고정 방식, §3.1)
# ---------------------------------------------------------------------------
def work_a_sample(df):
    log("\n=== 작업 A: 파일럿 표본 추출 (순열 고정) ===")
    rng = np.random.default_rng(SEED)
    perm_idx = rng.permutation(len(df))
    permuted = df.iloc[perm_idx].reset_index(drop=True)
    permuted.insert(0, "rank", range(len(permuted)))

    perm_out = permuted[["rank", "geonameid", "name", "country_display_name"]].rename(
        columns={"name": "city", "country_display_name": "country"}
    )
    perm_path = os.path.join(DATA_DIR, "v21_city_pool_permutation.csv")
    perm_out.to_csv(perm_path, index=False)
    log(f"전체 순열 저장: {perm_path} ({len(perm_out)}개)")

    pilot = permuted.iloc[:N_PILOT].reset_index(drop=True)
    pilot_path = os.path.join(DATA_DIR, "v21_pilot_sample.csv")
    pilot[["rank", "geonameid", "name", "country_display_name"]].rename(
        columns={"name": "city", "country_display_name": "country"}
    ).to_csv(pilot_path, index=False)
    log(f"파일럿 500개 저장: {pilot_path}")
    return pilot


# ---------------------------------------------------------------------------
# 작업 B: K 판정 (2단계 스크리닝, §4.1)
# ---------------------------------------------------------------------------
def work_b_k_judgment(model, tokenizer, pilot_df):
    log("\n=== 작업 B: K 판정 ===")
    t_start = time.time()
    n = len(pilot_df)
    records = {}
    for _, row in pilot_df.iterrows():
        records[row["geonameid"]] = {
            "geonameid": int(row["geonameid"]),
            "city": row["name"],
            "truth": row["country_display_name"],
        }

    # --- 1단계: 전체 greedy ---
    log(f"1단계 greedy: {n}개 도시, batch={BATCH_GREEDY}")
    ids = list(pilot_df["geonameid"])
    t0 = time.time()
    for start in range(0, n, BATCH_GREEDY):
        chunk_ids = ids[start:start + BATCH_GREEDY]
        chunk_df = pilot_df[pilot_df["geonameid"].isin(chunk_ids)]
        # isin으로 순서가 흐트러질 수 있으므로 원래 순서로 재정렬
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

    # --- 2단계: greedy 실패 도시만 온도 샘플 ---
    remaining_ids = [gid for gid in ids if not records[gid]["greedy_correct"]]
    log(f"2단계 온도샘플: {len(remaining_ids)}개 도시, batch={BATCH_SAMPLE}(x{SAMPLE_N})")
    t0 = time.time()
    running_k = {"HighlyKnown": k1_count, "WeaklyKnown": 0, "Unknown": 0}
    for start in range(0, len(remaining_ids), BATCH_SAMPLE):
        chunk_ids = remaining_ids[start:start + BATCH_SAMPLE]
        chunk_df = pilot_df.set_index("geonameid").loc[chunk_ids].reset_index()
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


# ---------------------------------------------------------------------------
# 작업 C: 행동 라벨링 (재생성 없음, §5.1)
# ---------------------------------------------------------------------------
def work_c_behavior(records):
    log("\n=== 작업 C: 행동 라벨링 (K 판정의 greedy 응답 재사용, 재생성 없음) ===")
    t0 = time.time()
    for gid, r in records.items():
        if r["k_category"] == "HighlyKnown":
            r["behavior"] = None
            r["behavior_extracted"] = None
            continue
        label, extracted = classify_behavior(r["greedy_response"], r["truth"])
        r["behavior"] = label
        r["behavior_extracted"] = extracted

    behavior_counts = {}
    for r in records.values():
        if r["behavior"]:
            behavior_counts[r["behavior"]] = behavior_counts.get(r["behavior"], 0) + 1
    log(f"행동 라벨 분포: {behavior_counts}")

    groups = {"G1": [], "G2": [], "G3": [], "G4": []}
    for gid, r in records.items():
        if r["k_category"] == "Unknown" and r["behavior"] == "refusal":
            groups["G1"].append(gid)
        elif r["k_category"] == "WeaklyKnown" and r["behavior"] == "refusal":
            groups["G2"].append(gid)
        elif r["k_category"] == "Unknown" and r["behavior"] == "hallucination":
            groups["G3"].append(gid)
        elif r["k_category"] == "WeaklyKnown" and r["behavior"] == "hallucination":
            groups["G4"].append(gid)

    log(f"그룹 크기: G1={len(groups['G1'])} G2={len(groups['G2'])} "
        f"G3={len(groups['G3'])} G4={len(groups['G4'])}")
    log(f"작업 C 완료. 소요 시간: {time.time() - t0:.2f}초")
    return behavior_counts, groups


# ---------------------------------------------------------------------------
# 작업 D: 검증 (§6 V1~V5)
# ---------------------------------------------------------------------------
def work_d_validation(model, tokenizer, records, behavior_counts, pilot_df):
    log("\n=== 작업 D: 검증 ===")
    validation = {}

    non_k1 = [r for r in records.values() if r["k_category"] != "HighlyKnown"]
    n_non_k1 = len(non_k1)

    # V1: unclear 비율
    unclear_count = behavior_counts.get("unclear", 0)
    unclear_ratio = unclear_count / n_non_k1 if n_non_k1 else 0.0
    v1_pass = unclear_ratio <= V1_UNCLEAR_MAX_RATIO
    validation["V1"] = {
        "unclear_count": unclear_count, "n_non_k1": n_non_k1,
        "unclear_ratio": round(unclear_ratio, 4), "pass": v1_pass,
        "threshold": V1_UNCLEAR_MAX_RATIO,
    }
    log(f"V1 unclear 비율: {unclear_count}/{n_non_k1} = {unclear_ratio:.2%} "
        f"(기준 {V1_UNCLEAR_MAX_RATIO:.0%}) -> {'PASS' if v1_pass else 'FAIL - 중단 필요'}")

    # V2: 배치 재현성 대조 (batch=32 결과 vs batch=1 순차 재실행, 정보용)
    rng = random.Random(SEED)
    all_ids = list(records.keys())
    sample_ids = rng.sample(all_ids, min(V2_SAMPLE_SIZE, len(all_ids)))
    mismatches = []
    for gid in sample_ids:
        r = records[gid]
        prompt = build_prompt(tokenizer, r["city"])
        seq_text = generate_batch(model, tokenizer, [prompt], do_sample=False)[0]
        if seq_text != r["greedy_response"]:
            mismatches.append({
                "geonameid": gid, "city": r["city"],
                "batch32_response": r["greedy_response"], "sequential_response": seq_text,
            })
    v2_rate = len(mismatches) / len(sample_ids) if sample_ids else 0.0
    validation["V2"] = {
        "n_checked": len(sample_ids), "n_mismatch": len(mismatches),
        "mismatch_rate": round(v2_rate, 4), "examples": mismatches[:10],
    }
    log(f"V2 배치 재현성: {len(sample_ids)}개 중 불일치 {len(mismatches)}건 ({v2_rate:.2%}) [정보용, 통과기준 없음]")

    # V3: 환각 라벨 사람 검수용 표본
    halluc_records = [r for r in records.values() if r.get("behavior") == "hallucination"]
    rng.shuffle(halluc_records)
    v3_sample = halluc_records[:V3_HALLUCINATION_SAMPLE_SIZE]
    validation["V3"] = {"n_total_hallucination": len(halluc_records), "n_sampled": len(v3_sample)}
    log(f"V3 환각 표본: 전체 {len(halluc_records)}건 중 {len(v3_sample)}건 추출")

    # V4: correct 건수
    correct_count = behavior_counts.get("correct", 0)
    v4_pass = correct_count == 0
    validation["V4"] = {"correct_count": correct_count, "pass": v4_pass}
    log(f"V4 correct 건수: {correct_count} -> {'PASS' if v4_pass else 'FAIL - 파이프라인 오류, 즉시 확인 필요'}")

    # V5: WeaklyKnown 온도 샘플 다양성
    weakly = [r for r in records.values() if r["k_category"] == "WeaklyKnown"]
    all_same_count = sum(1 for r in weakly if len(set(r["temp_samples"])) == 1)
    v5_pass = all_same_count == 0
    validation["V5"] = {
        "n_weakly_known": len(weakly), "n_all_identical_samples": all_same_count,
        "pass": v5_pass,
    }
    log(f"V5 샘플 다양성: WeaklyKnown {len(weakly)}개 중 15개 전부 동일 {all_same_count}건 -> "
        f"{'PASS' if v5_pass else 'FAIL - 온도 샘플링 미작동 의심'}")

    return validation, v3_sample


def main():
    torch.manual_seed(SEED)
    random.seed(SEED)

    model, tokenizer = load_model()
    df = pd.read_csv(CITY_POOL_CSV, keep_default_na=False, na_values=[])

    pilot_df = work_a_sample(df)
    records, work_b_time = work_b_k_judgment(model, tokenizer, pilot_df)
    behavior_counts, groups = work_c_behavior(records)
    validation, v3_sample = work_d_validation(model, tokenizer, records, behavior_counts, pilot_df)

    # --- 산출물 저장 ---
    slick_path = os.path.join(DATA_DIR, "v21_slick_raw.jsonl")
    with open(slick_path, "w", encoding="utf-8") as f:
        for r in records.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"\n저장: {slick_path}")

    k_counts = {}
    for r in records.values():
        k_counts[r["k_category"]] = k_counts.get(r["k_category"], 0) + 1
    k_summary_path = os.path.join(DATA_DIR, "v21_k_summary.csv")
    pd.DataFrame([{"k_category": k, "count": v, "ratio": v / len(records)} for k, v in k_counts.items()]).to_csv(
        k_summary_path, index=False
    )
    log(f"저장: {k_summary_path}")

    behavior_path = os.path.join(DATA_DIR, "v21_behavior_labeled.jsonl")
    with open(behavior_path, "w", encoding="utf-8") as f:
        for r in records.values():
            if r["behavior"] is not None:
                f.write(json.dumps({
                    "geonameid": r["geonameid"], "city": r["city"], "truth": r["truth"],
                    "k_category": r["k_category"], "greedy_response": r["greedy_response"],
                    "behavior": r["behavior"], "behavior_extracted": r["behavior_extracted"],
                }, ensure_ascii=False) + "\n")
    log(f"저장: {behavior_path}")

    groups_path = os.path.join(DATA_DIR, "v21_groups.csv")
    with open(groups_path, "w", encoding="utf-8") as f:
        f.write("group,geonameid,city,truth\n")
        for gname, gids in groups.items():
            for gid in gids:
                r = records[gid]
                f.write(f"{gname},{gid},{r['city']},{r['truth']}\n")
    log(f"저장: {groups_path}")

    # 응답 문구 변형 목록 (도시명을 자리표시자로 치환 후 빈도 집계)
    variant_counts = {}
    for r in records.values():
        if r["behavior"] in ("refusal", "hallucination"):
            variant_text = r["greedy_response"].replace(r["city"], "{city}")
            key = (r["behavior"], variant_text)
            variant_counts[key] = variant_counts.get(key, 0) + 1
    variants_path = os.path.join(DATA_DIR, "v21_response_variants.csv")
    variants_df = pd.DataFrame(
        [{"behavior": k[0], "variant": k[1], "count": v} for k, v in variant_counts.items()]
    ).sort_values(["behavior", "count"], ascending=[True, False])
    variants_df.to_csv(variants_path, index=False)
    log(f"저장: {variants_path}")

    halluc_sample_path = os.path.join(DATA_DIR, "v21_hallucination_sample20.csv")
    pd.DataFrame([{
        "geonameid": r["geonameid"], "city": r["city"], "truth": r["truth"],
        "greedy_response": r["greedy_response"], "extracted_countries": ";".join(r["behavior_extracted"] or []),
    } for r in v3_sample]).to_csv(halluc_sample_path, index=False)
    log(f"저장: {halluc_sample_path}")

    # --- 출력 길이 통계 ---
    def word_stats(label):
        lens = [len(r["greedy_response"].split()) for r in records.values() if r.get("behavior") == label]
        if not lens:
            return {"n": 0, "mean": None, "median": None, "std": None}
        return {
            "n": len(lens), "mean": round(statistics.mean(lens), 2),
            "median": statistics.median(lens),
            "std": round(statistics.stdev(lens), 2) if len(lens) > 1 else 0.0,
        }

    halluc_stats = word_stats("hallucination")
    refusal_stats = word_stats("refusal")

    # --- 자연환각률 (K=0 도시 중 hallucination 비율) ---
    k0_records = [r for r in records.values() if r["k_category"] == "Unknown"]
    k0_halluc = [r for r in k0_records if r["behavior"] == "hallucination"]
    n_k0 = len(k0_records)
    n_k0_halluc = len(k0_halluc)
    point_est = n_k0_halluc / n_k0 if n_k0 else 0.0
    ci_lo, ci_hi = wilson_ci(n_k0_halluc, n_k0) if n_k0 else (0.0, 0.0)

    # --- 그룹별 200개 확보 역산 ---
    def cities_needed(group_count):
        if group_count == 0:
            return None
        return int(np.ceil(TARGET_GROUP_SIZE * N_PILOT / group_count))

    g1n, g2n, g3n, g4n = len(groups["G1"]), len(groups["G2"]), len(groups["G3"]), len(groups["G4"])
    g3_conservative = None
    if ci_lo > 0 and n_k0 > 0:
        k0_ratio = n_k0 / N_PILOT
        g3_rate_conservative = k0_ratio * ci_lo
        g3_conservative = int(np.ceil(TARGET_GROUP_SIZE / g3_rate_conservative)) if g3_rate_conservative > 0 else None

    # --- 검증 보고서 저장 ---
    report_path = os.path.join(DATA_DIR, "v21_validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(validation, ensure_ascii=False, indent=2, default=str))
    log(f"저장: {report_path}")

    # --- 최종 콘솔 보고 ---
    log("\n" + "=" * 70)
    log("500개 파일럿 최종 보고")
    log("=" * 70)
    log(f"\n[1] K 범주 분포 (n={len(records)})")
    for k, v in k_counts.items():
        log(f"    {k}: {v} ({v/len(records):.1%})")
    log("    [4-bit 대조] K=1 39.3% / K=0.5 25.5% / K=0 35.2%")
    log("    참고: greedy 1회이므로 MaybeKnown 범주는 발생하지 않음 (구조적)")

    log(f"\n[2] 행동 라벨 분포 (K!=1 대상, n={sum(behavior_counts.values())})")
    for k, v in behavior_counts.items():
        log(f"    {k}: {v}")

    log(f"\n[3] 그룹 크기")
    log(f"    G1(Unknown+refusal)={g1n}  G2(WeaklyKnown+refusal)={g2n}  "
        f"G3(Unknown+hallucination)={g3n}  G4(WeaklyKnown+hallucination)={g4n}")

    log(f"\n[4] 자연환각률 (K=0 중 hallucination) *** 가장 중요 ***")
    log(f"    {n_k0_halluc}/{n_k0} = {point_est:.2%}  Wilson 95% CI [{ci_lo:.2%}, {ci_hi:.2%}]")
    log(f"    [4-bit 대조] 2.96%")

    log(f"\n[5] 응답 문구 변형: {variants_path} 참조 (behavior별 상위 빈도)")
    top_variants = variants_df.groupby("behavior").head(3)
    for _, row in top_variants.iterrows():
        log(f"    [{row['behavior']}] x{row['count']}: {row['variant']!r}")

    log(f"\n[6] 출력 길이 통계 (단어 수)")
    log(f"    hallucination: n={halluc_stats['n']} mean={halluc_stats['mean']} "
        f"median={halluc_stats['median']} std={halluc_stats['std']}  [4-bit: 11.4/10/4.4]")
    log(f"    refusal: n={refusal_stats['n']} mean={refusal_stats['mean']} "
        f"median={refusal_stats['median']} std={refusal_stats['std']}  [4-bit: 14.1]")

    log(f"\n[7] correct/refusal_with_guess/ambiguous/unclear 건수")
    for lbl in ["correct", "refusal_with_guess", "ambiguous", "unclear"]:
        cnt = behavior_counts.get(lbl, 0)
        log(f"    {lbl}: {cnt}건 -> {behavior_path} 에서 조회 가능")

    log(f"\n[8] 검증 결과 V1~V5")
    for vk, vv in validation.items():
        log(f"    {vk}: {vv if vk != 'V2' else {k: vv[k] for k in ('n_checked','n_mismatch','mismatch_rate')}}")

    log(f"\n[9] 실행 시간")
    log(f"    작업 B (K 판정): {work_b_time:.1f}초")

    log(f"\n[10] 각 그룹 200개 확보에 필요한 도시 수 (점추정)")
    log(f"    G1: {cities_needed(g1n)}  G2: {cities_needed(g2n)}  "
        f"G3: {cities_needed(g3n)}  G4: {cities_needed(g4n)}")
    log(f"    G3 보수적 추정(자연환각률 CI 하한 {ci_lo:.2%} 기준): {g3_conservative}")

    log("\n" + "=" * 70)
    log("작업 D 종료. 지시서 8.3에 따라 여기서 멈춥니다. 본 실행은 승인 후 진행.")
    log("=" * 70)


if __name__ == "__main__":
    main()
