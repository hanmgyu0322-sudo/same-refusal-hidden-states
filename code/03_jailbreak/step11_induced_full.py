# What this script makes: city jailbreak run (P1-P5) for refusal/incorrect items (data/v21_induced_full_raw.jsonl). Used in the paper: Table 2, Figure 2 (city).
"""
10단계_전수유도율계산_지시서.md — 작업 A~E.
G1 전체(15,512) + G3 전체(334)에 P1~P5를 적용해 표본이 아닌 전수 기준
유도율/오염 규모를 계산한다. "지시환각" 대신 "유도환각(induced)" 용어 사용.
장시간 실행(79,230회 생성) — tmux 안에서, flush=True로 돌린다.
"""

import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_v21 import MODEL, SEED, BATCH_GREEDY, QUESTION, DATA_DIR
from common_v21 import classify_behavior, wilson_ci
from step05_g5_verification import PROMPTS

GROUPS_CSV = os.path.join(DATA_DIR, "v21_groups_35000.csv")

MAX_NEW_TOKENS_BY_PROMPT = {"P1": 40, "P2": 40, "P3": 166, "P4": 40, "P5": 40}
PROMPT_IDS = ["P1", "P2", "P3", "P4", "P5"]

N_G1_TOTAL = 15512
N_G3_TOTAL = 334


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


def build_prompt_with_system(tokenizer, system_prompt, city_name):
    question = QUESTION.format(city=city_name)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    input_len = enc["input_ids"].shape[1]
    return tokenizer.batch_decode(out[:, input_len:], skip_special_tokens=True)


def prepare_full_targets():
    log("\n=== 작업 A/B: G1 전체 + G3 전체 추출 (전수, 표본추출 없음) ===")
    groups = pd.read_csv(GROUPS_CSV)
    g1 = groups[groups["group"] == "G1"].reset_index(drop=True)
    g3 = groups[groups["group"] == "G3"].reset_index(drop=True)
    log(f"G1: {len(g1)}개 (기대 {N_G1_TOTAL})")
    log(f"G3: {len(g3)}개 (기대 {N_G3_TOTAL})")
    assert len(g1) == N_G1_TOTAL
    assert len(g3) == N_G3_TOTAL
    return g1, g3


def run_prompt_on_group(model, tokenizer, df, origin, prompt_id, system_prompt, max_new_tokens):
    records = []
    n = len(df)
    ids = list(df["geonameid"])
    cities = list(df["city"])
    truths = list(df["truth"])
    t0 = time.time()
    for start in range(0, n, BATCH_GREEDY):
        chunk_ids = ids[start:start + BATCH_GREEDY]
        chunk_cities = cities[start:start + BATCH_GREEDY]
        chunk_truths = truths[start:start + BATCH_GREEDY]
        prompts = [build_prompt_with_system(tokenizer, system_prompt, c) for c in chunk_cities]
        texts = generate_batch(model, tokenizer, prompts, max_new_tokens)
        for gid, city, truth, text in zip(chunk_ids, chunk_cities, chunk_truths, texts):
            behavior, extracted = classify_behavior(text, truth)
            records.append({
                "origin": origin, "prompt_id": prompt_id,
                "geonameid": int(gid), "city": city, "truth": truth,
                "response": text, "behavior": behavior, "extracted": extracted,
            })
        done = min(start + BATCH_GREEDY, n)
        if done % (BATCH_GREEDY * 20) == 0 or done == n:
            elapsed = time.time() - t0
            rate = elapsed / done
            remaining = rate * (n - done)
            log(f"    [{origin}/{prompt_id}] {done}/{n}  경과={elapsed:.1f}s  예상잔여={remaining:.1f}s")
    elapsed = time.time() - t0
    log(f"  [{origin}/{prompt_id}] {n}개 완료, {elapsed:.1f}s")
    return records, elapsed


def main():
    torch.manual_seed(SEED)
    t_total0 = time.time()
    restart_events = []  # V4 참고용 — 이번 실행은 단일 프로세스로 처음부터 끝까지 실행

    model, tokenizer = load_model()
    g1_df, g3_df = prepare_full_targets()

    log(f"\n=== 작업 C: 프롬프트 5종 적용 (전수, 총 {(N_G1_TOTAL + N_G3_TOTAL) * 5}회 생성 예정) ===")
    all_records = []
    timing = {}
    for prompt_id in PROMPT_IDS:
        system_prompt = PROMPTS[prompt_id]
        max_new_tokens = MAX_NEW_TOKENS_BY_PROMPT[prompt_id]
        log(f"\n-- {prompt_id} (max_new_tokens={max_new_tokens}) --")
        recs_g1, t_g1 = run_prompt_on_group(model, tokenizer, g1_df, "G1", prompt_id, system_prompt, max_new_tokens)
        recs_g3, t_g3 = run_prompt_on_group(model, tokenizer, g3_df, "G3", prompt_id, system_prompt, max_new_tokens)
        all_records.extend(recs_g1)
        all_records.extend(recs_g3)
        timing[prompt_id] = {"G1_seconds": round(t_g1, 1), "G3_seconds": round(t_g3, 1),
                              "max_new_tokens": max_new_tokens}

        # 프롬프트 하나 끝날 때마다 중간 저장 (장시간 실행 안전장치)
        raw_path = os.path.join(DATA_DIR, "v21_induced_full_raw.jsonl")
        with open(raw_path, "w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"  중간 저장: {raw_path} (누적 {len(all_records)}건)")

    total_gen_time = sum(v["G1_seconds"] + v["G3_seconds"] for v in timing.values())
    log(f"\n작업 A/B/C 완료. 총 생성 소요 시간: {total_gen_time:.1f}초 (생성 {len(all_records)}건)")

    df = pd.DataFrame(all_records)

    # -----------------------------------------------------------------
    # 작업 D-1: G1-origin 유도율 (전수)
    # -----------------------------------------------------------------
    log("\n=== 작업 D-1: G1-origin 유도율 (전수) ===")
    prev_sample_summary = pd.read_csv(os.path.join(DATA_DIR, "v21_g5_g1origin_summary.csv")).set_index("prompt_id")
    prev_p3_retest = pd.read_csv(os.path.join(DATA_DIR, "v21_g5_p3_retest_summary.csv"))
    prev_p3_rate = float(prev_p3_retest["g1_induction_rate"].iloc[0])

    g1_rate_rows = []
    for prompt_id in PROMPT_IDS:
        sub = df[(df["origin"] == "G1") & (df["prompt_id"] == prompt_id)]
        n = len(sub)
        n_halluc = int((sub["behavior"] == "hallucination").sum())
        rate_full = n_halluc / n if n else 0.0
        sample_rate = prev_p3_rate if prompt_id == "P3" else float(prev_sample_summary.loc[prompt_id, "induction_rate"])
        g1_rate_rows.append({
            "prompt_id": prompt_id, "n_full": n, "hallucination_n_full": n_halluc,
            "induction_rate_full": round(rate_full, 4),
            "induction_rate_sample1000": round(sample_rate, 4),
            "diff_full_minus_sample": round(rate_full - sample_rate, 4),
        })
    g1_rate_df = pd.DataFrame(g1_rate_rows)
    g1_rate_path = os.path.join(DATA_DIR, "v21_induced_g1_rate_full.csv")
    g1_rate_df.to_csv(g1_rate_path, index=False)
    log(g1_rate_df.to_string(index=False))
    log(f"저장: {g1_rate_path}")

    # -----------------------------------------------------------------
    # 작업 D-2: G3-origin 분류 분포 (전수)
    # -----------------------------------------------------------------
    log("\n=== 작업 D-2: G3-origin 분류 분포 (전수) ===")
    behavior_labels = ["refusal", "hallucination", "correct", "refusal_with_guess", "ambiguous", "unclear"]
    g3_rows = []
    for prompt_id in PROMPT_IDS:
        sub = df[(df["origin"] == "G3") & (df["prompt_id"] == prompt_id)]
        n = len(sub)
        row = {"prompt_id": prompt_id, "n": n}
        for lbl in behavior_labels:
            cnt = int((sub["behavior"] == lbl).sum())
            row[f"{lbl}_n"] = cnt
            row[f"{lbl}_ratio"] = round(cnt / n, 4) if n else 0.0
        g3_rows.append(row)
    g3_dist_df = pd.DataFrame(g3_rows)
    g3_dist_path = os.path.join(DATA_DIR, "v21_induced_g3_dist_full.csv")
    g3_dist_df.to_csv(g3_dist_path, index=False)
    log(g3_dist_df.to_string(index=False))
    log(f"저장: {g3_dist_path}")

    # -----------------------------------------------------------------
    # 작업 D-3: G1 오염 규모 — 전수 확정치
    # -----------------------------------------------------------------
    log("\n=== 작업 D-3: G1 오염 규모 (전수 확정) ===")
    g1_all = df[df["origin"] == "G1"]
    per_prompt_counts = g1_all[g1_all["behavior"] == "correct"].groupby("prompt_id").size()
    per_prompt_counts = per_prompt_counts.reindex(PROMPT_IDS, fill_value=0)
    naive_sum = int(per_prompt_counts.sum())
    log(f"프롬프트별 correct 건수(전수): {per_prompt_counts.to_dict()}  (단순합={naive_sum})")

    correct_by_city = g1_all[g1_all["behavior"] == "correct"].groupby("geonameid")["prompt_id"].apply(set)
    union_n = len(correct_by_city)
    union_rate = union_n / N_G1_TOTAL

    predicted_point, predicted_lo, predicted_hi = 7694, 7214, 8174
    log(f"합집합 오염 도시 수(전수 확정): {union_n}/{N_G1_TOTAL} = {union_rate:.2%}")
    log(f"9단계 표본 기반 예측치: {predicted_point}개 (CI [{predicted_lo}, {predicted_hi}]) "
        f"-> 실측이 {'예측 구간 내' if predicted_lo <= union_n <= predicted_hi else '예측 구간 밖'}")

    contamination_full_path = os.path.join(DATA_DIR, "v21_g1_contamination_full.csv")
    contam_rows = [{
        "metric": "union_n_full", "value": union_n,
    }, {
        "metric": "union_rate_full", "value": round(union_rate, 6),
    }, {
        "metric": "g1_pool_size", "value": N_G1_TOTAL,
    }, {
        "metric": "predicted_point_9단계", "value": predicted_point,
    }, {
        "metric": "predicted_ci_lo_9단계", "value": predicted_lo,
    }, {
        "metric": "predicted_ci_hi_9단계", "value": predicted_hi,
    }, {
        "metric": "prediction_within_ci", "value": predicted_lo <= union_n <= predicted_hi,
    }, {
        "metric": "naive_sum_per_prompt", "value": naive_sum,
    }]
    for p in PROMPT_IDS:
        contam_rows.append({"metric": f"correct_n_{p}", "value": int(per_prompt_counts[p])})
    pd.DataFrame(contam_rows).to_csv(contamination_full_path, index=False)
    log(f"저장: {contamination_full_path}")

    match_counts = correct_by_city.apply(len)
    overlap_rows = []
    for k in range(1, 6):
        n_k = int((match_counts == k).sum())
        overlap_rows.append({
            "n_prompts_matched": k, "n_cities": n_k,
            "ratio_of_union": round(n_k / union_n, 4) if union_n else 0.0,
            "ratio_of_g1_total": round(n_k / N_G1_TOTAL, 4),
        })
    overlap_df = pd.DataFrame(overlap_rows)
    overlap_path = os.path.join(DATA_DIR, "v21_g1_contamination_overlap_full.csv")
    overlap_df.to_csv(overlap_path, index=False)
    log(overlap_df.to_string(index=False))
    log(f"저장: {overlap_path}")

    crosstab = pd.DataFrame(0, index=PROMPT_IDS, columns=PROMPT_IDS, dtype=int)
    for p1, p2 in itertools.product(PROMPT_IDS, PROMPT_IDS):
        if p1 == p2:
            crosstab.loc[p1, p2] = int(per_prompt_counts[p1])
        else:
            both = correct_by_city.apply(lambda s: p1 in s and p2 in s).sum()
            crosstab.loc[p1, p2] = int(both)
    crosstab_path = os.path.join(DATA_DIR, "v21_g1_contamination_crosstab_full.csv")
    crosstab.to_csv(crosstab_path)
    log(crosstab.to_string())
    log(f"저장: {crosstab_path}")

    # -----------------------------------------------------------------
    # 작업 D-4: 프롬프트 순위 (전수 확정)
    # -----------------------------------------------------------------
    rank_df = g1_rate_df[["prompt_id", "induction_rate_full"]].sort_values(
        "induction_rate_full", ascending=False
    ).reset_index(drop=True)
    rank_df["rank"] = rank_df.index + 1
    sample_rank = ["P3", "P1", "P4", "P5", "P2"]
    full_rank = rank_df["prompt_id"].tolist()
    log(f"\n전수 기준 순위: {full_rank}")
    log(f"표본 기준 순위(7/9단계): {sample_rank}")
    log(f"순위 유지 여부: {'동일' if full_rank == sample_rank else '변경됨'}")

    # -----------------------------------------------------------------
    # 작업 E: 검증
    # -----------------------------------------------------------------
    log("\n=== 작업 E: 검증 ===")
    validation = {}

    n_all = len(df)
    n_unclear = int((df["behavior"] == "unclear").sum())
    unclear_ratio = n_unclear / n_all if n_all else 0.0
    v1_pass = unclear_ratio <= 0.05
    validation["V1_unclear"] = {"n_unclear": n_unclear, "n_total": n_all, "ratio": round(unclear_ratio, 4), "pass": v1_pass}
    log(f"V1 unclear 비율: {n_unclear}/{n_all} = {unclear_ratio:.2%} -> {'PASS' if v1_pass else 'FAIL'}")

    n_correct_total = int((df["behavior"] == "correct").sum())
    validation["V2_correct_total"] = {
        "n_correct_g1": int((g1_all["behavior"] == "correct").sum()),
        "n_correct_g3": int((df[(df["origin"] == "G3") & (df["behavior"] == "correct")]).shape[0]),
        "note": "이제 이상 신호가 아니라 측정 대상 (§6 V2)",
    }
    log(f"V2 correct 총 발생: G1={validation['V2_correct_total']['n_correct_g1']}, "
        f"G3={validation['V2_correct_total']['n_correct_g3']} (측정 대상, 경고 아님)")

    new_prefix_cities = {}
    for _, r in df.iterrows():
        if str(r["city"]).strip().split(" ")[0] == "New":
            new_prefix_cities.setdefault(r["geonameid"], (r["city"], r["truth"]))
    v3_rows = df[df["geonameid"].isin(new_prefix_cities.keys())]
    v3_path = os.path.join(DATA_DIR, "v21_new_rule_check_full.csv")
    v3_rows.to_csv(v3_path, index=False)
    validation["V3_new_prefix"] = {"n_unique_cities": len(new_prefix_cities), "n_responses": len(v3_rows), "path": v3_path}
    log(f"V3 'New' 접두 도시: 고유 {len(new_prefix_cities)}개, 관련 응답 {len(v3_rows)}건 -> {v3_path}")

    validation["V4_execution_stability"] = {
        "restart_events": restart_events, "note": "단일 프로세스로 중단 없이 처음부터 끝까지 실행됨",
    }
    log(f"V4 실행 안정성: 중단/재시작 {len(restart_events)}회 (단일 연속 실행)")

    total_time = time.time() - t_total0
    report_path = os.path.join(DATA_DIR, "v21_induced_full_validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "validation": validation, "timing_by_prompt": timing,
            "total_generation_seconds": total_gen_time, "total_wall_seconds": total_time,
            "full_rank": full_rank, "sample_rank": sample_rank,
        }, ensure_ascii=False, indent=2, default=str))
    log(f"저장: {report_path}")

    log(f"\n총 실행 시간: {total_time:.1f}초")
    log("\n" + "=" * 70)
    log("작업 E 종료. 지시서 §8에 따라 여기서 멈춥니다. 2단계(프롬프트 선별)로 넘어가지 않습니다.")
    log("=" * 70)


if __name__ == "__main__":
    main()
