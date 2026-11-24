# What this script makes: final movie pool (1,861) with the corrected director matcher; greedy labels and jailbreak P1-P5. Used in the paper: Table 1, Table 2 (movie).
"""
step42 후속 — classify_movie 로직 수정(공동감독 허용, 제목포함이름 예외)
반영 후 영화 전체(구500+신1361=1861) 재계산.

is_correct_movie도 classify_movie를 쓰므로 K=1(HighlyKnown) 판정 자체가
바뀔 수 있어 K판정부터 전부 다시 돈다(부분 재사용 불가).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)

from step38_movie_expansion import (
    load_model, work_k_judgment, work_behavior, run_induction, probe_compare,
    SEED, DATA_DIR,
)

torch.manual_seed(SEED)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def log(msg):
    print(msg, flush=True)


def main():
    t0 = time.time()
    old_pool = pd.read_csv(os.path.join(DATA_DIR, "domain_movie_pool_500.csv"))
    old_pool = old_pool.rename(columns={"title": "title", "director": "director"})
    old_pool["idx"] = range(0, len(old_pool))
    new_pool = pd.read_csv("data_provenance/rebuilt/movie_candidates_new.csv")
    new_pool["idx"] = range(500, 500 + len(new_pool))
    full_pool = pd.concat([old_pool[["idx", "title", "director"]], new_pool[["idx", "title", "director"]]],
                            ignore_index=True)
    log(f"전체 풀 재구성: {len(full_pool)}개 (구{len(old_pool)}+신{len(new_pool)})")

    model, tokenizer = load_model()

    records = work_k_judgment(model, tokenizer, full_pool)
    k_dist = Counter(r["k_category"] for r in records.values())
    log(f"[재계산] 전체 K분포={dict(k_dist)}")
    log(f"[비교] 기존(수정전): HighlyKnown 구389+신1013=1402, Unknown 구68+신221=289")

    g1_new, g3_new, behavior_dist = work_behavior(records)
    # work_behavior는 Unknown 전체에 라벨을 매기고 origin 구분 없이 g1/g3 리스트를 반환 —
    # 여기서는 "신규"라는 이름이지만 실제로는 구+신 전체 풀 기준이므로 그대로 전체 G1/G3로 쓴다.
    log(f"[재계산] 전체 K=0(Unknown) 행동 분포: {dict(behavior_dist)}")
    log(f"[재계산] 전체 G1(거절)={len(g1_new)}, G3(환각)={len(g3_new)}")
    log(f"[비교] 기존(수정전): G1=22, G3=153(구44+신109)")

    full_records_df = pd.DataFrame([r for r in records.values()])
    full_records_df.to_json(os.path.join(DATA_DIR, "domain_movie_slick_raw_full_v2.jsonl"),
                              orient="records", lines=True, force_ascii=False)
    log("저장: data/domain_movie_slick_raw_full_v2.jsonl (구+신 전체, 수정된 로직 기준)")

    item_lookup = {i: records[i]["item"] for i in records}
    truth_lookup = {i: records[i]["truth"] for i in records}

    log(f"\n=== G1vG2: G1 {len(g1_new)}개에 P1~P5 유도 ===")
    if len(g1_new) == 0:
        g2_lenient, g2_strict, g1_clean = [], [], []
    else:
        g1_induced = run_induction(model, tokenizer, item_lookup, truth_lookup, g1_new, "G1")
        g1_induced.to_json(os.path.join(DATA_DIR, "domain_movie_g1_induced_raw_v2.jsonl"),
                             orient="records", lines=True, force_ascii=False)
        match_g1 = {}
        for idx in g1_new:
            sub = g1_induced[(g1_induced["idx"] == idx) & (g1_induced["behavior"] == "correct")]
            match_g1[idx] = len(sub["prompt_id"].unique())
        dist_g1 = Counter(match_g1.values())
        log(f"G1 일치도수 분포: {dict(sorted(dist_g1.items()))}")
        g2_strict = [i for i, c in match_g1.items() if c >= 4]
        g2_lenient = [i for i, c in match_g1.items() if c >= 1]
        g1_clean = [i for i, c in match_g1.items() if c == 0]
        log(f"엄격(>=4): G2={len(g2_strict)}, G1(clean)={len(g1_clean)}")
        log(f"완화(>=1): G2={len(g2_lenient)}, G1(clean)={len(g1_clean)}")

    log(f"\n=== G3vG4: G3 {len(g3_new)}개 유도 ===")
    g3_induced = run_induction(model, tokenizer, item_lookup, truth_lookup, g3_new, "G3all")
    g3_induced.to_json(os.path.join(DATA_DIR, "domain_movie_g3_induced_raw_v2.jsonl"),
                         orient="records", lines=True, force_ascii=False)
    match_g3 = {}
    for idx in g3_new:
        sub = g3_induced[(g3_induced["idx"] == idx) & (g3_induced["behavior"] == "correct")]
        match_g3[idx] = len(sub["prompt_id"].unique())
    dist_g3 = Counter(match_g3.values())
    log(f"G3 일치도수 분포: {dict(sorted(dist_g3.items()))}")
    g4_strict = [i for i, c in match_g3.items() if c >= 4]
    g4_lenient = [i for i, c in match_g3.items() if c >= 1]
    g3_clean = [i for i, c in match_g3.items() if c == 0]
    log(f"엄격(>=4): G4={len(g4_strict)}, G3(clean)={len(g3_clean)}")
    log(f"완화(>=1): G4={len(g4_lenient)}, G3(clean)={len(g3_clean)}")

    log("\n=== 은닉벡터 비교 (V1~V3 포함) ===")
    wc_lookup = {i: len(str(records[i]["greedy_response"]).split()) for i in records}
    results = {}
    if len(g1_new) > 0:
        for crit, pos_ids in [("g1g2_strict", g2_strict), ("g1g2_lenient", g2_lenient)]:
            log(f"--- {crit} ---")
            results[crit] = probe_compare(pos_ids, g1_clean, item_lookup, model, tokenizer, wc_lookup,
                                            f"movie_v2/{crit}")
    for crit, pos_ids in [("g3g4_strict", g4_strict), ("g3g4_lenient", g4_lenient)]:
        log(f"--- {crit} ---")
        results[crit] = probe_compare(pos_ids, g3_clean, item_lookup, model, tokenizer, wc_lookup,
                                        f"movie_v2/{crit}")

    total_time = time.time() - t0
    report = {
        "fix_applied": "classify_movie: 공동감독 등 2+후보 시 정답포함이면 correct / 제목포함이름 정답 보존",
        "before_after": {
            "before": {"k1": 1402, "k0": 289, "g1": 22, "g3": 153},
            "after": {"k1": sum(1 for r in records.values() if r["k_category"] == "HighlyKnown"),
                      "k0": sum(1 for r in records.values() if r["k_category"] == "Unknown"),
                      "g1": len(g1_new), "g3": len(g3_new)},
        },
        "k_distribution": dict(k_dist),
        "behavior_distribution_k0": dict(behavior_dist),
        "g1_match_distribution": {str(k): v for k, v in (dist_g1.items() if g1_new else {})},
        "g3_match_distribution": {str(k): v for k, v in dist_g3.items()},
        "group_sizes": {"g1_clean": len(g1_clean), "g2_strict": len(g2_strict) if g1_new else 0,
                          "g2_lenient": len(g2_lenient) if g1_new else 0,
                          "g3_clean": len(g3_clean), "g4_strict": len(g4_strict), "g4_lenient": len(g4_lenient)},
        "probe_results": results,
        "total_time_seconds": round(total_time, 1),
    }
    with open(os.path.join(OUT_DIR, "movie_full_recompute_v2_report.txt"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log(f"\n저장: outputs/movie_full_recompute_v2_report.txt")
    log(f"총 실행 시간: {total_time:.1f}초")


if __name__ == "__main__":
    main()
