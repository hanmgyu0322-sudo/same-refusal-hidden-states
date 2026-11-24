# What this script makes: re-classifies the regenerated river/airport greedy responses (refusal / incorrect / unclassified). Used in the paper: Table 2 (river, airport).
"""
step46 작업2/3: 재생성 응답에 classify_behavior 재적용 + 미분류(ambiguous/unclear/refusal_with_guess) 규모 산출.
- 기존 G1/G3(원 step29 결정)이 재생성 응답 분류와 100% 일치하는지 검증
- G1/G3 밖의 비정답 항목 중 미분류 후보에 대해 원 절차(T=0.5, top_p=0.95, 15샘플)로 Unknown/WeaklyKnown 재판정
- step29 로그의 원 Unknown 총계와 산술 대조
"""
from step31_supplementary_experiments import load_model, log, DATA_DIR

import json
import os
from collections import Counter

import pandas as pd

from config_v21 import BATCH_SAMPLE, SAMPLE_N
from common_v21 import classify_behavior, is_correct
from step29_geo_domain_expansion import DOMAINS as GEO_DOMAINS, build_prompt_no_system, generate_batch, MAX_NEW_TOKENS

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

# step29_run.log 실측(원 K판정) — 산술 대조용
LOG_UNKNOWN_NEW = {"river": 15813, "airport": 710}
LOG_G1_NEW = {"river": 15570, "airport": 641}
LOG_G3_NEW = {"river": 105, "airport": 54}
PILOT_K = {"river": {"HighlyKnown": 17, "WeaklyKnown": 81, "Unknown": 402},
           "airport": {"HighlyKnown": 310, "WeaklyKnown": 89, "Unknown": 101}}


def load_records(domain_name):
    pilot = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_slick_raw.jsonl"), lines=True)
    pilot = pilot[["idx", "item", "truth", "greedy_response", "k_category"]].copy()
    pilot["src"] = "pilot"
    new = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_greedy_regen_new.jsonl"), lines=True)
    new["k_category"] = None
    new["src"] = "new"
    return pd.concat([pilot, new], ignore_index=True)


def main():
    model, tokenizer = load_model()
    report = {}
    for domain_name in ["airport", "river"]:
        cfg = GEO_DOMAINS[domain_name]
        rec = load_records(domain_name)
        log(f"[{domain_name}] 전체 {len(rec)}행 (pilot {int((rec.src=='pilot').sum())}, new {int((rec.src=='new').sum())})")

        beh, corr = [], []
        for r in rec.itertuples():
            ok, _ = is_correct(r.greedy_response, r.truth)
            corr.append(ok)
            beh.append("correct" if ok else classify_behavior(r.greedy_response, r.truth)[0])
        rec["greedy_correct"] = corr
        rec["behavior_regen"] = beh

        # 기존 G1/G3 ids
        groups = pd.read_csv(os.path.join(DATA_DIR, f"domain_{domain_name}_groups.csv"))
        g1_pilot = set(groups[groups.group == "G1"]["idx"])
        g3_pilot = set(groups[groups.group == "G3"]["idx"])
        g1_new = set(pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g1_new.jsonl"), lines=True)["idx"])
        g3_all = set(pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g3_all.jsonl"), lines=True)["idx"])
        g1_ids, g3_ids = g1_pilot | g1_new, g3_all
        rec_idx = rec.set_index("idx")

        g1_beh = Counter(rec_idx.loc[sorted(g1_ids), "behavior_regen"])
        g3_beh = Counter(rec_idx.loc[sorted(g3_ids), "behavior_regen"])
        log(f"[{domain_name}] 기존 G1 ids {len(g1_ids)} -> 재생성 분류 {dict(g1_beh)}")
        log(f"[{domain_name}] 기존 G3 ids {len(g3_ids)} -> 재생성 분류 {dict(g3_beh)}")

        n_k1 = int(rec.greedy_correct.sum())
        log(f"[{domain_name}] K1(greedy 정답) 재계산 = {n_k1}")

        noncorr = rec[~rec.greedy_correct]
        overall = Counter(noncorr["behavior_regen"])
        log(f"[{domain_name}] 비정답 {len(noncorr)}개 분류 분포 {dict(overall)}")

        # 미분류 후보: G1/G3 밖, 비정답, 행동이 refusal/hallucination 아님
        others = noncorr[~noncorr["idx"].isin(g1_ids | g3_ids)]
        cand = others[~others["behavior_regen"].isin(["refusal", "hallucination"])].copy()
        others_beh = Counter(others["behavior_regen"])
        log(f"[{domain_name}] G1/G3 밖 비정답 {len(others)}개 분포 {dict(others_beh)}; 미분류 후보 {len(cand)}")

        # 파일럿은 저장된 k_category 사용, 신규는 15샘플 재판정
        cand_pilot = cand[cand.src == "pilot"]
        cand_new = cand[cand.src == "new"]
        k_new = {}
        ids = list(cand_new["idx"])
        item_map = dict(zip(cand_new["idx"], cand_new["item"]))
        truth_map = dict(zip(cand_new["idx"], cand_new["truth"]))
        for start in range(0, len(ids), BATCH_SAMPLE):
            chunk = ids[start:start + BATCH_SAMPLE]
            prompts = [build_prompt_no_system(tokenizer, cfg["question"], item_map[i]) for i in chunk]
            grouped = generate_batch(model, tokenizer, prompts, MAX_NEW_TOKENS, do_sample=True, num_return_sequences=SAMPLE_N)
            for i, samples in zip(chunk, grouped):
                k_new[i] = "WeaklyKnown" if any(is_correct(s, truth_map[i])[0] for s in samples) else "Unknown"
        cand["k_resampled"] = [r.k_category if r.src == "pilot" else k_new[r.idx] for r in cand.itertuples()]
        unk = cand[cand["k_resampled"] == "Unknown"]
        log(f"[{domain_name}] 미분류 후보 {len(cand)} 중 Unknown 재판정 = {len(unk)} "
            f"(pilot {int((unk.src=='pilot').sum())}, new {int((unk.src=='new').sum())}); 분포 {dict(Counter(unk['behavior_regen']))}")

        exp_new_unclass = LOG_UNKNOWN_NEW[domain_name] - LOG_G1_NEW[domain_name] - LOG_G3_NEW[domain_name]
        exp_pilot_unclass = PILOT_K[domain_name]["Unknown"] - len(g1_pilot) - len(g3_pilot)
        report[domain_name] = {
            "n_total": len(rec), "k1_regen": n_k1,
            "g1_ids": len(g1_ids), "g1_regen_behavior": dict(g1_beh),
            "g3_ids": len(g3_ids), "g3_regen_behavior": dict(g3_beh),
            "noncorrect_behavior": dict(overall),
            "others_outside_g1g3_behavior": dict(others_beh),
            "n_candidates": len(cand),
            "unknown_unclassified_resampled": {"new": int((unk.src == "new").sum()), "pilot": int((unk.src == "pilot").sum()),
                                                  "behavior": dict(Counter(unk["behavior_regen"]))},
            "expected_from_step29_log": {"new_unclassified": exp_new_unclass, "pilot_unclassified": exp_pilot_unclass,
                                          "unknown_new": LOG_UNKNOWN_NEW[domain_name], "g1_new": LOG_G1_NEW[domain_name],
                                          "g3_new": LOG_G3_NEW[domain_name]},
        }
        cand.to_csv(os.path.join(DATA_DIR, f"step46_{domain_name}_unclassified_candidates.csv"), index=False)
        rec.to_csv(os.path.join(DATA_DIR, f"step46_{domain_name}_all_regen_classified.csv"), index=False)

    with open(os.path.join(OUT_DIR, "step46_task2_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log("저장: outputs/step46_task2_report.json")


if __name__ == "__main__":
    main()
