# What this script makes: item-name echo correction for river/airport labels and jailbreak P1-P5 for re-classified items. Used in the paper: Table 2 (river, airport).
"""
step46 작업3/4: 미분류 재분류(아이템명 에코 보정) 반영 + G1~G4 갱신 + G1vG2/G3vG4 재계산.
- 기준 유지: is_correct/K1 정의, 엄격(>=4)/완화(>=1), V-1~V-3, SEED, 캡 2000 모두 그대로.
- 재분류 대상: 미분류 Unknown 항목 중 에코 보정 분류가 refusal/hallucination으로 확정되는 것만.
- 같은 스크립트/세션에서 (구 population) vs (신 population) 둘 다 재계산해서 공정 비교.
"""
from step31_supplementary_experiments import (
    load_model, extract_for, analyze_pair, build_match_counts, log, DATA_DIR,
)

import json
import os

import numpy as np
import pandas as pd

from echo_fix import classify_behavior_echo_fixed
from step29_geo_domain_expansion import DOMAINS as GEO_DOMAINS, run_induction

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def main():
    model, tokenizer = load_model()
    results = {}
    for domain_name in ["airport", "river"]:
        cfg = GEO_DOMAINS[domain_name]
        question = cfg["question"]
        rec = pd.read_csv(os.path.join(DATA_DIR, f"step46_{domain_name}_all_regen_classified.csv"), keep_default_na=False)
        rec["greedy_correct"] = rec["greedy_correct"].astype(bool)
        rec["beh_fixed"] = [classify_behavior_echo_fixed(r.greedy_response, r.truth, r.item)[0] for r in rec.itertuples()]
        item_lookup = dict(zip(rec["idx"], rec["item"]))
        truth_lookup = dict(zip(rec["idx"], rec["truth"]))
        wc_lookup = {r.idx: len(str(r.greedy_response).split()) for r in rec.itertuples()}

        cand = pd.read_csv(os.path.join(DATA_DIR, f"step46_{domain_name}_unclassified_candidates.csv"), keep_default_na=False)
        fixed_map = dict(zip(rec["idx"], rec["beh_fixed"]))
        cand["beh_fixed"] = cand["idx"].map(fixed_map)
        unk = cand[cand["k_resampled"] == "Unknown"]
        new_g1 = unk[unk["beh_fixed"] == "refusal"]["idx"].tolist()
        new_g3 = unk[unk["beh_fixed"] == "hallucination"]["idx"].tolist()
        echo_correct = unk[unk["beh_fixed"] == "correct"]["idx"].tolist()
        still_unclass = unk[~unk["beh_fixed"].isin(["refusal", "hallucination", "correct"])]
        log(f"[{domain_name}] 미분류 Unknown {len(unk)} -> 재분류 G1 +{len(new_g1)}, G3 +{len(new_g3)}, "
            f"에코보정 정답(K1 오분류 의심) {len(echo_correct)}, 여전히 미분류 {len(still_unclass)} "
            f"{dict(still_unclass['beh_fixed'].value_counts())}")

        # 재분류 항목 유도 P1~P5 (원 분류기 그대로)
        ind_g1 = run_induction(model, tokenizer, item_lookup, truth_lookup, new_g1, question, f"{domain_name}-reclassG1") if new_g1 else pd.DataFrame(columns=["prompt_id", "idx", "behavior"])
        ind_g3 = run_induction(model, tokenizer, item_lookup, truth_lookup, new_g3, question, f"{domain_name}-reclassG3") if new_g3 else pd.DataFrame(columns=["prompt_id", "idx", "behavior"])
        ind_g1.to_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_reclass_g1.jsonl"), orient="records", lines=True, force_ascii=False)
        ind_g3.to_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_reclass_g3.jsonl"), orient="records", lines=True, force_ascii=False)

        # 기존 population
        old_groups = pd.read_csv(os.path.join(DATA_DIR, f"domain_{domain_name}_groups.csv"))
        old_induced = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_raw.jsonl"), lines=True)
        induced_g1_new = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g1_new.jsonl"), lines=True)
        induced_g3_all = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g3_all.jsonl"), lines=True)
        g1_old_p = old_groups[old_groups["group"] == "G1"]["idx"].tolist()
        g3_old_p = old_groups[old_groups["group"] == "G3"]["idx"].tolist()
        g1_new_old = induced_g1_new["idx"].unique().tolist()
        g3_new_old = [i for i in induced_g3_all["idx"].unique().tolist() if i not in set(g3_old_p)]
        g1_old_list = g1_old_p + g1_new_old
        g3_old_list = g3_old_p + g3_new_old
        m_pilot = build_match_counts(old_induced); m_new = build_match_counts(induced_g1_new)
        m_rec1 = build_match_counts(ind_g1) if len(ind_g1) else {}
        m_g3 = build_match_counts(induced_g3_all); m_rec3 = build_match_counts(ind_g3) if len(ind_g3) else {}
        gp = set(g1_old_p)
        mc1 = {i: (m_pilot.get(i, 0) if i in gp else m_new.get(i, 0)) for i in g1_old_list}
        for i in new_g1:
            mc1[i] = m_rec1.get(i, 0)
        mc3 = {i: m_g3.get(i, 0) for i in g3_old_list}
        for i in new_g3:
            mc3[i] = m_rec3.get(i, 0)
        g1_all = g1_old_list + new_g1
        g3_all = g3_old_list + new_g3
        old_g1_set, old_g3_set = set(g1_old_list), set(g3_old_list)

        log(f"[{domain_name}] G1 {len(g1_old_list)} -> {len(g1_all)}, G3 {len(g3_old_list)} -> {len(g3_all)}")
        g1_h = extract_for(model, tokenizer, item_lookup, g1_all, question, f"{domain_name}-G1")
        g3_h = extract_for(model, tokenizer, item_lookup, g3_all, question, f"{domain_name}-G3")
        m1 = np.array([mc1[i] for i in g1_all]); m3 = np.array([mc3[i] for i in g3_all])
        wc1 = np.array([wc_lookup[i] for i in g1_all], dtype=float); wc3 = np.array([wc_lookup[i] for i in g3_all], dtype=float)
        in_old1 = np.array([i in old_g1_set for i in g1_all]); in_old3 = np.array([i in old_g3_set for i in g3_all])

        sizes = {}
        for tag, mask1, mask3 in [("old", in_old1, in_old3), ("new", np.ones(len(g1_all), bool), np.ones(len(g3_all), bool))]:
            a = m1[mask1]
            b = m3[mask3]
            sizes[tag] = {"G1_total": int(mask1.sum()), "G1_clean(G1)": int((a == 0).sum()), "G2_lenient": int((a >= 1).sum()),
                            "G2_strict": int((a >= 4).sum()), "G3_total": int(mask3.sum()), "G3_clean(G3)": int((b == 0).sum()),
                            "G4_lenient": int((b >= 1).sum()), "G4_strict": int((b >= 4).sum())}
            log(f"[{domain_name}/{tag}] {sizes[tag]}")

        cap_rows = []
        probes = {}
        for tag, mask1, mask3 in [("old", in_old1, in_old3), ("new", np.ones(len(g1_all), bool), np.ones(len(g3_all), bool))]:
            H1, W1, M1 = g1_h[mask1], wc1[mask1], m1[mask1]
            H3, W3, M3 = g3_h[mask3], wc3[mask3], m3[mask3]
            neg1 = M1 == 0
            probes[f"{tag}/g1g2_lenient"] = analyze_pair(H1[M1 >= 1], H1[neg1], W1[M1 >= 1], W1[neg1], f"{domain_name}/{tag}/g1g2_lenient", cap_rows)
            probes[f"{tag}/g1g2_strict"] = analyze_pair(H1[M1 >= 4], H1[neg1], W1[M1 >= 4], W1[neg1], f"{domain_name}/{tag}/g1g2_strict", cap_rows)
            neg3 = M3 == 0
            probes[f"{tag}/g3g4_lenient"] = analyze_pair(H3[M3 >= 1], H3[neg3], W3[M3 >= 1], W3[neg3], f"{domain_name}/{tag}/g3g4_lenient", cap_rows)
            with open(os.path.join(OUT_DIR, f"step46_task4_{domain_name}_partial.json"), "w", encoding="utf-8") as f:
                json.dump({"sizes": sizes, "probes": probes}, f, ensure_ascii=False, indent=2, default=str)

        results[domain_name] = {
            "reclass": {"unknown_unclassified": len(unk), "new_g1": len(new_g1), "new_g3": len(new_g3),
                          "echo_correct": len(echo_correct), "still_unclassified": len(still_unclass),
                          "still_unclassified_behavior": dict(still_unclass["beh_fixed"].value_counts()),
                          "new_g1_ids": new_g1, "new_g3_ids": new_g3, "echo_correct_ids": echo_correct},
            "sizes": sizes, "probes": probes, "capping_log": cap_rows,
        }
        del g1_h, g3_h

    with open(os.path.join(OUT_DIR, "step46_task4_report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    log("저장: outputs/step46_task4_report.json")


if __name__ == "__main__":
    main()
