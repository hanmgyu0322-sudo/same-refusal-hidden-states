# What this script makes: helper functions imported by step66_freeze_inputs.py. Used in the paper: imported only.
"""
20단계_기존데이터다중비교_지시서.md — 작업 0 데이터 인벤토리 + 신규 은닉벡터 추출.

새로운 프롬프트 생성 없음. 이미 있는 텍스트에 대해서만 teacher-forcing으로
은닉벡터를 뽑는다.

작업 0 확인 결과 (스크립트 상단에 근거로 기록):
  - 무프롬프트 K판정 원본(G1/G3, greedy 응답): data/v21_behavior_labeled_35000.jsonl
    (컬럼: geonameid, city, truth, k_category, greedy_response, behavior, behavior_extracted)
  - K=1(HighlyKnown) greedy 응답: data/v21_slick_raw_35000.jsonl 에 존재
    (35000개 전체 K판정 원본, k_category: Unknown 15943 / WeaklyKnown 9267 / HighlyKnown 9790.
     behavior_labeled_35000.jsonl에는 HighlyKnown이 빠져 있어 이 파일을 대신 사용)
  - 10단계 전수 유도 결과: data/v21_induced_full_raw.jsonl (79,230건, G1 5개 프롬프트)
    여기서 G1-origin correct 건만 골라 도시별 일치 도수(0~5)를 재구성 —
    9단계/10단계 저장본(v21_g1_contamination_overlap_full.csv)의 버킷 크기
    (1:2846, 2:1387, 3:690, 4:954, 5:1869)와 정확히 일치함을 확인(재계산 검증 완료).
  - 17단계 기준선 응답: data/v21_neutral_baseline_{a,b_p1,b_p2,b_p5}_raw.jsonl
  - 18단계 유도환각 6세트: data/v21_induced_{a_p1,a_p2,a_p5,b_p1_p1,b_p2_p2,b_p5_p5}_raw.jsonl
    (correct/hallucination 라벨 전부 포함, correct는 아직 은닉벡터 미추출 — 이번에 신규 추출)
  - 19단계 은닉벡터: v21_hidden_states_induced.h5(G1/G3 hallucination만 존재, correct 없음),
    v21_hidden_states_baseline.h5 — 확인대로 correct 은닉벡터는 없어 이번에 신규 추출 필요.
"""

import json
import os
import time

import h5py
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_v21 import MODEL, QUESTION, DATA_DIR
from step05_g5_verification import PROMPTS as INDUCTION_PROMPTS

EXTRACT_BATCH = 48
SEED = 20260827
N_LAYERS = 32

SETS = [
    {"set_name": "a_p1", "induction": "P1"},
    {"set_name": "a_p2", "induction": "P2"},
    {"set_name": "a_p5", "induction": "P5"},
    {"set_name": "b_p1_p1", "induction": "P1"},
    {"set_name": "b_p2_p2", "induction": "P2"},
    {"set_name": "b_p5_p5", "induction": "P5"},
]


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


def build_prompt_no_system(tokenizer, city_name):
    question = QUESTION.format(city=city_name)
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def extract_hidden_batch(model, tokenizer, prompts):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model(**enc, output_hidden_states=True)
    layer_vecs = [h[:, -1, :].to(torch.float16).cpu().numpy() for h in out.hidden_states[1:]]
    return np.stack(layer_vecs, axis=1)


def extract_for_cities(model, tokenizer, cities, prompt_builder, log_prefix):
    n = len(cities)
    if n == 0:
        return np.zeros((0, N_LAYERS, 4096), dtype=np.float16)
    all_vecs = []
    t0 = time.time()
    for start in range(0, n, EXTRACT_BATCH):
        chunk = cities[start:start + EXTRACT_BATCH]
        prompts = [prompt_builder(tokenizer, c) for c in chunk]
        vecs = extract_hidden_batch(model, tokenizer, prompts)
        all_vecs.append(vecs)
        done = min(start + EXTRACT_BATCH, n)
        if done % (EXTRACT_BATCH * 20) == 0 or done == n:
            log(f"    [{log_prefix}] {done}/{n}  경과={time.time()-t0:.1f}s")
    return np.concatenate(all_vecs, axis=0)


def reconstruct_match_counts():
    """10단계 산출물에서 G1 도시별 correct 매칭 프롬프트 집합 재구성."""
    from collections import defaultdict
    correct_by_city = defaultdict(set)
    with open(os.path.join(DATA_DIR, "v21_induced_full_raw.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["origin"] == "G1" and r["behavior"] == "correct":
                correct_by_city[r["geonameid"]].add(r["prompt_id"])
    return correct_by_city


def main():
    t_total0 = time.time()
    model, tokenizer = load_model()

    groups = pd.read_csv(os.path.join(DATA_DIR, "v21_groups_35000.csv"))
    g1_lookup = groups[groups["group"] == "G1"].set_index("geonameid")[["city", "truth"]]
    g1_all_ids = set(g1_lookup.index)

    # ------------------------------------------------------------------
    # 작업 A: correct 은닉벡터 (18단계 6개 세트, G1-origin) — 유도문 프롬프트로 추출
    # ------------------------------------------------------------------
    log("\n=== 작업 A: correct 은닉벡터 추출 (6개 세트, G1-origin) ===")
    correct_h5_path = os.path.join(DATA_DIR, "v21_hidden_states_correct.h5")
    g3_correct_reference = []
    with h5py.File(correct_h5_path, "w") as f_correct:
        for set_cfg in SETS:
            set_name, induction = set_cfg["set_name"], set_cfg["induction"]
            df = pd.read_json(os.path.join(DATA_DIR, f"v21_induced_{set_name}_raw.jsonl"), lines=True)
            g1_correct = df[(df["origin"] == "G1") & (df["behavior"] == "correct")].reset_index(drop=True)
            g3_correct = df[(df["origin"] == "G3") & (df["behavior"] == "correct")].reset_index(drop=True)
            log(f"  {set_name}: G1 correct={len(g1_correct)}, G3 correct={len(g3_correct)}(참고용, 미추출)")

            system_prompt = INDUCTION_PROMPTS[induction]
            cities = list(g1_correct["city"])
            hidden = extract_for_cities(model, tokenizer, cities,
                                          lambda tok, c, sp=system_prompt: build_prompt_with_system(tok, sp, c),
                                          f"{set_name}/correct/G1")
            grp = f_correct.create_group(set_name)
            g_g1 = grp.create_group("G1")
            g_g1.create_dataset("hidden", data=hidden, compression="gzip", compression_opts=4)
            g_g1.create_dataset("geonameid", data=g1_correct["geonameid"].to_numpy(dtype=np.int64))

            for _, r in g3_correct.iterrows():
                g3_correct_reference.append({"set_name": set_name, "geonameid": r["geonameid"],
                                              "city": r["city"], "truth": r["truth"], "response": r["response"]})

    pd.DataFrame(g3_correct_reference).to_csv(
        os.path.join(DATA_DIR, "v21_multicompare_g3_correct_reference.csv"), index=False)
    log(f"  G3 correct 참고 목록 저장 ({len(g3_correct_reference)}건)")

    # ------------------------------------------------------------------
    # 작업 B/C/E 공통: 무프롬프트(preinduction) 은닉벡터
    # ------------------------------------------------------------------
    log("\n=== 일치 도수(0~5) 재구성 (10단계 산출물 기반) ===")
    correct_by_city = reconstruct_match_counts()
    match_count = {gid: len(correct_by_city.get(gid, set())) for gid in g1_all_ids}
    from collections import Counter
    dist = Counter(match_count.values())
    log(f"  일치 도수 분포: {dict(sorted(dist.items()))}")

    high_conf_ids = [gid for gid, c in match_count.items() if c >= 4]
    clean_ids_all = [gid for gid, c in match_count.items() if c == 0]
    rng = np.random.RandomState(SEED)
    clean_sample_ids = list(rng.choice(clean_ids_all, size=min(len(high_conf_ids), len(clean_ids_all)),
                                         replace=False))
    bucket_ids = {k: [gid for gid, c in match_count.items() if c == k] for k in [1, 2, 3, 4, 5]}

    log(f"  고신뢰군(4~5개)={len(high_conf_ids)}, 클린군 전체={len(clean_ids_all)} -> "
        f"표본={len(clean_sample_ids)} (고신뢰군과 동일 크기로 무작위 추출, SEED={SEED})")
    for k, ids in bucket_ids.items():
        log(f"  버킷 {k}개 일치: {len(ids)}개")

    preinduction_h5_path = os.path.join(DATA_DIR, "v21_hidden_states_preinduction.h5")
    with h5py.File(preinduction_h5_path, "w") as f_pre:
        def extract_group(name, ids):
            ids = list(ids)
            cities = [g1_lookup.loc[gid, "city"] for gid in ids]
            hidden = extract_for_cities(model, tokenizer, cities, build_prompt_no_system, f"preinduction/{name}")
            grp = f_pre.create_group(name)
            grp.create_dataset("hidden", data=hidden, compression="gzip", compression_opts=4)
            grp.create_dataset("geonameid", data=np.array(ids, dtype=np.int64))
            return hidden

        log("\n=== 작업 B/E: 무프롬프트 은닉벡터 추출 (클린군 표본 + 버킷1~5) ===")
        extract_group("clean_sample", clean_sample_ids)
        for k in [1, 2, 3, 4, 5]:
            extract_group(f"bucket_{k}", bucket_ids[k])
        extract_group("high_conf", high_conf_ids)  # bucket4+5 합집합, 편의상 별도 그룹도 저장

    # ------------------------------------------------------------------
    # 작업 C: K=1(HighlyKnown) 은닉벡터
    # ------------------------------------------------------------------
    log("\n=== 작업 C: K=1(HighlyKnown) 은닉벡터 추출 ===")
    slick = pd.read_json(os.path.join(DATA_DIR, "v21_slick_raw_35000.jsonl"), lines=True)
    k1_pool = slick[slick["k_category"] == "HighlyKnown"].reset_index(drop=True)
    n_k1_sample = min(len(high_conf_ids), len(k1_pool))
    k1_sample = k1_pool.sample(n=n_k1_sample, random_state=SEED).reset_index(drop=True)
    log(f"  K=1 전체 풀={len(k1_pool)}, 표본={len(k1_sample)} (고신뢰군과 동일 크기, SEED={SEED})")

    k1_h5_path = os.path.join(DATA_DIR, "v21_hidden_states_k1.h5")
    with h5py.File(k1_h5_path, "w") as f_k1:
        hidden_k1 = extract_for_cities(model, tokenizer, list(k1_sample["city"]),
                                         build_prompt_no_system, "k1_sample")
        grp = f_k1.create_group("k1_sample")
        grp.create_dataset("hidden", data=hidden_k1, compression="gzip", compression_opts=4)
        grp.create_dataset("geonameid", data=k1_sample["geonameid"].to_numpy(dtype=np.int64))

    # ------------------------------------------------------------------
    # 메타데이터 저장 (도시 목록, 이후 확률/유사도 분석에 필요)
    # ------------------------------------------------------------------
    meta = {
        "high_conf_ids": [int(x) for x in high_conf_ids],
        "clean_sample_ids": [int(x) for x in clean_sample_ids],
        "clean_ids_all_n": len(clean_ids_all),
        "bucket_ids": {str(k): [int(x) for x in v] for k, v in bucket_ids.items()},
        "match_count_distribution": {str(k): v for k, v in dist.items()},
        "k1_sample_ids": [int(x) for x in k1_sample["geonameid"]],
    }
    with open(os.path.join(DATA_DIR, "v21_multicompare_groups_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    log("\n저장: v21_multicompare_groups_meta.json")

    total_time = time.time() - t_total0
    log(f"\n총 실행 시간: {total_time:.1f}초")


if __name__ == "__main__":
    main()
