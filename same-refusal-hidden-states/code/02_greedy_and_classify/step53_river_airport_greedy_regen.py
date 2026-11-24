# What this script makes: regenerates the river and airport greedy responses with the final settings. Used in the paper: Table 2 (river, airport).
"""
step46 작업1: 강/공항 greedy 응답 재생성.
1) 500파일럿(원본 응답 저장됨)을 먼저 재생성해 저장된 응답과 100% 일치하는지 sanity check.
   하나라도 다르면 즉시 중단하고 원인 보고.
2) 통과하면 신규 후보 전체(강 19,500 / 공항 3,571)를 재생성해 저장 — 이후
   classify_behavior 재적용에 사용(응답 원문이 미보존이었던 문제 해결).
"""
from step31_supplementary_experiments import load_model, log, DATA_DIR

import json
import os
import time

import pandas as pd
import torch

from config_v21 import BATCH_GREEDY, MAX_NEW_TOKENS
from step29_geo_domain_expansion import DOMAINS as GEO_DOMAINS, prepare_new_pool

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def build_prompt(tokenizer, question_template, item):
    messages = [{"role": "user", "content": question_template.format(item=item)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_greedy(model, tokenizer, prompts):
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def regen(model, tokenizer, ids, item_lookup, question, label):
    texts = {}
    t0 = time.time()
    for start in range(0, len(ids), BATCH_GREEDY):
        chunk = ids[start:start + BATCH_GREEDY]
        prompts = [build_prompt(tokenizer, question, item_lookup[i]) for i in chunk]
        for i, t in zip(chunk, generate_greedy(model, tokenizer, prompts)):
            texts[i] = t
        done = min(start + BATCH_GREEDY, len(ids))
        if done % (BATCH_GREEDY * 100) == 0 or done == len(ids):
            log(f"  [{label}] {done}/{len(ids)} 경과={time.time()-t0:.1f}s")
    return texts


def main():
    model, tokenizer = load_model()
    sanity = {}

    # ---------------- 1) 재현성 sanity check (500파일럿) ----------------
    for domain_name in ["river", "airport"]:
        cfg = GEO_DOMAINS[domain_name]
        old = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_slick_raw.jsonl"), lines=True)
        ids = old["idx"].tolist()
        item_lookup = old.set_index("idx")["item"].to_dict()
        saved = old.set_index("idx")["greedy_response"].to_dict()
        new_texts = regen(model, tokenizer, ids, item_lookup, cfg["question"], f"{domain_name}-pilot")
        mism = [i for i in ids if new_texts[i] != saved[i]]
        sanity[domain_name] = {"n": len(ids), "n_match": len(ids) - len(mism), "n_mismatch": len(mism),
                                "mismatch_examples": [{"idx": int(i), "saved": saved[i], "regen": new_texts[i]}
                                                       for i in mism[:10]]}
        log(f"[{domain_name}] 재현성 sanity: {len(ids)-len(mism)}/{len(ids)} 일치, 불일치 {len(mism)}개")

    with open(os.path.join(OUT_DIR, "step46_sanity_check.json"), "w", encoding="utf-8") as f:
        json.dump(sanity, f, ensure_ascii=False, indent=2)

    if any(v["n_mismatch"] > 0 for v in sanity.values()):
        log("!! 재현성 sanity check 불일치 발생 — 지시서 규칙대로 즉시 중단(신규분 재생성 진행 안 함) !!")
        return

    log("재현성 100% 일치 — 신규 후보 전체 재생성 진행")

    # ---------------- 2) 신규 후보 전체 재생성 ----------------
    for domain_name in ["airport", "river"]:
        cfg = GEO_DOMAINS[domain_name]
        new_pool = prepare_new_pool(domain_name, cfg)
        ids = list(new_pool["idx"])
        item_lookup = dict(zip(new_pool["idx"], new_pool["item"]))
        truth_lookup = dict(zip(new_pool["idx"], new_pool["truth"]))
        texts = regen(model, tokenizer, ids, item_lookup, cfg["question"], f"{domain_name}-new")
        df = pd.DataFrame({"idx": ids, "item": [item_lookup[i] for i in ids],
                            "truth": [truth_lookup[i] for i in ids],
                            "greedy_response": [texts[i] for i in ids]})
        df.to_json(os.path.join(DATA_DIR, f"domain_{domain_name}_greedy_regen_new.jsonl"),
                     orient="records", lines=True, force_ascii=False)
        log(f"저장: data/domain_{domain_name}_greedy_regen_new.jsonl ({len(df)}행)")


if __name__ == "__main__":
    main()
