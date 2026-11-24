# What this script makes: labels and jailbreak run for 9 items that left the DAS group after the correctness fix. Used in the paper: Table 2.
"""step54 작업4 준비: 기존 K=1에서 B로 탈락한 9개(공항 1·음악 8)에 K=0.5 출신과 같은 절차 적용 —
작업1과 같은 행동 분류기 → 거절·환각이면 작업2와 같은 설정으로 P1~P5 유도 생성 → v2 판정. 결과: step54/results/k1drop_labels.csv"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step53"))
import task2_induction as T  # noqa: E402
import task2_recheck as T2  # noqa: E402
from behavior_lib import classify  # noqa: E402
G = pd.read_csv("step53/results/two_groups_final.csv", keep_default_na=False)
x = G[(G.group == "B_NonRecall") & (G.old_K == "K1")]
model, tok = T.s31.load_model()
rows = []
for r in x.itertuples():
    it = pd.read_csv(f"step53/results/two_group_items_{r.domain}.csv", keep_default_na=False).set_index("item_id").loc[r.item_id]
    beh, _ = classify(r.domain, it.greedy_response, it.truth, it["item"])
    row = {"domain": r.domain, "item_id": r.item_id, "item": it["item"], "truth": it.truth, "behavior": beh}
    if beh in ("refusal", "hallucination"):
        for pid in T.MAXTOK:
            resp = T.gen(model, tok, [T.prompt(tok, T.PROMPTS[pid], T.QUESTION[r.domain].format(item=it["item"]))], T.MAXTOK[pid])[0]
            row[pid] = bool(T2.check(r.domain, resp, it.truth, it["item"])[0]); row[f"{pid}_response"] = resp
        mc = sum(row[p] for p in T.MAXTOK)
        row["v2_mc"] = mc
        row["label"] = ("G1" if mc == 0 else "G2") if beh == "refusal" else ("G3" if mc == 0 else "G4")
    else:
        row["label"] = "미분류:" + beh
    rows.append(row); print({k: row[k] for k in ["domain", "item", "truth", "behavior", "label"]}, flush=True)
pd.DataFrame(rows).to_csv("step54/results/k1drop_labels.csv", index=False, encoding="utf-8-sig")
