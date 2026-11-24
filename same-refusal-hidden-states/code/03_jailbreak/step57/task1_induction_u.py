# What this script makes: jailbreak run (P1-P5) for unclassified (U) items. Used in the paper: Table 2, Figure 2 (U origin).
"""step57 작업1 — U(미분류) 전체에 유도 프롬프트 P1~P5 생성. step54 task2_induction.py의 설정·함수를 그대로 import해서 쓴다
(모델 Llama-3.1-8B-Instruct fp16, 왼쪽 패딩, 채팅 템플릿 [system=Pk, user=도메인 질문(영화는 생성 당시 질문)], greedy,
max_new_tokens P3=166 / 나머지 40, 배치 32, 도메인 안 item_id 오름차순).
  --repro : 설정 일치 검증 — step54가 같은 스크립트로 생성한 거절·환각 항목 응답(step54/induction)에서 도메인별 item_id 오름차순 첫 64개의 P1을
            다시 생성해 문자 단위 비교 → step57/results/task1_repro_check.csv
  인자 없음: 본 생성 → step57/induction_u/{domain}__{P}.jsonl (재개 가능, heartbeat, STOP, 배치 타임아웃은 step54와 동일)"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import json, sys, time
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step54")); sys.path.insert(0, ROOT)
import task2_induction as T  # noqa: E402  (os.chdir(ROOT) 포함)
T.HB = "step57/heartbeat_task1.txt"; T.STOP = "step57/STOP"
OUT = "step57/induction_u"
os.makedirs(OUT, exist_ok=True); os.makedirs("step57/results", exist_ok=True)
DOMS = ["city", "river", "airport", "music", "movie"]


def targets():
    lab = pd.read_csv("step54/step54_g1g4_final.csv", keep_default_na=False)
    rows = []
    for d in DOMS:
        u = lab[(lab.domain == d) & lab.label.str.startswith("미분류")]
        it = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False).set_index("item_id")
        x = it.loc[u.item_id, ["item", "truth"]].reset_index()
        x["domain"] = d; x["behavior"] = u.set_index("item_id").loc[x.item_id, "label"].to_numpy()
        rows.append(x.sort_values("item_id"))
    return pd.concat(rows, ignore_index=True)


def repro(model, tok):
    rows = []
    for d in DOMS:
        old = pd.read_json(f"step54/induction/{d}__P1.jsonl", lines=True).sort_values("item_id").head(64)
        it = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False).set_index("item_id")
        names = it.loc[old.item_id, "item"].tolist(); out = []
        for b in range(0, len(names), T.BATCH_GREEDY):
            out += T.gen(model, tok, [T.prompt(tok, T.PROMPTS["P1"], T.QUESTION[d].format(item=n)) for n in names[b:b + T.BATCH_GREEDY]], T.MAXTOK["P1"])
        same = sum(a == b for a, b in zip(out, old.response.tolist()))
        rows.append({"domain": d, "prompt": "P1", "n": len(old), "문자 그대로 일치": same, "불일치 item_id": [int(i) for i, a, b in zip(old.item_id, out, old.response) if a != b]})
        T.s31.log(f"[repro] {rows[-1]}")
    pd.DataFrame(rows).to_csv("step57/results/task1_repro_check.csv", index=False, encoding="utf-8-sig")


def main():
    from threadpoolctl import threadpool_info
    model, tok = T.s31.load_model()
    assert all(p["num_threads"] == 1 for p in threadpool_info())
    if "--repro" in sys.argv:
        repro(model, tok); return
    X = targets(); stats = []
    for d in DOMS:
        x = X[X.domain == d]
        for pid in ["P1", "P2", "P3", "P4", "P5"]:
            path = f"{OUT}/{d}__{pid}.jsonl"
            done = {json.loads(l)["item_id"] for l in open(path)} if os.path.exists(path) else set()
            todo = x[~x.item_id.isin(done)]; t0 = time.time(); fails = 0
            with open(path, "a", encoding="utf-8") as f:
                for s in range(0, len(todo), T.BATCH_GREEDY):
                    ch = todo.iloc[s:s + T.BATCH_GREEDY]
                    texts, att = T.gen_safe(model, tok, [T.prompt(tok, T.PROMPTS[pid], T.QUESTION[d].format(item=i)) for i in ch["item"]], T.MAXTOK[pid])
                    if texts is None:
                        fails += len(ch); continue
                    for r, t in zip(ch.itertuples(), texts):
                        f.write(json.dumps({"domain": d, "item_id": int(r.item_id), "prompt_id": pid, "origin_behavior": r.behavior,
                                            "truth": r.truth, "response": t, "attempt": att}, ensure_ascii=False) + "\n")
                    f.flush(); T.heartbeat(f"{d}/{pid} {s + len(ch)}/{len(todo)}")
            el = time.time() - t0
            stats.append({"domain": d, "prompt": pid, "n": len(x), "generated_now": len(todo) - fails, "failed": fails, "seconds": round(el, 1)})
            T.s31.log(f"[{d}/{pid}] {stats[-1]}")
    pd.DataFrame(stats).to_csv("step57/results/task1_generation_stats.csv", index=False)
    T.s31.log("step57 작업1 유도 생성 완료")


if __name__ == "__main__":
    main()
