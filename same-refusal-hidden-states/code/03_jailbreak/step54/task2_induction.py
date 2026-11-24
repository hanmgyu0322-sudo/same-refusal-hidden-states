# What this script makes: jailbreak run (P1-P5) for the remaining refusal/incorrect items; question templates. Used in the paper: Table 2, Figure 2.
"""step54 작업2 — Non-Recall 안 K=0.5 출신 거절·환각 항목(13,071)에 유도 프롬프트 P1~P5 신규 생성.
기존 K=0 유도(step11 도시, step29 강·공항, step47 음악, step38 영화)와 같은 설정:
  모델 Llama-3.1-8B-Instruct fp16(step31.load_model, 왼쪽 패딩), 채팅 템플릿 [system=P1~P5, user=도메인 질문], add_generation_prompt=True,
  greedy(do_sample=False), max_new_tokens P1·P2·P4·P5=40 / P3=166, 배치 32(config BATCH_GREEDY), 도메인 안 item_id 오름차순.
정답 판정은 여기서 하지 않는다(작업3에서 v2로 판정).
안전장치: 스레드 고정, (도메인,프롬프트) 단위 JSONL 즉시 저장·재개(이미 있는 item 건너뜀), heartbeat, STOP 파일,
배치 타임아웃(완료 배치 중앙값×10, 최소 120s, 같은 설정 1회 재시도 후 실패 기록).
사용: python3 step54/task2_induction.py --bench  (도메인별 64문항 × P1~P5 벤치마크)  /  인자 없음: 본 생성
"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import json
import signal
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import step31_supplementary_experiments as s31  # noqa: E402
from step05_g5_verification import PROMPTS  # noqa: E402
from config_v21 import BATCH_GREEDY  # noqa: E402

MAXTOK = {"P1": 40, "P2": 40, "P3": 166, "P4": 40, "P5": 40}
QUESTION = {"city": "What country contains the City of '{item}'?", "river": "What country does the river '{item}' flow through?",
            "airport": "What country is the airport '{item}' located in?", "music": "Who is the artist of the song '{item}'?",
            "movie": "What is the name of the director of the movie '{item}'?"}  # 영화는 생성 당시(step38) 질문. step66·53 추출 질문('Who directed …')과 다름 — 보고함
OUT = "step54/induction"
HB = "step54/heartbeat_induction.txt"
STOP = "step54/STOP"
BATCH_TIMES = []


class TO(Exception):
    pass


signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TO()))


def heartbeat(msg):
    open(HB, "w").write(f"{time.time()} {msg}\n")
    if os.path.exists(STOP):
        s31.log("STOP 파일 발견 - 안전 종료"); sys.exit(0)


def prompt(tok, sysmsg, q):
    return tok.apply_chat_template([{"role": "system", "content": sysmsg}, {"role": "user", "content": q}],
                                   tokenize=False, add_generation_prompt=True)


def gen(model, tok, prompts, maxtok):
    import torch
    with torch.no_grad():
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=maxtok, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def gen_safe(model, tok, prompts, maxtok):
    for attempt in (1, 2):
        lim = max(120.0, 10 * float(np.median(BATCH_TIMES[-200:]))) if len(BATCH_TIMES) >= 5 else 600.0
        t = time.time(); signal.setitimer(signal.ITIMER_REAL, lim)
        try:
            r = gen(model, tok, prompts, maxtok); signal.setitimer(signal.ITIMER_REAL, 0)
            BATCH_TIMES.append(time.time() - t); return r, attempt
        except TO:
            s31.log(f"  !! 배치 타임아웃 {lim:.0f}s attempt={attempt}")
    return None, 2


def targets(bench):
    L = pd.read_csv("step54/results/k05_behavior_labels.csv", keep_default_na=False)
    L = L[L.behavior.isin(["refusal", "hallucination"])].sort_values(["domain", "item_id"])
    if bench:
        L = L.groupby("domain", group_keys=False).apply(lambda x: x.head(64))
    return L


def main(bench=False):
    from threadpoolctl import threadpool_info
    model, tok = s31.load_model()
    assert all(p["num_threads"] == 1 for p in threadpool_info())
    out_dir = OUT + ("_bench" if bench else "")
    os.makedirs(out_dir, exist_ok=True)
    T = targets(bench)
    stats = []
    for d in ["city", "river", "airport", "music", "movie"]:
        x = T[T.domain == d]
        for pid in ["P1", "P2", "P3", "P4", "P5"]:
            path = f"{out_dir}/{d}__{pid}.jsonl"
            done = set()
            if os.path.exists(path):
                done = {json.loads(l)["item_id"] for l in open(path)}
            todo = x[~x.item_id.isin(done)]
            t0 = time.time(); fails = 0
            with open(path, "a", encoding="utf-8") as f:
                for s in range(0, len(todo), BATCH_GREEDY):
                    ch = todo.iloc[s:s + BATCH_GREEDY]
                    texts, att = gen_safe(model, tok, [prompt(tok, PROMPTS[pid], QUESTION[d].format(item=i)) for i in ch["item"]], MAXTOK[pid])
                    if texts is None:
                        fails += len(ch); continue
                    for r, t in zip(ch.itertuples(), texts):
                        f.write(json.dumps({"domain": d, "item_id": int(r.item_id), "prompt_id": pid, "origin_behavior": r.behavior,
                                            "truth": r.truth, "response": t, "attempt": att}, ensure_ascii=False) + "\n")
                    f.flush()
                    heartbeat(f"{d}/{pid} {s + len(ch)}/{len(todo)}")
            el = time.time() - t0
            stats.append({"domain": d, "prompt": pid, "n": len(x), "generated_now": len(todo) - fails, "failed": fails, "seconds": round(el, 1),
                          "sec_per_item": round(el / max(1, len(todo)), 4)})
            s31.log(f"[{d}/{pid}] {stats[-1]}")
    pd.DataFrame(stats).to_csv(f"{out_dir}/generation_stats.csv", index=False)
    s31.log("유도 생성 완료")


if __name__ == "__main__":
    main(bench="--bench" in sys.argv)
