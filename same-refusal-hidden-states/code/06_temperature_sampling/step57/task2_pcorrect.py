# What this script makes: p_correct = share of correct answers in 15 temperature samples (T = 0.5, top-p 0.95) (GPU). Used in the paper: Table S5, Figure 4 inputs, labels.
"""step57 작업2 — p_correct = 온도샘플링(T=0.5) 응답 15개 중 정답 비율(DS 제외). 기존 K 판정 설정(config_v21) 그대로:
Llama-3.1-8B-Instruct fp16, 왼쪽 패딩, 채팅 템플릿(시스템 프롬프트 없음, user=도메인 질문), T=0.5, top_p=0.95, 15개, max_new_tokens=40, 배치 8.
정답 판정은 step53 k_check_v2(task2_recheck.check, 해시 assert). 판정 로직은 고치지 않는다.
 단계 1: 도시 — 저장된 온도샘플(data/v21_slick_raw_35000.jsonl, 15개 완비)을 v2로 재판정
 단계 2: 설정 일치 검증 — 도시 저장본이 있는 비-DS 200개(seed 20260827 무작위)를 새로 생성해 저장본 p_correct와 비교.
         평균 차이 > 0.03 또는 항목별 Pearson 상관 < 0.7이면 STOP(사용자 지시 중단 조건)
 단계 3: 강·공항·음악·영화 비-DS 전체 생성(도메인별 JSONL 즉시 저장·재개) → v2 판정
결과: step57/results/pcorrect.csv, step57/results/task2_validation.json"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import json, signal, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "step53")); sys.path.insert(0, os.path.join(ROOT, "step54"))
import task2_recheck as T2  # noqa: E402
import task2_induction as T  # noqa: E402  (QUESTION, gen 안전장치 형식 참고)
from config_v21 import TEMPERATURE, TOP_P, SAMPLE_N, MAX_NEW_TOKENS, BATCH_SAMPLE  # noqa: E402
assert (TEMPERATURE, TOP_P, SAMPLE_N, MAX_NEW_TOKENS, BATCH_SAMPLE) == (0.5, 0.95, 15, 40, 8)
OUT = "step57/samples"; os.makedirs(OUT, exist_ok=True)
HB, STOP = "step57/heartbeat_task2.txt", "step57/STOP"
KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}
EN = {v: k for k, v in KR.items()}
BT = []


class TO(Exception):
    pass


signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TO()))


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def hb(m):
    open(HB, "w").write(f"{time.time()} {m}\n")
    if os.path.exists(STOP):
        log("STOP 파일 - 종료"); sys.exit(0)


def sample(model, tok, prompts):
    import torch
    for attempt in (1, 2):
        lim = max(120.0, 10 * float(np.median(BT[-200:]))) if len(BT) >= 5 else 600.0
        t = time.time(); signal.setitimer(signal.ITIMER_REAL, lim)
        try:
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=SAMPLE_N, do_sample=True,
                                     temperature=TEMPERATURE, top_p=TOP_P, pad_token_id=tok.pad_token_id)
            signal.setitimer(signal.ITIMER_REAL, 0); BT.append(time.time() - t)
            tx = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            return [tx[i * SAMPLE_N:(i + 1) * SAMPLE_N] for i in range(len(prompts))], attempt
        except TO:
            log(f"  !! 배치 타임아웃 {lim:.0f}s attempt={attempt}")
    return None, 2


def qprompt(tok, d, item):
    return tok.apply_chat_template([{"role": "user", "content": T.QUESTION[d].format(item=item)}], tokenize=False, add_generation_prompt=True)


def judge(d, texts, truth, item):
    return [bool(T2.check(d, t, truth, item)[0]) for t in texts]


def main():
    import torch
    lab = pd.read_csv("step57/step57_labels.csv")
    lab["d"] = lab["도메인"].map(EN)
    tgt = lab[lab["그룹"] != "DS"][["d", "item_id"]]
    items = {d: pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False).set_index("item_id") for d in KR}
    rows = []
    # 단계 1: 도시 저장본 재판정
    cid = set(tgt[tgt.d == "city"].item_id); stored = {}
    for l in open("data/v21_slick_raw_35000.jsonl"):
        o = json.loads(l)
        if o["geonameid"] in cid and o.get("temp_samples") and len(o["temp_samples"]) == 15:
            stored[o["geonameid"]] = o["temp_samples"]
    assert len(stored) == len(cid), (len(stored), len(cid))
    for i, s in stored.items():
        it = items["city"].loc[i]; ok = judge("city", s, it.truth, it["item"])
        rows.append({"domain": "city", "item_id": int(i), "n_samples": 15, "n_correct": int(sum(ok)), "p_correct": sum(ok) / 15, "source": "저장본 재판정(v2)"})
    log(f"도시 저장본 재판정 {len(stored)}개")
    from step31_supplementary_experiments import load_model
    torch.manual_seed(20260826)
    model, tok = load_model()
    # 단계 2: 설정 일치 검증
    vpath = "step57/results/task2_validation.json"
    if not os.path.exists(vpath):
        rng = np.random.RandomState(20260827); vid = sorted(rng.choice(sorted(cid), 200, replace=False).tolist())
        newp = []
        for b in range(0, 200, BATCH_SAMPLE):
            ch = vid[b:b + BATCH_SAMPLE]
            out, _ = sample(model, tok, [qprompt(tok, "city", items["city"].loc[i, "item"]) for i in ch])
            for i, s in zip(ch, out):
                it = items["city"].loc[i]; newp.append(sum(judge("city", s, it.truth, it["item"])) / 15)
            hb(f"validation {b + len(ch)}/200")
        oldp = [sum(judge("city", stored[i], items["city"].loc[i].truth, items["city"].loc[i, "item"])) / 15 for i in vid]
        a, b_ = np.array(oldp), np.array(newp)
        from scipy.stats import pearsonr, spearmanr
        v = {"n": 200, "stored_mean": float(a.mean()), "new_mean": float(b_.mean()), "mean_diff": float(b_.mean() - a.mean()),
             "stored_quantiles": np.percentile(a, [10, 25, 50, 75, 90]).tolist(), "new_quantiles": np.percentile(b_, [10, 25, 50, 75, 90]).tolist(),
             "stored_zero_frac": float((a == 0).mean()), "new_zero_frac": float((b_ == 0).mean()),
             "pearson": float(pearsonr(a, b_)[0]), "spearman": float(spearmanr(a, b_)[0]), "item_ids": vid}
        v["pass"] = abs(v["mean_diff"]) <= 0.03 and v["pearson"] >= 0.7
        json.dump(v, open(vpath, "w"), indent=1)
        log(f"설정 일치 검증: {({k: v[k] for k in ['mean_diff', 'pearson', 'spearman', 'pass']})}")
    v = json.load(open(vpath))
    if not v["pass"]:
        open("step57/HALT_task2_validation", "w").write(json.dumps({k: v[k] for k in ["mean_diff", "pearson"]}))
        log("설정 일치 검증 실패 - 중단"); sys.exit(3)
    # 단계 3: 나머지 도메인 생성
    for d in ["river", "airport", "music", "movie"]:
        ids = sorted(tgt[tgt.d == d].item_id)
        path = f"{OUT}/{d}.jsonl"
        done = {json.loads(l)["item_id"] for l in open(path)} if os.path.exists(path) else set()
        todo = [i for i in ids if i not in done]; t0 = time.time()
        with open(path, "a", encoding="utf-8") as f:
            for b in range(0, len(todo), BATCH_SAMPLE):
                ch = todo[b:b + BATCH_SAMPLE]
                out, att = sample(model, tok, [qprompt(tok, d, items[d].loc[i, "item"]) for i in ch])
                if out is None:
                    continue
                for i, s in zip(ch, out):
                    f.write(json.dumps({"item_id": int(i), "samples": s, "attempt": att}, ensure_ascii=False) + "\n")
                f.flush(); hb(f"{d} {b + len(ch)}/{len(todo)}")
        log(f"[{d}] 생성 {len(todo)}개 {time.time() - t0:.0f}s")
        for l in open(path):
            o = json.loads(l); it = items[d].loc[o["item_id"]]; ok = judge(d, o["samples"], it.truth, it["item"])
            rows.append({"domain": d, "item_id": o["item_id"], "n_samples": len(o["samples"]), "n_correct": int(sum(ok)),
                         "p_correct": sum(ok) / len(o["samples"]), "source": "신규 생성"})
    P = pd.DataFrame(rows)
    P.to_csv("step57/results/pcorrect.csv", index=False, encoding="utf-8-sig")
    log(f"p_correct 완료 {len(P)}행, 15개 미만 {int((P.n_samples != 15).sum())}, 중복 {int(P.duplicated(['domain', 'item_id']).sum())}")


if __name__ == "__main__":
    main()
