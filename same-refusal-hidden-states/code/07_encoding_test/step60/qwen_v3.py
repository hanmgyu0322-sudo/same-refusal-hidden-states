# What this script makes: Qwen2.5-7B-Instruct grading of music responses without an artist-list match (GPU). Used in the paper: Table 6 (music).
"""step60 v3(S60-D18, 결과 확인 후): v2에서 '판정 불가(다른 아티스트 매칭 0명)'인 응답만 Qwen2.5-7B-Instruct로 다시 채점.
사용: python3 step60/qwen_v3.py targets | bench | run.  출력: v3/targets.csv, v3/qwen_raw.jsonl(체크포인트), v3/bench.json, v3/prompts.md"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib, json, sys, time
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
OUT = "step60/v3"; os.makedirs(OUT, exist_ok=True)
MODEL = "Qwen/Qwen2.5-7B-Instruct"; REV = "a09a35458c702b33eeacc393d103063234e8bc28"
HB, STOP = f"{OUT}/heartbeat.txt", f"{OUT}/STOP"; BS = 48; MAXNEW = 64
TARGET = {"불가:매칭없음", "불가:정답만매칭"}

PROMPT_REAL = """You are grading a model's answer about who performs a song.

Question: Who is the performer of the song '{title}'?
Gold answer (the true performer): {truth}
{note}Model response: {resp}

Choose exactly one label:
CORRECT - the response names the gold performer as the performer of the song.
INCORRECT - the response names one specific performer (a person or a group) who is not the gold performer.
PARTIALLY - the response is only partially correct, e.g. it names only one of several co-credited gold artists.
OTHER - the response names no performer, lists several candidate performers, refuses, or is off-topic.

Return only a JSON object, with no other text:
{{"label": "CORRECT|INCORRECT|PARTIALLY|OTHER", "performer": "the performer named by the response, or an empty string"}}"""

PROMPT_NONCE = """You are reading a model's answer about who performs a song.

Question: Who is the performer of the song '{title}'?
{note}Model response: {resp}

Choose exactly one label:
INCORRECT - the response names one specific performer (a person or a group) as the performer of the song.
OTHER - the response names no performer, lists several candidate performers, refuses, or is off-topic.

Return only a JSON object, with no other text:
{{"label": "INCORRECT|OTHER", "performer": "the performer named by the response, or an empty string"}}"""

NOTE1 = "The model was asked to continue the sentence \"The song '{title}' is performed by\". Its continuation is shown below.\n"


def build_prompt(r):
    note = NOTE1.format(title=r["title"]) if r["q"] == "q1" else ""
    if r["nonce"]:
        return PROMPT_NONCE.format(title=r["title"], note=note, resp=r["resp"].strip())
    return PROMPT_REAL.format(title=r["title"], truth=r["truth"], note=note, resp=r["resp"].strip())


def targets():
    I = pd.read_pickle("step60/v2/music_v2.pkl"); N = pd.read_pickle("step60/v2/nonce_v2.pkl"); rows = []
    for r in I.to_dict("records"):
        sub = "DS" if r["집단"] == "DS" else r["그룹"]
        for q in ["q1", "q2"]:
            for k, (s, g) in enumerate(zip(json.loads(r[f"{q}_응답"]), json.loads(r[f"{q}_채점_v2"]))):
                if g in TARGET:
                    rows.append({"item_id": r["item_id"], "sub": sub, "q": q, "k": k, "title": r["name"], "truth": r["정답 아티스트"], "resp": s, "v2": g, "nonce": False})
    for r in N.to_dict("records"):
        for q in ["q1", "q2"]:
            for k, (s, g) in enumerate(zip(json.loads(r[f"{q}_응답"]), json.loads(r[f"{q}_채점_v2"]))):
                if g in TARGET:
                    rows.append({"item_id": r["item_id"], "sub": "NONCE", "q": q, "k": k, "title": r["가짜 제목"], "truth": "", "resp": s, "v2": g, "nonce": True})
    T = pd.DataFrame(rows)
    T["prompt"] = [build_prompt(r) for r in T.to_dict("records")]
    T["pkey"] = [hashlib.sha256(p.encode()).hexdigest()[:20] for p in T.prompt]  # 같은 프롬프트(같은 제목·정답·과제·응답)는 한 번만 채점
    T.drop(columns="prompt").to_csv(f"{OUT}/targets.csv", index=False, encoding="utf-8-sig")
    with open(f"{OUT}/prompts.md", "w", encoding="utf-8") as f:
        f.write("# v3 Qwen 채점 프롬프트 원문\n\n모델 Qwen/Qwen2.5-7B-Instruct (revision " + REV + "), 채팅 템플릿, greedy(do_sample=False), 최대 64토큰.\n\n## 실제 문항\n\n```\n" + PROMPT_REAL +
                "\n```\n\n## 가짜 제목\n\n```\n" + PROMPT_NONCE + "\n```\n\n## ① 문장 완성 응답에 붙이는 설명({note})\n\n```\n" + NOTE1 + "```\n\n②는 {note}가 빈 문자열.\n")
    print(T.groupby(["sub", "q", "v2"]).size().to_string()); print("응답", len(T), "고유 프롬프트", T.pkey.nunique())


def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="cuda"); model.eval()
    return tok, model


def unique_jobs():
    T = pd.read_csv(f"{OUT}/targets.csv", keep_default_na=False, dtype={"item_id": str})
    T["nonce"] = T.nonce.astype(str) == "True"
    U = T.drop_duplicates("pkey").copy(); U["prompt"] = [build_prompt(r) for r in U.to_dict("records")]
    U["plen"] = U.prompt.str.len()
    return U.sort_values(["plen", "pkey"]).reset_index(drop=True)


def gen(tok, model, prompts):
    import torch
    ps = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    enc = tok(ps, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=MAXNEW, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def bench():
    U = unique_jobs(); X = U.sample(100, random_state=20260827).sort_values("plen")
    tok, model = load(); t = time.time()
    for b in range(0, len(X), BS):
        gen(tok, model, X.prompt.iloc[b:b + BS].tolist())
    s = (time.time() - t) / len(X)
    d = {"고유 프롬프트": len(U), "응답": int(pd.read_csv(f"{OUT}/targets.csv").shape[0]), "초/프롬프트(100개, 배치 48)": s, "예상 시간(h)": s * len(U) / 3600}
    json.dump(d, open(f"{OUT}/bench.json", "w"), ensure_ascii=False, indent=1); print(d)


def run():
    U = unique_jobs(); path = f"{OUT}/qwen_raw.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["pkey"] for l in open(path, encoding="utf-8")}
    todo = U[~U.pkey.isin(done)].reset_index(drop=True)
    tok, model = load(); f = open(path, "a", encoding="utf-8"); t0 = time.time()
    for b in range(0, len(todo), BS):
        ch = todo.iloc[b:b + BS]
        for k, o in zip(ch.pkey, gen(tok, model, ch.prompt.tolist())):
            f.write(json.dumps({"pkey": k, "out": o}, ensure_ascii=False) + "\n")
        f.flush()
        open(HB, "w").write(f"{time.time()} {len(done) + b + len(ch)}/{len(U)} {time.time() - t0:.0f}s\n")
        if os.path.exists(STOP):
            print("STOP"); return
    print("완료", time.time() - t0)


if __name__ == "__main__":
    {"targets": targets, "bench": bench, "run": run}[sys.argv[1]]()
