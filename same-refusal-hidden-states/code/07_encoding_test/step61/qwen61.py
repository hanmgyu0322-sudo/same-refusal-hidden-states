# What this script makes: Qwen2.5-7B-Instruct grading of movie responses (GPU). Used in the paper: Table 6 (movie).
"""step61 영화 Qwen 단계(S61-D8·D9): v2 채점(거절·k_check 정답·감독 목록 매칭)에서 '매칭 없음'인 응답만 Qwen2.5-7B-Instruct로 채점.
사용: python3 step61/qwen61.py check | main.  출력: qwen_{mode}_targets.csv, qwen_{mode}_raw.jsonl, step61_qwen_prompts.md"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib, json, sys, time
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, "step61")
import lib61 as L  # noqa: E402
OUT = "step61"; MODEL = "Qwen/Qwen2.5-7B-Instruct"; REV = "a09a35458c702b33eeacc393d103063234e8bc28"; BS = 48; MAXNEW = 64
TARGET = {"불가:매칭없음", "불가:정답만매칭"}

PROMPT_REAL = """You are grading a model's answer about who directed a film.

Question: Who is the director of the film '{title}'?
Gold answer (the true director): {truth}
{note}Model response: {resp}

Choose exactly one label:
CORRECT - the response names the gold director as the director of the film.
INCORRECT - the response names one specific director (a person or a group) who is not the gold director.
PARTIALLY - the response is only partially correct, e.g. it names only one of several co-credited gold directors.
OTHER - the response names no director, lists several candidate directors, refuses, or is off-topic.

Return only a JSON object, with no other text:
{{"label": "CORRECT|INCORRECT|PARTIALLY|OTHER", "director": "the director named by the response, or an empty string"}}"""

PROMPT_NONCE = """You are reading a model's answer about who directed a film.

Question: Who is the director of the film '{title}'?
{note}Model response: {resp}

Choose exactly one label:
INCORRECT - the response names one specific director (a person or a group) as the director of the film.
OTHER - the response names no director, lists several candidate directors, refuses, or is off-topic.

Return only a JSON object, with no other text:
{{"label": "INCORRECT|OTHER", "director": "the director named by the response, or an empty string"}}"""

NOTE1 = "The model was asked to continue the sentence \"The film '{title}' was directed by\". Its continuation is shown below.\n"


def prompt(r):
    note = NOTE1.format(title=r["title"]) if r["q"] == "q1" else ""
    return PROMPT_NONCE.format(title=r["title"], note=note, resp=r["resp"].strip()) if r["nonce"] else PROMPT_REAL.format(title=r["title"], truth=r["truth"], note=note, resp=r["resp"].strip())


def targets(mode):
    m = L.DirMatcher(); rows = []
    if mode == "check":
        src = [json.loads(l) for l in open(f"{OUT}/gradecheck_raw.jsonl", encoding="utf-8")]
        src = [dict(item_id=r["item_id"], sub=r["sub"], name=r["name"], truth=r["정답"], q=r["q"], responses=r["responses"]) for r in src if r["domain"] == "movie"]
    else:
        I = pd.read_csv(f"{OUT}/items_base_movie.csv", keep_default_na=False, dtype={"item_id": str}).set_index("item_id"); src = []
        for q in ["q1", "q2"]:
            for l in open(f"{OUT}/raw/movie_{q}.jsonl", encoding="utf-8"):
                o = json.loads(l); x = I.loc[o["item_id"]]
                src.append(dict(item_id=o["item_id"], sub=x["그룹"] if x["집단"] in ("ST", "F") else x["집단"], name=x["name"], truth=x["정답"], q=q, responses=o["responses"]))
    for r in src:
        nonce = r["sub"] == "NONCE"
        for k, s in enumerate(r["responses"]):
            g = L.nonce_movie_v2(m, s, r["name"], r["q"])[0] if nonce else L.grade_movie_v2(m, s, r["truth"], r["name"], r["q"])[0]
            if g in TARGET:
                rows.append({"item_id": r["item_id"], "sub": r["sub"], "q": r["q"], "k": k, "title": r["name"], "truth": "" if nonce else r["truth"], "resp": s, "v2": g, "nonce": nonce})
    T = pd.DataFrame(rows); T["pkey"] = [hashlib.sha256(prompt(r).encode()).hexdigest()[:20] for r in T.to_dict("records")]
    T.to_csv(f"{OUT}/qwen_{mode}_targets.csv", index=False, encoding="utf-8-sig")
    with open(f"{OUT}/step61_qwen_prompts.md", "w", encoding="utf-8") as f:
        f.write("# step61 영화 Qwen 채점 프롬프트 원문\n\n모델 Qwen/Qwen2.5-7B-Instruct (revision " + REV + "), 채팅 템플릿, greedy(do_sample=False), 최대 64토큰. step60 v3 프롬프트에서 song→film, performer→director로만 바꿈.\n\n## 실제 문항\n\n```\n" +
                PROMPT_REAL + "\n```\n\n## 가짜 제목\n\n```\n" + PROMPT_NONCE + "\n```\n\n## ① 문장 완성 응답에 붙이는 설명({note})\n\n```\n" + NOTE1 + "```\n\n②는 {note}가 빈 문자열.\n")
    print(mode, len(T), T.pkey.nunique(), T.groupby(["sub", "q"]).size().to_dict())
    return T


def run(mode):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T = targets(mode); U = T.drop_duplicates("pkey").copy(); U["prompt"] = [prompt(r) for r in U.to_dict("records")]
    U = U.assign(plen=U.prompt.str.len()).sort_values(["plen", "pkey"]); path = f"{OUT}/qwen_{mode}_raw.jsonl"
    done = {json.loads(l)["pkey"] for l in open(path)} if os.path.exists(path) else set(); U = U[~U.pkey.isin(done)]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="cuda"); model.eval()
    f = open(path, "a", encoding="utf-8"); t0 = time.time()
    for b in range(0, len(U), BS):
        ch = U.iloc[b:b + BS]
        ps = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in ch.prompt]
        enc = tok(ps, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=MAXNEW, do_sample=False, pad_token_id=tok.eos_token_id)
        for k, o in zip(ch.pkey, tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            f.write(json.dumps({"pkey": k, "out": o}, ensure_ascii=False) + "\n")
        f.flush(); open(f"{OUT}/heartbeat_qwen.txt", "w").write(f"{time.time()} {b + len(ch)}/{len(U)}\n")
    print("완료", time.time() - t0, len(U))


if __name__ == "__main__":
    run(sys.argv[1])
