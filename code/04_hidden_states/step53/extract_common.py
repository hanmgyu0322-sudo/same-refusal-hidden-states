# What this script makes: builds the hidden-state inputs (format Q: question only; format C: chat template). Used in the paper: Section 3 (hidden states), all probe tables.
"""step53 작업4 공통: 2그룹 확정 항목(87,161)의 추출 입력 구성.
형식 Q(기본, step49와 동일): 질문 문장만 토크나이즈(step70과 같은 경로).
형식 C(병행): 생성 때와 같은 채팅 템플릿(apply_chat_template, add_generation_prompt=True) 후 같은 토크나이저 호출.
항목 순서: 도메인 순서 고정(city, river, airport, music, movie), 도메인 안에서 item_id 오름차순.
"""
import hashlib
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOMAINS = ["city", "river", "airport", "music", "movie"]
QUESTION = {"city": "What country contains the City of '{item}'?",
            "river": "What country does the river '{item}' flow through?",
            "airport": "What country is the airport '{item}' located in?",
            "music": "Who is the artist of the song '{item}'?",
            "movie": "Who directed the movie '{item}'?"}
GROUP_FILE = os.path.join(ROOT, "step53/results/two_groups_final.csv")
GROUP_SHA = "a022806235e7743d01d1e888208bf3d83a4ed81a2836f0f6b3929f2bc5c1f6e8"


def load_items():
    assert hashlib.sha256(open(GROUP_FILE, "rb").read()).hexdigest() == GROUP_SHA, "그룹 확정 파일 해시 불일치"
    g = pd.read_csv(GROUP_FILE, keep_default_na=False)
    out = {}
    for d in DOMAINS:
        it = pd.read_csv(os.path.join(ROOT, f"step53/results/two_group_items_{d}.csv"), keep_default_na=False,
                         usecols=["item_id", "item", "truth"])
        x = g[g.domain == d].merge(it, on="item_id", how="left", validate="one_to_one")
        assert x["item"].notna().all() and len(x) == (g.domain == d).sum()
        x = x.sort_values("item_id").reset_index(drop=True)
        x["question"] = [QUESTION[d].format(item=i) for i in x["item"]]
        out[d] = x
    return out


def chat_prompts(tokenizer, questions):
    return [tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            for q in questions]
