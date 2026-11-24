# What this script makes: re-extracts movie hidden states with the question used at generation time (GPU). Used in the paper: movie columns of all probe tables.
"""step54 영화 은닉벡터 재추출: 생성 당시 질문 "What is the name of the director of the movie '{item}'?"(step38)로 형식 Q·C.
step53 추출(extract_all_vectors.py)과 같은 설정(fp16, 레이어 1~32, 마지막 토큰, 배치 32, 왼쪽 패딩, item_id 순)이고 질문만 다르다.
step53 동결본은 건드리지 않고 step54/movie_fix/vectors/{Q,C}/movie.npy에 저장·동결. 메타도 새 질문 기준 question_token_len으로 재작성."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib, json, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, "step53")
import step31_supplementary_experiments as s31  # noqa: E402
from extract_common import chat_prompts  # noqa: E402
Q = "What is the name of the director of the movie '{item}'?"
OUT = "step54/movie_fix/vectors"
meta = pd.read_csv("step53/results/meta_movie.csv", keep_default_na=False, na_values=[""])
ids = np.load("step53/vectors/C/movie_item_ids.npy"); assert np.array_equal(ids, meta.item_id.to_numpy())
qs = [Q.format(item=i) for i in meta["item"]]
model, tok = s31.load_model()
man = {"question": Q, "batch": 32, "files": {}}
for fmt in ["Q", "C"]:
    os.makedirs(f"{OUT}/{fmt}", exist_ok=True)
    prompts = qs if fmt == "Q" else chat_prompts(tok, qs)
    arr = np.concatenate([s31.extract_hidden_batch(model, tok, prompts[b:b + 32]) for b in range(0, len(prompts), 32)])
    assert arr.shape == (len(meta), 32, 4096) and not np.isnan(arr).any() and not np.isinf(arr).any()
    assert (np.abs(arr.astype(np.float32)).reshape(len(arr), -1).max(1) > 0).all()
    p = f"{OUT}/{fmt}/movie.npy"; np.save(p, arr); np.save(f"{OUT}/{fmt}/movie_item_ids.npy", ids)
    man["files"][fmt] = {"shape": list(arr.shape), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    os.chmod(p, 0o444)
    s31.log(f"[{fmt}] {man['files'][fmt]}")
tokn = lambda q: len(tok(q, add_special_tokens=False)["input_ids"])
meta["question_token_len"] = [tokn(q) for q in qs]
meta.to_csv("step54/movie_fix/meta_movie_fixq.csv", index=False)
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=2)
s31.log("영화 재추출 완료")
