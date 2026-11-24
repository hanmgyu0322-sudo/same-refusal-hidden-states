# What this script makes: independent integrity check of the extracted hidden states. Used in the paper: Section 3 (hidden states).
"""step53 작업4 독립 무결성 검사(추출과 별도 프로세스).
1) 각 .npy SHA256 재계산 = 매니페스트 2) 행 수 = 2그룹 확정 파일 도메인별 행 수(파일을 따로 읽어 집계), item_id 순서 = 확정 파일의 정렬된 id
3) NaN/inf 재검사(전 블록) 4) 행-항목 정렬 점검: Q 형식은 step49 동결 벡터와 입력이 같으므로, 겹치는 항목을 item_id로 맞대어
   레이어별 코사인을 본다(배치 구성만 다르므로 ≈1이어야 함. 어긋나면 크게 떨어짐) — 도메인별 무작위 2,000개(영화는 전부)
5) C와 Q가 같은 항목에서 다른 입력임을 확인(코사인이 1보다 확실히 작아야 함)."""
import hashlib, json, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
man = json.load(open("step53/vectors/vectors_manifest_step53.json"))
g = pd.read_csv("step53/results/two_groups_final.csv", keep_default_na=False)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
rows = []
rng = np.random.RandomState(53)
for fmt in ["Q", "C"]:
    for d in ["city", "river", "airport", "music", "movie"]:
        p = f"step53/vectors/{fmt}/{d}.npy"; m = man["files"][f"{fmt}/{d}"]
        a = np.load(p, mmap_mode="r"); ids = np.load(f"step53/vectors/{fmt}/{d}_item_ids.npy")
        exp_ids = np.sort(g[g.domain == d].item_id.to_numpy())
        nan = inf = 0
        for s in range(0, len(a), 4096):
            blk = np.asarray(a[s:s + 4096], dtype=np.float32); nan += int(np.isnan(blk).sum()); inf += int(np.isinf(blk).sum())
        r = {"format": fmt, "domain": d, "rows": a.shape[0], "확정파일 행수": int((g.domain == d).sum()),
             "shape_ok": a.shape[1:] == (32, 4096), "id순서=확정파일": bool(np.array_equal(ids, exp_ids)),
             "sha=매니페스트": sha(p) == m["sha256"], "nan": nan, "inf": inf,
             "A수": int(g[(g.domain == d) & (g.group == "A_DirectRecall")].shape[0]), "B수": int(g[(g.domain == d) & (g.group == "B_NonRecall")].shape[0]),
             "읽기전용": not os.access(p, os.W_OK)}
        if fmt == "Q":
            f49 = pd.read_csv(f"frozen/frozen_{d}.csv", usecols=["item_id"])
            v49 = np.load(f"frozen/vectors/{d}.npy", mmap_mode="r")
            pos = {i: k for k, i in enumerate(ids)}
            common = [(pos[i], j) for j, i in enumerate(f49.item_id) if i in pos]
            pick = [common[k] for k in rng.choice(len(common), min(2000, len(common)), replace=False)]
            A = np.stack([np.asarray(a[i], np.float32) for i, _ in pick]); B = np.stack([np.asarray(v49[j], np.float32) for _, j in pick])
            cos = (A * B).sum(-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1))
            r.update({"step49 대조 n": len(pick), "step49 코사인 평균": float(cos.mean()), "step49 코사인 최소": float(cos.min())})
        rows.append(r)
# Q vs C 같은 항목
for d in ["city", "music"]:
    q = np.load(f"step53/vectors/Q/{d}.npy", mmap_mode="r"); c = np.load(f"step53/vectors/C/{d}.npy", mmap_mode="r")
    k = rng.choice(len(q), 500, replace=False)
    A = np.asarray(q[np.sort(k)], np.float32); B = np.asarray(c[np.sort(k)], np.float32)
    cos = (A * B).sum(-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1))
    rows.append({"format": "Q vs C", "domain": d, "레이어16 코사인 평균": float(cos[:, 15].mean()), "레이어32 코사인 평균": float(cos[:, 31].mean())})
R = pd.DataFrame(rows); R.to_csv("step53/vectors/verify_vectors_step53.csv", index=False)
print(R.T.to_string())
