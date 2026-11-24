# What this script makes: comparison runner on top of engine54 (first-word composition). Used in the paper: Tables 3-5, S1.
"""step55 묶음 비교 엔진. 트랙 계산은 step54 engine54.run_track 그대로(중첩 그룹 CV·정답 개체 클러스터 CI·V-1~V-3·기준선 3종·
첫 단어 단독·'The' 층·길이/유명도 층화·정답 개체 수). 지시서 작업2의 추가 항목은 저장된 OOF에서 계산(재학습 없음):
 - 첫 단어 구성표: 양성·음성 그룹 각각에서 첫 단어가 I / The / There / 기타인 문항 수와 비율
 - 응답 형태 고정 층화: 첫 단어 층(I, The, There, 기타)마다 양쪽이 모두 있으면 층별 AUC, 문항 수, 소수 클래스 정답 개체 수,
   양쪽 각 10개 이상이면 정답 개체 클러스터 CI(B=500×R). 소수 클래스 정답 개체 <30이면 '불안정'.
"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step54"))
import engine54 as E4  # noqa: E402

E = E4.E
TRACKS = {"P2": ("G1G2", "K1"), "P3": ("G3G4", "K1"), "P4": ("G3G4", "G1G2")}  # (양성, 음성)


def mask(meta, kind, ver):
    if kind == "K1":
        return E4.mask(meta, "K1", ver)
    a, b = ("G1", "G2") if kind == "G1G2" else ("G3", "G4")
    return E4.mask(meta, a, ver) | E4.mask(meta, b, ver)


def fw_class(w):
    return w if w in ("i", "the", "there") else "기타"


def composition(words, y):
    out = {}
    for side, v in [("양성", 1), ("음성", 0)]:
        c = [fw_class(w) for w in words[y == v]]
        n = len(c)
        out[side] = {k: {"n": int(sum(x == k for x in c)), "pct": (sum(x == k for x in c) / n if n else None)} for k in ["i", "the", "there", "기타"]}
    return out


def fw_strata(y, pool, groups, words, d, track, B=500):
    cls = np.array([fw_class(w) for w in words])
    res = {}
    for k in ["i", "the", "there", "기타"]:
        m = cls == k
        npos, nneg = int(y[m].sum()), int((1 - y[m]).sum())
        r = {"n_pos": npos, "n_neg": nneg, "ent_pos": int(len(set(groups[m & (y == 1)]))), "ent_neg": int(len(set(groups[m & (y == 0)])))}
        if npos >= 2 and nneg >= 2:
            r["auc"] = float(np.mean([roc_auc_score(y[m], pool[rr][m]) for rr in range(pool.shape[0])]))
            r["unstable"] = min(r["ent_pos"], r["ent_neg"]) < E4.MIN_ENT
            if npos >= 10 and nneg >= 10:
                gt, yt = groups[m], y[m]
                mem = [np.where(gt == u)[0] for u in np.unique(gt)]; vals = []
                for rr in range(pool.shape[0]):
                    rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"{d}|{track}|{rr}|{k}|fw_boot".encode()).digest()[:4], "big"))
                    pt = pool[rr][m]
                    for _ in range(B):
                        idx = np.concatenate([mem[j] for j in rng.randint(0, len(mem), len(mem))])
                        if 0 < yt[idx].sum() < idx.size:
                            vals.append(roc_auc_score(yt[idx], pt[idx]))
                r["ci"] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
        else:
            r["auc"] = None
            r["note"] = "한쪽 그룹이 없거나 1개뿐 — 층 비교 불가"
        res[k] = r
    both = [k for k, r in res.items() if r["auc"] is not None]
    res["_summary"] = {"strata_with_both": both,
                       "covered_frac": float(sum(res[k]["n_pos"] + res[k]["n_neg"] for k in both) / len(y)) if len(y) else 0.0}
    return res


def run(X, y, groups, meta_sub, d, track, out_dir):
    r = E4.run_track(X, y, groups, meta_sub, d, track, out_dir)
    ext = os.path.join(out_dir, f"{d}__{track}__fw.json")
    if "nested" in r and not os.path.exists(ext):
        z = np.load(os.path.join(out_dir, f"{d}__{track}__oof.npz"), allow_pickle=True)
        assert np.array_equal(z["item_id"], meta_sub.item_id.to_numpy())
        words = meta_sub.first_word.to_numpy()
        json.dump({"composition": composition(words, y), "fw_strata": fw_strata(y, z["y_score"], groups, words, d, track)},
                  open(ext, "w"), indent=2, ensure_ascii=False)
    elif "nested" not in r and not os.path.exists(ext):
        json.dump({"composition": composition(meta_sub.first_word.to_numpy(), y)}, open(ext, "w"), indent=2, ensure_ascii=False)
    return r
