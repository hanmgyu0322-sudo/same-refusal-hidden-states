# What this script makes: deterministic seeds and entity-cluster bootstrap helpers. Used in the paper: all CIs.
"""step50 공통: 스레드 고정, 결정적 seed, entity_group 클러스터 bootstrap."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import hashlib

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S50 = os.path.join(ROOT, "step50")
RES = os.environ.get("S50_RES", os.path.join(S50, "results"))  # 재현성 검증 때만 다른 경로
KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}


def seed_of(*parts):
    """step49 규칙(sha256(도메인|트랙|반복) 앞 4바이트)에 접미사를 붙여 확장."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "big")


def group_index(groups):
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    return uniq, members


def cluster_boot(stat_fn, groups, n_boot, rng, need=None):
    """entity_group 단위 복원 재표집. stat_fn(idx)->값 또는 None(무효). need: 무효 판정 함수(idx)->bool.
    반환: (값 배열, 무효 횟수)."""
    _, members = group_index(groups)
    G = len(members)
    vals, invalid = [], 0
    for _ in range(n_boot):
        pick = rng.randint(0, G, G)
        idx = np.concatenate([members[g] for g in pick])
        if need is not None and not need(idx):
            invalid += 1
            continue
        v = stat_fn(idx)
        if v is None:
            invalid += 1
            continue
        vals.append(v)
    return np.array(vals), invalid


def auc_both_classes(y):
    return lambda idx: len(np.unique(y[idx])) == 2


def cluster_auc_ci(y, scores_pool, groups, n_boot, seeds):
    """반복별 OOF(scores_pool[R,n])마다 B회 클러스터 재표집 → 전체 합쳐 2.5/97.5 백분위."""
    all_vals, invalid, total = [], 0, 0
    for r in range(scores_pool.shape[0]):
        s = scores_pool[r]
        ok = ~np.isnan(s)
        yy, ss, gg = y[ok], s[ok], groups[ok]
        rng = np.random.RandomState(seeds[r])
        vals, inv = cluster_boot(lambda idx: roc_auc_score(yy[idx], ss[idx]), gg, n_boot, rng, need=auc_both_classes(yy))
        all_vals.append(vals)
        invalid += inv
        total += n_boot
    v = np.concatenate(all_vals)
    lo, hi = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (None, None)
    return lo, hi, invalid, total
