# What this script makes: paired entity-cluster bootstrap of probe vs. re-trained baselines on the stored out-of-fold predictions. Used in the paper: Tables 3-5, S1, S2, S4.
"""step64 핵심: 저장된 프로브 OOF + 같은 바깥 분할로 다시 학습한 기준선 OOF로 짝지은 정답 개체 클러스터 부트스트랩.
프로브는 다시 학습하지 않는다. 기준선 모델·하이퍼파라미터는 step57(engine53.baseline_auc, firstword_lib.first_word_auc)과 같고, 분할만 프로브의 바깥 fold(반복 r)로 맞춘다."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step57"))
import lib57 as L  # noqa: E402  (스레드 고정, ROOT, engine53/54/55)
from lib57 import E  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from gpu_logreg import GPULogisticRegression  # noqa: E402
sys.path.insert(0, os.path.join(L.ROOT, "step50"))
from s50common import seed_of  # noqa: E402
from firstword_lib import first_word_auc  # noqa: E402
BL = ["popularity", "surface", "length", "first_word"]
_META = {}


def meta(d):
    if d not in _META:
        _META[d] = L.load(d).set_index("item_id")
    return _META[d]


def load_cell(d, t, fmt):
    j = json.load(open(f"step57/results/pairwise/{fmt}/{d}__{t}.json"))
    if "nested" not in j:
        return j, None
    z = np.load(f"step57/results/pairwise/{fmt}/{d}__{t}__oof.npz", allow_pickle=True)
    m = meta(d).loc[z["item_id"]]
    X = {"popularity": m.popularity_proxy.to_numpy(float)[:, None], "surface": m[["name_length", "question_token_len"]].to_numpy(float),
         "length": m.greedy_response_word_count.to_numpy(float)[:, None], "first_word": m.first_word.to_numpy()}
    return j, {"item_id": z["item_id"], "y": z["y"].astype(int), "g": z["entity_group"].astype(str), "probe": z["y_score"], "fold": z["outer_fold"],
               "p_correct": m.p_correct.to_numpy(float), "X": X}


def _fw_fit_pred(wtr, ytr, wte):
    vc = pd.Series(wtr).value_counts(); vocab = {w: i for i, w in enumerate(vc[vc >= 2].index)}
    def enc(ws):
        M = np.zeros((len(ws), len(vocab) + 1))
        for r, w in enumerate(ws): M[r, vocab.get(w, len(vocab))] = 1
        return M
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(enc(wtr), ytr).predict_proba(enc(wte))[:, 1]


def baseline_oof(c):
    """기준선 k의 반복 r 표본 외 점수(R × n). 학습·평가는 그 기준선 값이 있는 문항만(engine53.baseline_auc와 같음), 없으면 NaN."""
    y, F = c["y"], c["fold"]; R, n = F.shape; out = {}
    for k in BL:
        x = c["X"][k]; S = np.full((R, n), np.nan)
        ok = np.ones(n, bool) if k == "first_word" else ~np.isnan(x).any(axis=1)
        if ok.sum() < 20 or len(set(y[ok])) < 2:
            out[k] = None; continue
        for r in range(R):
            for f in np.unique(F[r]):
                te = (F[r] == f) & ok; tr = (F[r] != f) & ok
                if te.sum() == 0 or len(set(y[tr])) < 2: continue
                if k == "first_word":
                    S[r, te] = _fw_fit_pred(x[tr], y[tr], x[te])
                else:
                    S[r, te] = GPULogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        out[k] = S
    return out


def old_single_baselines(c):
    """step57과 같은 1회 계산(재현 확인용)."""
    y, g = c["y"], c["g"]; o = {}
    for k in ["popularity", "surface", "length"]:
        o[k] = E.baseline_auc(c["X"][k], y, g)[0]
    o["first_word"] = first_word_auc(c["X"]["first_word"], y, g)
    return o


class WAUC:
    """가중치(정수 = 부트스트랩 중복 수) AUC. roc_auc_score를 중복 표본에 적용한 값과 같다(동점 0.5)."""
    def __init__(self, s, y):
        self.ok = ~np.isnan(s); u, self.blk = np.unique(s[self.ok], return_inverse=True); self.nb = len(u); self.y = y[self.ok]

    def __call__(self, w):
        w = w[self.ok]; wp, wn = w * self.y, w * (1 - self.y)
        P, N = wp.sum(), wn.sum()
        if P == 0 or N == 0: return np.nan
        nb = np.bincount(self.blk, weights=wn, minlength=self.nb); below = np.cumsum(nb) - nb
        return float((wp * (below[self.blk] + 0.5 * nb[self.blk])).sum() / (P * N))


def boot(c, sub, scores, seed_tag, B=500):
    """짝지은 클러스터 부트스트랩. sub: 대상 문항 마스크. scores: {이름: (R × n) 점수}. 반복 r마다 RandomState(seed_of(*seed_tag, r, 'cluster_boot'))로
    정답 개체(양·음 합친 목록)를 개체 수만큼 복원추출, 한 클래스만 뽑힌 표본은 버리고 다시 뽑아 반복당 B개를 채운다. 반환: {이름: 값 배열(R*B)}, 버린 수, step57식 값(버리기만 한 처음 B회)."""
    y = c["y"][sub]; g = c["g"][sub]; R = c["probe"].shape[0]
    u, inv = np.unique(g, return_inverse=True); G = len(u)
    vals = {k: [] for k in scores}; old = []; dropped = 0
    for r in range(R):
        rng = np.random.RandomState(seed_of(*seed_tag, r, "cluster_boot"))
        A = {k: WAUC(v[r][sub], y) for k, v in scores.items()}; got = 0; draws = 0
        while got < B:
            pick = rng.randint(0, G, G); draws += 1
            w = np.bincount(pick, minlength=G)[inv].astype(float)
            if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
                dropped += 1; continue
            res = {k: a(w) for k, a in A.items()}
            if any(np.isnan(v) for v in res.values()):  # 기준선 결측 문항만 남아 한 클래스가 된 경우
                dropped += 1; continue
            for k, v in res.items(): vals[k].append(v)
            if draws <= B: old.append(res["probe"])
            got += 1
    return {k: np.array(v) for k, v in vals.items()}, dropped, np.array(old)


def mean_auc(S, y, sub):
    out = []
    for r in range(S.shape[0]):
        s = S[r][sub]; ok = ~np.isnan(s)
        out.append(roc_auc_score(y[sub][ok], s[ok]) if len(set(y[sub][ok])) == 2 else np.nan)
    return float(np.mean(out))


if __name__ == "__main__":
    t0 = time.time(); j, c = load_cell("city", "T04", "C"); t1 = time.time()
    bo = baseline_oof(c); t2 = time.time()
    sub = np.ones(len(c["y"]), bool)
    sc = {"probe": c["probe"], **{k: v for k, v in bo.items() if v is not None}}
    v, dr, old = boot(c, sub, sc, ("city", "T04")); t3 = time.time()
    lo, hi = np.percentile(old, [2.5, 97.5])
    print({"load": round(t1 - t0, 1), "baselines": round(t2 - t1, 1), "boot": round(t3 - t2, 1), "probe_mean": mean_auc(c["probe"], c["y"], sub), "step57": j["nested"]["mean_auc"],
           "ci_old_style": [round(lo, 4), round(hi, 4)], "step57_ci": j["ci"]["cluster_ci"], "dropped": dr, "bl": {k: mean_auc(v, c["y"], sub) for k, v in bo.items() if v is not None}})
