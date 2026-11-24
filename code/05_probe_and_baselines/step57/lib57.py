# What this script makes: track definitions (18 comparisons) on the final labels. Used in the paper: Tables 3-5, S1-S4.
"""step57 공용: 새 용어 라벨(step57_labels.csv) + 벡터 행 순서 메타(step54 engine54.load_domain) + 트랙 정의 + 진행 로그·안전장치."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib, json, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step55")); sys.path.insert(0, os.path.join(ROOT, "step54")); sys.path.insert(0, os.path.join(ROOT, "step53"))
os.environ.setdefault("STEP53_HB", os.path.join(ROOT, "step57/heartbeat_probe.txt"))
import engine55 as E5  # noqa: E402
E4 = E5.E4; E = E4.E; eng = E.eng
E.STOP = os.path.join(ROOT, "step57/STOP")

DOMS = ["city", "river", "airport", "music", "movie"]
KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}
ST, F = ["ST_R", "ST_H", "ST_U"], ["F_R", "F_H", "F_U"]
TRACKS = {  # (양성, 음성) — 이름 앞쪽 그룹이 양성(1)
    "T01": (ST, F), "T02": (["DS"], ST), "T03": (["DS"], F),
    "T04": (["ST_R"], ["F_R"]), "T05": (["ST_H"], ["F_H"]), "T06": (["ST_U"], ["F_U"]),
    "T07": (["ST_R"], ["ST_H"]), "T08": (["ST_R"], ["ST_U"]), "T09": (["ST_H"], ["ST_U"]),
    "T10": (["F_R"], ["F_H"]), "T11": (["F_R"], ["F_U"]), "T12": (["F_H"], ["F_U"]),
    "T13": (["DS"], ["ST_R"]), "T14": (["DS"], ["ST_H"]), "T15": (["DS"], ["ST_U"]),
    "T16": (["DS"], ["F_R"]), "T17": (["DS"], ["F_H"]), "T18": (["DS"], ["F_U"]),
}
TRACK_NAME = {"T01": "ST vs F", "T02": "DS vs ST", "T03": "DS vs F", "T04": "ST_R vs F_R", "T05": "ST_H vs F_H", "T06": "ST_U vs F_U",
              "T07": "ST_R vs ST_H", "T08": "ST_R vs ST_U", "T09": "ST_H vs ST_U", "T10": "F_R vs F_H", "T11": "F_R vs F_U", "T12": "F_H vs F_U",
              "T13": "DS vs ST_R", "T14": "DS vs ST_H", "T15": "DS vs ST_U", "T16": "DS vs F_R", "T17": "DS vs F_H", "T18": "DS vs F_U"}
Q_PRIORITY = ["T01", "T02", "T03", "T04", "T05", "T06", "T14", "T17"]
PROGRESS = "step57/step57_progress.md"
LABELS = "step57/step57_labels.csv"
LABEL_SHA = "step57/step57_labels.sha256"


def progress(msg):
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z {msg}\n")
    E.log(msg)


def check_label_hash():
    h = hashlib.sha256(open(LABELS, "rb").read()).hexdigest()
    assert h == open(LABEL_SHA).read().split()[0], "라벨 해시 불일치"


def labels():
    return pd.read_csv(LABELS, keep_default_na=False, na_values=[""])


def load(d):
    """벡터 행 순서 메타 + 새 그룹 + p_correct + 일치수 + P1~P5."""
    meta = E4.load_domain(d)
    L = labels(); L = L[L["도메인"] == KR[d]].set_index("item_id").loc[meta.item_id]
    meta["grp"] = L["그룹"].to_numpy(); meta["org"] = L["기원"].to_numpy()
    meta["p_correct"] = pd.to_numeric(L["p_correct"], errors="coerce").to_numpy()
    meta["mc"] = pd.to_numeric(L["일치수"], errors="coerce").to_numpy()
    for p in ["P1", "P2", "P3", "P4", "P5"]:
        meta[f"{p}_ok"] = L[f"{p}_정답"].astype(str).eq("True").to_numpy()
    meta["entity_group"] = meta.entity_group.astype(str)
    return meta


def mask(meta, names):
    return meta.grp.isin(names).to_numpy()


def vectors(d, fmt):
    return np.load(E4.vec_path(d, fmt), mmap_mode="r")[:]


def predicted_seconds(n, minority):
    """step54·55 실측에 맞춘 식(작업0 추정과 동일)."""
    return 0.0527 * n + 0.2175 * minority + 206


class TrackTimeout(Exception):
    pass


_DEADLINE = [None]
_orig_hb = E.heartbeat


def _hb(tag=""):
    _orig_hb(tag)
    if _DEADLINE[0] is not None and time.time() > _DEADLINE[0]:
        raise TrackTimeout(tag)


E.heartbeat = _hb
_orig_eng_hb = eng.heartbeat


def _eng_hb(*a, **k):
    _orig_eng_hb(*a, **k)
    if _DEADLINE[0] is not None and time.time() > _DEADLINE[0]:
        raise TrackTimeout("curve")


eng.heartbeat = _eng_hb


def set_deadline(sec):
    _DEADLINE[0] = None if sec is None else time.time() + sec


def has_nonfinite(obj):
    if isinstance(obj, float):
        return not np.isfinite(obj)
    if isinstance(obj, dict):
        return any(has_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(has_nonfinite(v) for v in obj)
    return False


def halt(reason):
    open("step57/HALT", "w").write(reason)
    progress(f"**중단: {reason}**")
    sys.exit(4)
