# What this script makes: re-checks every greedy response with k_check_v2 and defines DAS vs. non-DAS items. Used in the paper: Table 2.
"""step53 작업2·3 — 기존 K=1·K=0.5·K=0 전체 greedy 응답을 새 정답 체크(k_check_v2, SHA256 고정)로 재검사해
Direct Recall(그룹A, greedy 정답) / Non-Recall(그룹B) 2그룹을 확정한다. 저장된 텍스트만 사용(모델 재실행 없음).
온도샘플 재검사는 저장된 샘플이 있는 항목만(도시 전수, 음악·영화 500 파일럿, 강·공항 없음) K=0.5 판정 점검용으로 수행.

풀과 기존 K 출처:
  도시  data/v21_slick_raw_35000.jsonl (k_category, greedy_response, temp_samples)
  강·공항 data/step46_{d}_all_regen_classified.csv (최종 greedy 응답, 풀 전체). 기존 K: 동결 라벨 K1=K1,
        G1~G4·미분류=K0, 나머지=K0.5(확장분 온도샘플 결과가 저장돼 있지 않아 K0.5/K0 직접 구분 불가 — step45 기록)
  음악  data/domain_music_slick_raw_v2.jsonl (k_category_v2)
  영화  data/domain_movie_slick_raw_full_v2.jsonl (k_category), 온도샘플은 domain_movie_slick_raw.jsonl(파일럿)
결과: step53/results/two_group_items_{domain}.csv, step53/results/task2_*.csv
"""
import hashlib
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step53"))
sys.path.insert(0, os.path.join(ROOT, "step51"))

LOGIC = "step53/k_check_v2.py"
assert hashlib.sha256(open(LOGIC, "rb").read()).hexdigest() == open("step53/k_check_v2.sha256").read().split()[0], "로직 해시 불일치"
from k_check_v2 import is_correct_v2  # noqa: E402

OUT = "step53/results"
os.makedirs(OUT, exist_ok=True)
KMAP = {"HighlyKnown": "K1", "WeaklyKnown": "K0.5", "Unknown": "K0"}
POOL = {"city": 35000, "river": 20000, "airport": 4071, "music": 26229, "movie": 1861}


def unclassified_labels(d):
    from extract_unclassified_samples import load_all
    u = load_all()[d]
    return dict(zip(u.item_id, "미분류:" + u.behavior))


def load_pool(d):
    fz = pd.read_csv(f"frozen/frozen_{d}.csv")
    glab = dict(zip(fz.item_id, fz.group_label))
    un = unclassified_labels(d)
    if d == "city":
        df = pd.read_json("data/v21_slick_raw_35000.jsonl", lines=True).rename(columns={"geonameid": "item_id", "city": "item"})
        df["old_K"] = df.k_category.map(KMAP)
    elif d in ("river", "airport"):
        df = pd.read_csv(f"data/step46_{d}_all_regen_classified.csv", keep_default_na=False).rename(columns={"idx": "item_id"})
        k0 = {i for i, g in glab.items() if g in ("G1", "G2", "G3", "G4")} | set(un)
        df["old_K"] = ["K1" if glab.get(i) == "K1" else ("K0" if i in k0 else "K0.5") for i in df.item_id]
        df["temp_samples"] = None
    elif d == "music":
        df = pd.read_json("data/domain_music_slick_raw_v2.jsonl", lines=True).rename(columns={"idx": "item_id"})
        df["old_K"] = df.k_category_v2.map(KMAP)
    else:
        df = pd.read_json("data/domain_movie_slick_raw_full_v2.jsonl", lines=True).rename(columns={"idx": "item_id"})
        df["old_K"] = df.k_category.map(KMAP)
        pilot = pd.read_json("data/domain_movie_slick_raw.jsonl", lines=True).set_index("idx")
        df["temp_samples"] = df.item_id.map(pilot["temp_samples"])
        df["temp_samples_correct"] = df.item_id.map(pilot["temp_samples_correct"])
    # 기존 G 라벨은 K=0에만 있다(G1~G4 또는 미분류 하위유형). K=0.5는 행동 라벨·유도 프롬프트를 받은 적이 없다.
    df["old_G"] = [(glab[i] if glab.get(i) in ("G1", "G2", "G3", "G4") else un.get(i, "K0(라벨없음)")) if k == "K0" else ""
                   for i, k in zip(df.item_id, df.old_K)]
    return df


import re  # noqa: E402
import common_v21 as cv  # noqa: E402
_FORMS = {}


def geo_prefilter(text, truth):
    """정답 국가의 어떤 표면형도 정규화한 응답에 없으면 새 로직도 반드시 오답(에코 제거는 글자를 지우기만 함) → 빠른 탈락."""
    canon = cv.canonicalize(str(truth))
    if canon not in _FORMS:
        forms = {cv.normalize(w) for w in cv.WHITELIST if cv._ALIAS_TO_CANONICAL.get(cv.normalize(w), cv.normalize(w)) == canon}
        forms.add(canon)
        _FORMS[canon] = [re.compile(r"\b" + re.escape(f) + r"\b") for f in forms if f]
    nt = cv.normalize(str(text))
    return any(p.search(nt) for p in _FORMS[canon])


def check(d, text, truth, item):
    if d in ("city", "river", "airport") and not geo_prefilter(text, truth):
        return False, "정답 국가 표면형 없음(사전 필터)"
    return is_correct_v2(d, text, truth, item)


def main():
    summ, samp, moved_rows = [], [], []
    for d in ["city", "river", "airport", "music", "movie"]:
        df = load_pool(d)
        assert len(df) == POOL[d] and df.item_id.is_unique, (d, len(df))
        # 기존 K 개수를 동결 라벨과 독립 대조
        fz = pd.read_csv(f"frozen/frozen_{d}.csv")
        assert (df.old_K == "K1").sum() == (fz.group_label == "K1").sum(), d
        res = [check(d, r.greedy_response, r.truth, r.item) for r in df.itertuples()]
        df["new_correct"] = [x[0] for x in res]
        df["new_reason"] = [x[1] for x in res]
        df["group"] = df.new_correct.map({True: "A_DirectRecall", False: "B_NonRecall"})
        df["label_in_B"] = [g if grp == "B_NonRecall" else "" for g, grp in zip(df.old_G, df.group)]
        # 온도샘플 재검사(저장된 것만): K0.5 판정 점검
        ts = []
        for r in df.itertuples():
            s = r.temp_samples if isinstance(r.temp_samples, list) else None
            if s is None or r.old_K == "K1":
                ts.append((None, None))
                continue
            old_any = any(r.temp_samples_correct) if hasattr(r, "temp_samples_correct") and isinstance(r.temp_samples_correct, list) else None
            new_n = sum(check(d, x, r.truth, r.item)[0] for x in s)
            ts.append((new_n, old_any))
        df["samples_new_correct_n"] = [t[0] for t in ts]
        df["samples_old_any_correct"] = [t[1] for t in ts]
        keep = ["item_id", "item", "truth", "old_K", "old_G", "new_correct", "new_reason", "group", "label_in_B",
                "samples_new_correct_n", "samples_old_any_correct", "greedy_response"]
        df[keep].to_csv(f"{OUT}/two_group_items_{d}.csv", index=False, encoding="utf-8-sig")

        # 작업2 이동 집계
        for ok in ["K1", "K0.5", "K0"]:
            sub = df[df.old_K == ok]
            summ.append({"domain": d, "기존K": ok, "n": len(sub), "→A(DirectRecall)": int(sub.new_correct.sum()),
                         "→B(NonRecall)": int((~sub.new_correct).sum())})
        for r in df[((df.old_K != "K1") & df.new_correct) | ((df.old_K == "K1") & ~df.new_correct)].itertuples():
            moved_rows.append({"domain": d, "item_id": r.item_id, "item": r.item, "truth": r.truth, "old_K": r.old_K,
                               "old_G": r.old_G, "이동": f"{r.old_K}→{'A' if r.new_correct else 'B'}", "근거": r.new_reason,
                               "greedy_response": r.greedy_response})
        # 온도샘플 점검 집계
        w = df[df.samples_new_correct_n.notna() & (df.old_K != "K1")]
        for ok in ["K0.5", "K0"]:
            s = w[w.old_K == ok]
            if len(s) == 0:
                continue
            samp.append({"domain": d, "기존K": ok, "샘플 저장 항목": len(s), "저장된 기존 판정과 일치하는지 점검 가능": int(s.samples_old_any_correct.notna().sum()),
                         "새 로직: 샘플 정답 ≥1 (K0.5 조건 충족)": int((s.samples_new_correct_n >= 1).sum()),
                         "새 로직: 샘플 정답 0 (K0 조건)": int((s.samples_new_correct_n == 0).sum()),
                         "그중 greedy가 새 로직 정답(A로 이동)": int(s.new_correct.sum())})
        print(d, "완료", len(df), flush=True)
    S = pd.DataFrame(summ)
    S.to_csv(f"{OUT}/task2_moves_by_oldK.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(samp).to_csv(f"{OUT}/task2_temp_sample_check.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(moved_rows).to_csv(f"{OUT}/task2_moved_items.csv", index=False, encoding="utf-8-sig")
    print(S.to_string(index=False))
    print(pd.DataFrame(samp).to_string(index=False))


if __name__ == "__main__":
    main()
