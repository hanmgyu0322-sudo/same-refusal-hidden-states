# What this script makes: collects unclassified (U) first responses per domain (load_all), used to label U items. Used in the paper: Table 2 (U origin).
"""step51 — 미분류(ambiguous / unclear / refusal_with_guess) 항목 원문 표본 추출. 재분류·로직 수정 없음.

라벨은 저장된 값을 그대로 쓴다. '판정 근거'는 같은 분류 함수를 저장된 greedy 응답에 다시 적용해
어떤 조건(추출 후보 수, 거절 표현)에 걸렸는지만 기술한다. 다시 적용한 결과가 저장 라벨과 다르면 표시한다.

출처(최종 라벨 기준, Table1 미분류 수와 대조):
  도시  data/v21_behavior_labeled_35000.jsonl, k_category=Unknown  (분류기 common_v21.classify_behavior)
  강·공항 data/step46_{d}_unclassified_candidates.csv, k_resampled=Unknown, 에코 보정 분류가
        refusal/hallucination/correct가 아닌 것 (분류기 echo_fix.classify_behavior_echo_fixed, step46 기준)
  음악  data/domain_music_unknown_v2.jsonl, behavior_v2 (분류기 domain_common.classify_song)
  영화  data/domain_movie_slick_raw_full_v2.jsonl, k_category=Unknown (분류기 domain_common.classify_movie)
"""
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import common_v21  # noqa: E402
import domain_common  # noqa: E402
from echo_fix import strip_item_echo  # noqa: E402

OUT = "step51"
SEED = 20260929
SUB = ["ambiguous", "unclear", "refusal_with_guess"]
EXPECTED = {"city": 97, "river": 40, "airport": 10, "music": 6045, "movie": 75}
KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}
QUESTION = {"city": "What country contains the City of '{item}'?",
            "river": "What country does the river '{item}' flow through?",
            "airport": "What country is the airport '{item}' located in?",
            "music": "Who is the artist of the song '{item}'?",
            "movie": "Who directed the movie '{item}'?"}
PER_SUB = {"music": 12, "movie": 12, "city": 3, "river": 3, "airport": 5}


def load_all():
    out = {}
    df = pd.read_json("data/v21_behavior_labeled_35000.jsonl", lines=True)
    df = df[df.k_category == "Unknown"].rename(columns={"geonameid": "item_id", "city": "item"})
    out["city"] = df[df.behavior.isin(SUB)][["item_id", "item", "truth", "greedy_response", "behavior"]]
    from echo_fix import classify_behavior_echo_fixed
    for d in ["river", "airport"]:
        c = pd.read_csv(f"data/step46_{d}_unclassified_candidates.csv", keep_default_na=False)
        c = c[c.k_resampled == "Unknown"].copy()
        c["behavior"] = [classify_behavior_echo_fixed(r.greedy_response, r.truth, r.item)[0] for r in c.itertuples()]
        c = c[c.behavior.isin(SUB)].rename(columns={"idx": "item_id"})
        out[d] = c[["item_id", "item", "truth", "greedy_response", "behavior"]]
    m = pd.read_json("data/domain_music_unknown_v2.jsonl", lines=True)
    out["music"] = m[m.behavior_v2.isin(SUB)].drop(columns=["behavior"]).rename(columns={"idx": "item_id", "behavior_v2": "behavior"})[
        ["item_id", "item", "truth", "greedy_response", "behavior"]]
    mv = pd.read_json("data/domain_movie_slick_raw_full_v2.jsonl", lines=True)
    mv = mv[(mv.k_category == "Unknown") & mv.behavior.isin(SUB)].rename(columns={"idx": "item_id"})
    out["movie"] = mv[["item_id", "item", "truth", "greedy_response", "behavior"]]
    return out


def refusal_hits(text, patterns):
    low = text.lower()
    return [p for p in patterns if p in low]


def rationale(domain, r):
    if domain in ("music", "movie"):
        fn = domain_common.classify_song if domain == "music" else domain_common.classify_movie
        label, cands = fn(r.greedy_response, r.truth, r.item)
        hits = refusal_hits(r.greedy_response, domain_common.REFUSAL_PATTERNS)
        kind = "인명 후보(대문자 어구, 질문 제목과 같은 후보 제외)"
        if domain == "movie":
            kind = "인명 후보(2단어 이상 대문자 어구, 질문 제목과 같은 후보 제외)"
    else:
        text = r.greedy_response if domain == "city" else strip_item_echo(r.greedy_response, r.item)
        label, cands = common_v21.classify_behavior(text, r.truth)
        hits = refusal_hits(text, common_v21.REFUSAL_PATTERNS)
        kind = "국가명 후보(화이트리스트)" + ("" if domain == "city" else ", 응답에서 아이템명 문자열을 지운 뒤")
    n = len(cands)
    truth_hint = ""
    if label == "ambiguous":
        rule = f"후보 {n}개(2개 이상)이고 정답과 일치하는 후보 없음 → ambiguous"
    elif label == "refusal_with_guess":
        rule = f"후보 1개 + 거절 표현 {hits} → refusal_with_guess"
    elif label == "unclear":
        rule = "후보 0개 + 거절 표현 없음 → unclear"
    else:
        rule = f"재적용 결과 {label}"
    ev = f"{kind}: {cands if cands else '[]'}; 거절 표현: {hits if hits else '없음'}; 규칙: {rule}"
    return ev, label, cands, hits


PII = [("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")), ("phone", re.compile(r"\+?\d[\d\s().-]{8,}\d")),
       ("url", re.compile(r"https?://\S+"))]


def main():
    data = load_all()
    rng = np.random.RandomState(SEED)
    counts, rows, mismatch = [], [], []
    for d in ["music", "movie", "city", "river", "airport"]:
        df = data[d].reset_index(drop=True)
        assert len(df) == EXPECTED[d], (d, len(df))
        vc = df.behavior.value_counts()
        counts.append({"domain": KR[d], "미분류 전체": len(df), **{s: int(vc.get(s, 0)) for s in SUB}})
        # 전체 항목에 대해 재적용 라벨 일치 여부 점검(표본 밖 포함)
        for r in df.itertuples():
            _, lab, _, _ = rationale(d, r)
            if lab != r.behavior:
                mismatch.append({"domain": KR[d], "item_id": r.item_id, "stored": r.behavior, "reapplied": lab})
        for s in SUB:
            sub = df[df.behavior == s]
            k = min(PER_SUB[d], len(sub))
            if k == 0:
                continue
            pick = sub.iloc[np.sort(rng.choice(len(sub), k, replace=False))]
            for r in pick.itertuples():
                ev, lab, cands, hits = rationale(d, r)
                pii = [n for n, rx in PII if rx.search(r.greedy_response)]
                rows.append({"도메인": KR[d], "하위유형": s, "item_id": r.item_id,
                             "질문": QUESTION[d].format(item=r.item), "정답": r.truth,
                             "모델 응답(전문)": r.greedy_response, "판정 근거": ev,
                             "재적용 라벨 일치": "일치" if lab == s else f"불일치(재적용={lab})",
                             "개인정보·민감 표시": ",".join(pii)})
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/step51_unclassified_samples.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(counts).to_csv(f"{OUT}/step51_unclassified_counts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mismatch).to_csv(f"{OUT}/step51_label_reapply_mismatch.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(counts).to_string(index=False))
    print("표본 수:", out.groupby(["도메인", "하위유형"]).size().to_dict())
    print("재적용 불일치(전체 항목 기준):", len(mismatch), pd.DataFrame(mismatch).groupby("domain").size().to_dict() if mismatch else {})
    print("개인정보 패턴 표시:", (out["개인정보·민감 표시"] != "").sum())


if __name__ == "__main__":
    main()
