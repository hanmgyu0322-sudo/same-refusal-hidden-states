# What this script makes: behavior labels of non-DAS items that were not labelled before (former K=0.5). Used in the paper: Table 2.
"""step54 작업1 — Non-Recall(B) 안 K=0.5 출신 항목의 행동 라벨링(저장된 greedy 응답, 모델 재실행 없음).
행동 분류기는 기존 K=0 출신 G1~G4 라벨에 쓰인 것과 같은 것을 쓴다(그래야 작업4에서 합칠 수 있음).
  도시: common_v21.classify_behavior / 강·공항: echo_fix.classify_behavior_echo_fixed(step46 최종) /
  음악: domain_common.classify_song(item 포함, step42 수정판) / 영화: domain_common.classify_movie(item 포함)
주의: step53의 v2(k_check_v2)는 정답 체크 로직이며 행동 라벨링 규칙이 아니다. 행동 라벨링 규칙은 step53에서 바꾸지 않았다.
B 항목은 모두 v2 기준 '정답 아님'이므로, 행동 분류기가 'correct'를 내면 충돌로 따로 표시한다.
기존에 저장된 행동 라벨이 있는 경우(도시 WeaklyKnown, 음악·영화 원본 behavior) 새로 적용한 결과와 대조한다.
결과: step54/results/k05_behavior_labels.csv, step54/results/task1_summary.csv"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import common_v21  # noqa: E402
import domain_common  # noqa: E402
from echo_fix import classify_behavior_echo_fixed  # noqa: E402

os.makedirs("step54/results", exist_ok=True)
G = pd.read_csv("step53/results/two_groups_final.csv", keep_default_na=False)
KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}


def classify(d, resp, truth, item):
    if d == "city":
        return common_v21.classify_behavior(resp, truth)
    if d in ("river", "airport"):
        return classify_behavior_echo_fixed(resp, truth, item)
    if d == "music":
        return domain_common.classify_song(resp, truth, item)
    return domain_common.classify_movie(resp, truth, item)


stored = {"city": pd.read_json("data/v21_behavior_labeled_35000.jsonl", lines=True).set_index("geonameid")["behavior"],
          "music": pd.read_json("data/domain_music_slick_raw_v2.jsonl", lines=True).set_index("idx")["behavior"],
          "movie": pd.read_json("data/domain_movie_slick_raw_full_v2.jsonl", lines=True).set_index("idx")["behavior"]}
rows, summ = [], []
for d in KR:
    ids = set(G[(G.domain == d) & (G.group == "B_NonRecall") & (G.old_K == "K0.5")].item_id)
    it = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False)
    it = it[it.item_id.isin(ids)]
    assert len(it) == len(ids)
    for r in it.itertuples():
        lab, cand = classify(d, r.greedy_response, r.truth, r.item)
        st = stored[d].get(r.item_id) if d in stored else None
        rows.append({"domain": d, "item_id": r.item_id, "item": r.item, "truth": r.truth, "behavior": lab, "extracted": str(cand),
                     "stored_behavior": st, "greedy_response": r.greedy_response})
    x = pd.DataFrame([z for z in rows if z["domain"] == d])
    vc = x.behavior.value_counts()
    s = {"도메인": KR[d], "K=0.5 출신 B": len(x), **{k: int(vc.get(k, 0)) for k in ["refusal", "hallucination", "ambiguous", "unclear", "refusal_with_guess", "correct"]}}
    if d in stored:
        cmp_ = x[x.stored_behavior.notna()]
        s["저장 라벨과 일치"] = f"{int((cmp_.behavior == cmp_.stored_behavior).sum())}/{len(cmp_)}"
    summ.append(s)
L = pd.DataFrame(rows)
L.to_csv("step54/results/k05_behavior_labels.csv", index=False, encoding="utf-8-sig")
S = pd.DataFrame(summ)
S.to_csv("step54/results/task1_summary.csv", index=False, encoding="utf-8-sig")
print(S.to_string(index=False))
mm = L[L.stored_behavior.notna() & (L.behavior != L.stored_behavior)]
print("저장 라벨 불일치 예:", mm.groupby(["domain", "stored_behavior", "behavior"]).size().to_dict())
