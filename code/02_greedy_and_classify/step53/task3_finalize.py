# What this script makes: freezes the DAS / non-DAS split with independent counts (two_groups_final.csv). Used in the paper: Table 2.
"""step53 작업3 — 2그룹 확정과 독립 카운트 검증.
(1) 풀 전체 수: 원본 파일을 따로 읽어 행 수·고유 id 수 (2) A 수: 항목 파일에서 new_correct=True 직접 집계
(3) B 수: new_correct=False 직접 집계 (4) 이동 경로 합산: 기존K1 − (K1→B) + (K0.5→A) + (K0→A) = A 인지
(5) A∪B id 집합 = 원본 id 집합, A∩B = ∅ (6) B 안의 기존 라벨 구성(G1~G4·미분류·K0.5) 집계, A로 이동한 항목은 라벨 제거 확인.
결과: step53/results/two_groups_final.csv(전 항목: domain,item_id,group,label_in_B), task3_counts.csv, SHA256"""
import hashlib, json, os
import pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = {"city": ("data/v21_slick_raw_35000.jsonl", "geonameid"), "river": ("data/step46_river_all_regen_classified.csv", "idx"),
       "airport": ("data/step46_airport_all_regen_classified.csv", "idx"), "music": ("data/domain_music_slick_raw_v2.jsonl", "idx"),
       "movie": ("data/domain_movie_slick_raw_full_v2.jsonl", "idx")}
rows, allrows, ev = [], [], []
for d, (f, idc) in SRC.items():
    raw = pd.read_json(f, lines=True) if f.endswith("jsonl") else pd.read_csv(f, keep_default_na=False)
    ids = set(raw[idc])
    it = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False)
    it["new_correct"] = it.new_correct.astype(str) == "True"
    # B 안 라벨: K=0은 기존 G1~G4·미분류, K=0.5는 행동 라벨 없음, 기존 K=1에서 탈락한 항목은 따로 표시
    it.loc[~it.new_correct & (it.old_K == "K0.5"), "label_in_B"] = "K0.5(행동라벨 없음)"
    it.loc[~it.new_correct & (it.old_K == "K1"), "label_in_B"] = "기존K1(재검사 탈락)"
    A, B = it[it.new_correct], it[~it.new_correct]
    nA_direct, nB_direct = len(A), len(B)
    k = it.old_K.value_counts()
    path = k.get("K1", 0) - ((it.old_K == "K1") & ~it.new_correct).sum() + ((it.old_K == "K0.5") & it.new_correct).sum() + ((it.old_K == "K0") & it.new_correct).sum()
    checks = {"풀 행수(원본)": len(raw), "풀 고유 id(원본)": len(ids), "A 직접": nA_direct, "B 직접": nB_direct,
              "A+B = 풀": nA_direct + nB_direct == len(raw), "이동경로 합산 A": int(path), "경로 합산 = A 직접": int(path) == nA_direct,
              "A∪B id = 원본 id": set(A.item_id) | set(B.item_id) == ids, "A∩B = ∅": len(set(A.item_id) & set(B.item_id)) == 0,
              "A에 라벨 남음": int((A.label_in_B != "").sum())}
    assert checks["A+B = 풀"] and checks["경로 합산 = A 직접"] and checks["A∪B id = 원본 id"] and checks["A∩B = ∅"] and checks["A에 라벨 남음"] == 0, (d, checks)
    lab = B.label_in_B.str.replace(r"^미분류:.*", "미분류", regex=True).value_counts()
    cats = ["G1", "G2", "G3", "G4", "미분류", "K0(라벨없음)", "K0.5(행동라벨 없음)", "기존K1(재검사 탈락)"]
    assert lab.sum() == nB_direct and set(lab.index) <= set(cats), (d, lab.to_dict())
    rows.append({"domain": d, **checks, **{f"B 중 {x}": int(lab.get(x, 0)) for x in cats}})
    allrows.append(it[["item_id", "group", "old_K", "old_G", "label_in_B"]].assign(domain=d))
C = pd.DataFrame(rows)
C.to_csv("step53/results/task3_counts.csv", index=False, encoding="utf-8-sig")
F = pd.concat(allrows)[["domain", "item_id", "group", "old_K", "old_G", "label_in_B"]]
F.to_csv("step53/results/two_groups_final.csv", index=False, encoding="utf-8-sig")
h = hashlib.sha256(open("step53/results/two_groups_final.csv", "rb").read()).hexdigest()
open("step53/results/two_groups_final.sha256", "w").write(f"{h}  step53/results/two_groups_final.csv\n# 정답체크 로직 {open('step53/k_check_v2.sha256').read().split()[0]}  step53/k_check_v2.py\n")
print(C.T.to_string()); print("SHA256", h)
