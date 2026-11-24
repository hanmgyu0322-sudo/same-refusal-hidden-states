# What this script makes: freezes refusal/incorrect origin and P1-P5 success per item (step54_g1g4_final.csv). Used in the paper: Table 2.
"""step54 작업4 — G1~G4·미분류 최종 확정(Non-Recall 안), 독립 카운트 검증, step53 대비 변화표.
라벨 구성:
  K1(=Direct Recall, 그룹 A) : step53 two_groups_final 그룹 A
  B 안 거절·환각 출신(K0 출신 + K0.5 출신) : 작업3 v2 일치 수로 G1/G2(거절)·G3/G4(환각), 엄격(≥4) 플래그
  B 안 K0 출신 미분류 : step53 그대로(미분류:하위유형)
  B 안 K0.5 출신 미분류 : 작업1 행동 라벨(미분류:하위유형)
  B 안 기존 K1 탈락 9개 : task4_k1drop(공항 1 → 유도 v2로 배정, 음악 8 → '미분류:분류기충돌'(옛 행동 분류기 correct, v2 오답))
검증(독립): ① 라벨별 합 = 원본 풀 행수(원본 파일을 따로 읽음) ② G1~G4+미분류 = B(two_groups_final에서 따로 집계) ③ item 중복 0
 ④ 완화·엄격 G2+G4 비율(거절·환각 출신 대비) 출력 ⑤ K0 출신만 다시 세어 작업3 요약과 대조.
결과: step54/step54_g1g4_final.csv(+SHA256), step54/step54_g1g4_change_vs_step53.csv, step54/results/task4_checks.csv"""
import hashlib
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}
POOL = {"city": ("data/v21_slick_raw_35000.jsonl", "geonameid"), "river": ("data/step46_river_all_regen_classified.csv", "idx"),
        "airport": ("data/step46_airport_all_regen_classified.csv", "idx"), "music": ("data/domain_music_slick_raw_v2.jsonl", "idx"),
        "movie": ("data/domain_movie_slick_raw_full_v2.jsonl", "idx")}
G = pd.read_csv("step53/results/two_groups_final.csv", keep_default_na=False)
J = pd.read_csv("step54/results/induction_v2_judged.csv")
K05 = pd.read_csv("step54/results/k05_behavior_labels.csv", keep_default_na=False)
DROP = pd.read_csv("step54/results/k1drop_labels.csv", keep_default_na=False)
PIDS = ["P1", "P2", "P3", "P4", "P5"]
out, checks, change = [], [], []
for d in KR:
    g = G[G.domain == d].set_index("item_id")
    j = J[J.domain == d].set_index("item_id")
    rows = []
    for i, r in g.iterrows():
        rec = {"domain": d, "item_id": i, "group": r.group, "origin": {"K1": "K1", "K0.5": "K0.5", "K0": "K0"}[r.old_K]}
        if r.group == "A_DirectRecall":
            rec["label"] = "K1(DirectRecall)"
        elif i in j.index:
            q = j.loc[i]
            rec.update({"label": q.G_lenient, "origin_behavior": q.origin, "v2_mc": int(q.v2_mc), "strict_ge4": bool(q.strict_ge4),
                        **{f"{p}_v2": bool(q[p]) for p in PIDS}, "old_mc": q.old_mc})
        elif r.old_K == "K1":
            x = DROP[(DROP.domain == d) & (DROP.item_id == i)].iloc[0]
            rec["label"] = x.label if x.label.startswith("G") else "미분류:분류기충돌"
            rec["origin"] = "K1탈락"
            if x.label.startswith("G"):
                rec.update({"origin_behavior": x.behavior, "v2_mc": int(float(x.v2_mc)), "strict_ge4": int(float(x.v2_mc)) >= 4,
                            **{f"{p}_v2": str(x[p]) == "True" for p in PIDS}})
        elif r.old_K == "K0.5":
            b = K05[(K05.domain == d) & (K05.item_id == i)].behavior.iloc[0]
            assert b not in ("refusal", "hallucination"), (d, i)
            rec["label"] = "미분류:" + b
        else:
            assert r.label_in_B.startswith("미분류"), (d, i, r.label_in_B)
            rec["label"] = r.label_in_B
        rows.append(rec)
    df = pd.DataFrame(rows)
    out.append(df)
    raw = pd.read_json(POOL[d][0], lines=True) if POOL[d][0].endswith("jsonl") else pd.read_csv(POOL[d][0], keep_default_na=False)
    nB = int((g.group == "B_NonRecall").sum())
    B = df[df.group == "B_NonRecall"]
    lab = B.label.str.replace(r"^미분류:.*", "미분류", regex=True).value_counts()
    ref, hal = B[B.origin_behavior == "refusal"], B[B.origin_behavior == "hallucination"]
    k0 = B[B.origin == "K0"]; lab0 = k0.label.str.replace(r"^미분류:.*", "미분류", regex=True).value_counts()
    c = {"domain": d, "풀(원본 행수)": len(raw), "A": int((df.group == "A_DirectRecall").sum()), "B(그룹 파일)": nB,
         **{x: int(lab.get(x, 0)) for x in ["G1", "G2", "G3", "G4", "미분류"]},
         "G1+G2+G3+G4+미분류 = B": int(lab.sum()) == nB, "A+B = 풀": len(df) == len(raw), "item 중복": int(df.item_id.duplicated().sum()),
         "완화 G2 / 거절출신": f"{(ref.label == 'G2').mean():.1%}", "엄격 G2 / 거절출신": f"{ref.strict_ge4.mean():.1%}",
         "완화 G4 / 환각출신": f"{(hal.label == 'G4').mean():.1%}" if len(hal) else "—", "엄격 G4 / 환각출신": f"{hal.strict_ge4.mean():.1%}" if len(hal) else "—",
         **{f"K0출신 {x}": int(lab0.get(x, 0)) for x in ["G1", "G2", "G3", "G4", "미분류"]}}
    assert c["G1+G2+G3+G4+미분류 = B"] and c["A+B = 풀"] and c["item 중복"] == 0, c
    checks.append(c)
    s53 = pd.read_csv("step53/results/task3_counts.csv").set_index("domain").loc[d]
    for x in ["G1", "G2", "G3", "G4", "미분류"]:
        change.append({"도메인": KR[d], "라벨": x, "step53(K0 출신만, 옛 유도 판정)": int(s53[f"B 중 {x}"]),
                       "step54 K0 출신만(v2 유도 판정)": int(lab0.get(x, 0)), "step54 K0.5 출신 추가": int(B[B.origin == "K0.5"].label.str.replace(r"^미분류:.*", "미분류", regex=True).eq(x).sum()),
                       "step54 기존K1 탈락": int(B[B.origin == "K1탈락"].label.str.replace(r"^미분류:.*", "미분류", regex=True).eq(x).sum()),
                       "step54 최종": int(lab.get(x, 0))})
F = pd.concat(out, ignore_index=True)
F.to_csv("step54/step54_g1g4_final.csv", index=False, encoding="utf-8-sig")
h = hashlib.sha256(open("step54/step54_g1g4_final.csv", "rb").read()).hexdigest()
open("step54/step54_g1g4_final.sha256", "w").write(f"{h}  step54/step54_g1g4_final.csv\n")
pd.DataFrame(checks).to_csv("step54/results/task4_checks.csv", index=False, encoding="utf-8-sig")
CH = pd.DataFrame(change); CH.to_csv("step54/step54_g1g4_change_vs_step53.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(checks).T.to_string()); print(CH.to_string(index=False)); print("SHA256", h)
