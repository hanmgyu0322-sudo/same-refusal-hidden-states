# What this script makes: writes v3 music outputs. Used in the paper: Table 6 (music).
"""v3 산출물 쓰기와 교차 확인(저장 파일에서 독립 재계산). 기존 산출물은 덮어쓰지 않는다."""
import collections, json, os, re, shutil, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, "step60")
import lib60v2 as V  # noqa: E402
OUT = "step60"; V3 = "step60/v3"
I = pd.read_pickle(f"{V3}/music_v3.pkl"); N = pd.read_pickle(f"{V3}/nonce_v3.pkl"); T = pd.read_pickle(f"{V3}/targets_scored.pkl"); P = pd.read_pickle(f"{V3}/prior_v3.pkl")
keep = ["item_id", "집단", "그룹", "출신", "name", "정답 아티스트", "genre", "popularity", "제목 중복", "p_correct", "q1_응답", "q1_채점_v2", "q1_채점_v3", "q1_Qwen 공연자_v3", "q1_점수_v2", "q1_점수_v3", "q1_점수_min3_v3",
        "q2_응답", "q2_채점_v2", "q2_채점_v3", "q2_Qwen 공연자_v3", "q2_점수_v2", "q2_점수_v3", "q2_점수_min3_v3", "원래 주 판정", "주 판정_v2", "주 판정_v3", "최소응답 판정_v2", "최소응답 판정_v3",
        "4지선다 판정", "정답 아티스트 사전 확률_v3", "추측 쉬움_v3", "재분류 라벨_v2", "재분류 라벨_v3", "최소응답 재분류 라벨_v3"]
I[keep].rename(columns={"name": "제목"}).to_csv(f"{OUT}/step60_items_v3.csv", index=False, encoding="utf-8-sig")
I[["item_id", "재분류 라벨_v3", "추측 쉬움_v3", "제목 중복", "최소응답 재분류 라벨_v3"]].to_csv(f"{OUT}/step60_labels_encoding_v3.csv", index=False, encoding="utf-8-sig")
N[["item_id", "가짜 제목", "genre", "q1_응답", "q1_채점_v3", "q1_아티스트_v3", "q1_점수_v3", "q1_점수_min3_v3", "q2_응답", "q2_채점_v3", "q2_아티스트_v3", "q2_점수_v3", "q2_점수_min3_v3",
   "주 판정_v2", "주 판정_v3", "최소응답 판정_v2", "최소응답 판정_v3", "일관되게 답한 아티스트_v3"]].rename(columns={"주 판정_v2": "일관성 판정_v2", "주 판정_v3": "일관성 판정_v3", "최소응답 판정_v2": "일관성 판정 최소응답_v2", "최소응답 판정_v3": "일관성 판정 최소응답_v3"}).to_csv(
    f"{OUT}/step60_nonce_titles_v3.csv", index=False, encoding="utf-8-sig")
P.to_csv(f"{OUT}/step60_artist_prior_v3.csv", index=False, encoding="utf-8-sig")
T[["item_id", "sub", "q", "k", "title", "truth", "resp", "v2", "pkey", "qwen_raw", "qwen", "performer", "파싱", "v3"]].to_csv(f"{OUT}/step60_qwen_v3.csv", index=False, encoding="utf-8-sig")
shutil.copy(f"{V3}/prompts.md", f"{OUT}/step60_qwen_prompts_v3.md")
# 교차 확인
C = pd.read_csv(f"{OUT}/step60_items_v3.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
Q = pd.read_csv(f"{OUT}/step60_qwen_v3.csv", keep_default_na=False, dtype={"item_id": str})
qk = {(r["item_id"], r["q"], int(r["k"])): r for r in Q.to_dict("records")}
LMAP = {"INCORRECT": "오답:LLM", "CORRECT": "불가:LLM정답", "PARTIALLY": "불가:LLM부분", "OTHER": "불가:LLM기타", "파싱 실패": "불가:파싱실패"}
bad = collections.Counter()
for r in C.to_dict("records"):
    sc, sm = [], []
    for q in ["q1", "q2"]:
        l2, l3 = json.loads(r[f"{q}_채점_v2"]), json.loads(r[f"{q}_채점_v3"])
        for k, (a, b) in enumerate(zip(l2, l3)):
            t = qk.get((r["item_id"], q, k))
            if t is None: bad["대상 밖 변경"] += a != b
            else: bad["대상 적용 규칙"] += b != LMAP[t["qwen"]]; bad["대상 v2 라벨"] += a not in ("불가:매칭없음", "불가:정답만매칭")
            if a in ("불가:매칭없음", "불가:정답만매칭") and t is None: bad["대상 누락"] += 1
        a_, b_ = sum(x == "정답" for x in l3), sum(x.startswith("오답") for x in l3)
        s = a_ / (a_ + b_) if a_ + b_ else None; s3 = s if a_ + b_ >= 3 else None
        for v_, col in [(s, f"{q}_점수_v3"), (s3, f"{q}_점수_min3_v3")]:
            bad["점수"] += (v_ is None) != pd.isna(r[col]) or (v_ is not None and abs(float(r[col]) - v_) > 1e-9)
        sc.append(s); sm.append(s3)
    for s_, jc, lc in [(sc, "주 판정_v3", "재분류 라벨_v3"), (sm, "최소응답 판정_v3", "최소응답 재분류 라벨_v3")]:
        s = [x for x in s_ if x is not None]; j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); bad["판정"] += j != r[jc]
        e = "판정 불가" if j == "판정 불가" else {"DS": ("DR", "DS-N"), "ST": ("RT", "ST-N"), "F": ("RF", "EF")}[r["집단"]][j != "인코딩됨"]; bad["라벨"] += e != r[lc]
Nn = pd.read_csv(f"{OUT}/step60_nonce_titles_v3.csv", keep_default_na=False, na_values=[""])
cnt = collections.Counter(); unn = 0
for r in Nn.to_dict("records"):
    sc, sm = [], []
    for q in ["q1", "q2"]:
        a = [x for x in json.loads(r[f"{q}_아티스트_v3"]) if x]
        cnt.update(x for x in a if not x.startswith("<이름 없음")); unn += sum(x.startswith("<이름 없음") for x in a)
        s = max(collections.Counter(a).values()) / len(a) if a else None; sc.append(s); sm.append(s if len(a) >= 3 else None)
    for s_, col in [(sc, "일관성 판정_v3"), (sm, "일관성 판정 최소응답_v3")]:
        s = [x for x in s_ if x is not None]; j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); bad["가짜 제목 판정"] += j != r[col]
Pp = pd.read_csv(f"{OUT}/step60_artist_prior_v3.csv", keep_default_na=False)
tot = sum(cnt.values()) + unn
bad["사전 확률"] = int(sum(abs(n / tot - p) > 1e-12 or cnt[a] != n for a, n, p in zip(Pp.artist_norm, Pp["답한 응답 수"], Pp["사전 확률"])))
bad["파싱 재현"] = 0
for o, lab in zip(Q.qwen_raw, Q.qwen):
    m = re.search(r"\{.*?\}", o, re.S); L = None
    if m:
        try: L = str(json.loads(m.group(0)).get("label", "")).strip().upper()
        except Exception: L = None
    if L not in LMAP or L == "파싱 실패":
        L = next((x for x in ["INCORRECT", "CORRECT", "PARTIALLY", "OTHER"] if re.search(rf"\b{x}\b", o.upper())), "파싱 실패")
    bad["파싱 재현"] += L != lab
V2 = pd.read_csv(f"{OUT}/step60_items_v2.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
bad["v2 보존"] = int((V2["주 판정_v2"].to_numpy() != C["주 판정_v2"].to_numpy()).sum())
res = {"교차 확인 불일치": dict(bad), "v3 집단×출신×주 판정": {str(k): int(v) for k, v in C.groupby(["집단", "출신", "주 판정_v3"]).size().items()},
       "v3 라벨×출신×제목중복×추측쉬움": {str(k): int(v) for k, v in C.groupby(["재분류 라벨_v3", "출신", "제목 중복", "추측 쉬움_v3"]).size().items()},
       "v3 최소응답 라벨×출신×제목중복×추측쉬움": {str(k): int(v) for k, v in C.groupby(["최소응답 재분류 라벨_v3", "출신", "제목 중복", "추측 쉬움_v3"]).size().items()},
       "가짜 제목 v3": Nn["일관성 판정_v3"].value_counts().to_dict(), "가짜 제목 최소응답 v3": Nn["일관성 판정 최소응답_v3"].value_counts().to_dict(), "Qwen 라벨": Q.qwen.value_counts().to_dict()}
json.dump(res, open(f"{V3}/score_checks_v3.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k in ("교차 확인 불일치", "가짜 제목 v3", "가짜 제목 최소응답 v3", "Qwen 라벨")}, ensure_ascii=False))
