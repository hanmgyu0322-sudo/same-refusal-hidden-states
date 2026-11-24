# What this script makes: independent cross-check of the v3b outputs. Used in the paper: Table 6 (music).
"""v3b 교차 확인(저장 파일에서 독립 재계산)과 표 대조."""
import collections, json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, "step60")
import lib60v2 as V  # noqa: E402
OUT = "step60"
C = pd.read_csv(f"{OUT}/step60_items_v3b.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
Q = pd.read_csv(f"{OUT}/step60_qwen_v3b.csv", keep_default_na=False, dtype={"item_id": str})
V2 = pd.read_csv(f"{OUT}/step60_items_v2.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
V3 = pd.read_csv(f"{OUT}/step60_items_v3.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
O1 = pd.read_csv(f"{OUT}/step60_items.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
def pn(s):
    s = str(s or "").strip(); a = V.anorm(s); return a if a else " ".join(s.casefold().split())
bad = collections.Counter()
exp = {}
for r in Q.to_dict("records"):
    if r["qwen"] == "INCORRECT":
        if not r["performer"].strip(): e = "불가:LLM이름없음"
        elif r["sub"] != "NONCE" and (lambda a, b: a and b and (a == b or V.is_truth(a, b)))(pn(r["performer"]), pn(r["truth"])): e = "불가:LLM정답이름"
        else: e = "오답:LLM"
    else:
        e = {"CORRECT": "불가:LLM정답", "PARTIALLY": "불가:LLM부분", "OTHER": "불가:LLM기타"}.get(r["qwen"], "불가:파싱실패")
    bad["규칙 재현"] += e != r["v3b"]; exp[(r["item_id"], r["q"], int(r["k"]))] = e
for r, v2 in zip(C.to_dict("records"), V2.to_dict("records")):
    sc, sm = [], []
    for q in ["q1", "q2"]:
        l, l2 = json.loads(r[f"{q}_채점_v3b"]), json.loads(v2[f"{q}_채점_v2"])
        for k, (a, b) in enumerate(zip(l, l2)):
            e = exp.get((r["item_id"], q, k)); bad["적용"] += a != (e if e else b)
        a_, b_ = sum(x == "정답" for x in l), sum(x.startswith("오답") for x in l); s = a_ / (a_ + b_) if a_ + b_ else None; s3 = s if a_ + b_ >= 3 else None
        for vv, col in [(s, f"{q}_점수_v3b"), (s3, f"{q}_점수_min3_v3b")]:
            bad["점수"] += (vv is None) != pd.isna(r[col]) or (vv is not None and abs(float(r[col]) - vv) > 1e-9)
        sc.append(s); sm.append(s3)
    for s_, jc, lc in [(sc, "주 판정_v3b", "재분류 라벨_v3b"), (sm, "최소응답 판정_v3b", "최소응답 재분류 라벨_v3b")]:
        s = [x for x in s_ if x is not None]; j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); bad["판정"] += j != r[jc]
        e = "판정 불가" if j == "판정 불가" else {"DS": ("DR", "DS-N"), "ST": ("RT", "ST-N"), "F": ("RF", "EF")}[r["집단"]][j != "인코딩됨"]; bad["라벨"] += e != r[lc]
bad["v1 보존"] = int((C["주 판정_v1"].to_numpy() != O1["주 판정"].to_numpy()).sum() + (C["재분류 라벨_v1"].to_numpy() != O1["재분류 라벨"].to_numpy()).sum())
bad["v2 보존"] = int((C["주 판정_v2"].to_numpy() != V2["주 판정_v2"].to_numpy()).sum() + (C["재분류 라벨_v2"].to_numpy() != V2["재분류 라벨_v2"].to_numpy()).sum())
bad["v3 보존"] = int((C["주 판정_v3"].to_numpy() != V3["주 판정_v3"].to_numpy()).sum() + (C["재분류 라벨_v3"].to_numpy() != V3["재분류 라벨_v3"].to_numpy()).sum())
Nn = pd.read_csv(f"{OUT}/step60_nonce_titles_v3b.csv", keep_default_na=False, na_values=[""]); cnt = collections.Counter()
for r in Nn.to_dict("records"):
    sc, sm = [], []
    for q in ["q1", "q2"]:
        a = [x for x in json.loads(r[f"{q}_아티스트_v3b"]) if x]; cnt.update(a)
        s = max(collections.Counter(a).values()) / len(a) if a else None; sc.append(s); sm.append(s if len(a) >= 3 else None)
    for s_, col in [(sc, "일관성 판정_v3b"), (sm, "일관성 판정 최소응답_v3b")]:
        s = [x for x in s_ if x is not None]; j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); bad["가짜 제목 판정"] += j != r[col]
P = pd.read_csv(f"{OUT}/step60_artist_prior_v3b.csv", keep_default_na=False); tot = sum(cnt.values())
bad["사전 확률"] = int(sum(cnt[a] != n or abs(n / tot - p) > 1e-12 for a, n, p in zip(P.artist_norm, P["답한 응답 수"], P["사전 확률"])) + (P["답한 응답 수"].sum() != tot))
# 표 대조: 표 1 v3b 행, 표 3b v3b 열
s = open(f"{OUT}/step60_summary_v3b.md", encoding="utf-8").read(); G = {"DS": ("DS", None), "ST 거절 출신": ("ST", "R"), "ST 환각 출신": ("ST", "H"), "ST 미분류 출신": ("ST", "U"), "ST 합": ("ST", None),
     "F 거절 출신": ("F", "R"), "F 환각 출신": ("F", "H"), "F 미분류 출신": ("F", "U"), "F 합": ("F", None)}
for l in s.split("## 1.")[1].split("## 2.")[0].splitlines():
    x = [y.strip() for y in l.strip("|").split("|")]
    if len(x) > 5 and x[1] == "v3b":
        if x[0] in G:
            g, o = G[x[0]]; d = C[(C["집단"] == g) & ((C["출신"] == o) if o else True)]; e = [int((d["주 판정_v3b"] == k).sum()) for k in ["인코딩됨", "인코딩 안 됨", "판정 불가"]]
        else:
            e = [int((Nn["일관성 판정_v3b"] == k).sum()) for k in ["인코딩됨", "인코딩 안 됨", "판정 불가"]]
        bad["표 1"] += [int(x[3 + i].split()[0].replace(",", "")) for i in range(3)] != e
O = {"거절": "R", "환각": "H", "미분류": "U", "합": None}; D = C[~C["제목 중복"]]
for l in s.split("### 3b.")[1].split("### 3c.")[0].splitlines():
    x = [y.strip() for y in l.strip("|").split("|")]
    if len(x) == 6 and x[1] in O and x[0] != "재분류 라벨":
        o = O[x[1]]; d = D[(D["재분류 라벨_v3b"] == x[0]) & ((D["출신"] == o) if o else True)]
        bad["표 3b"] += x[5] != f"{len(d):,} / {d['정답 아티스트'].map(V.anorm).nunique()}" and x[5].split(" / ")[0] != f"{len(d):,}"
res = {"교차 확인 불일치": dict(bad), "라벨 분포 v3b": C["재분류 라벨_v3b"].value_counts().to_dict(), "가짜 제목 v3b": Nn["일관성 판정_v3b"].value_counts().to_dict(),
       "가짜 제목 최소응답 v3b": Nn["일관성 판정 최소응답_v3b"].value_counts().to_dict()}
json.dump(res, open(f"{OUT}/v3/score_checks_v3b.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))
