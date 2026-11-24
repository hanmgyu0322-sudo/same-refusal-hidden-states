# What this script makes: writes v2 music outputs used by v3. Used in the paper: Table 6 (music).
"""v2 산출물 쓰기와 교차 확인. 입력: rescore60v2.py의 pickle, qwen_check.csv. 기존 산출물은 덮어쓰지 않는다."""
import collections, json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "step60"))
import rescore60v2 as RS  # noqa: E402  (chdir ROOT)
OUT = "step60"


def qwen_lines():
    p = f"{OUT}/v2/qwen_check.csv"
    if not os.path.exists(p):
        return {"lines": ["Qwen 채점 결과 없음."], "agree": None}
    X = pd.read_csv(p, keep_default_na=False)
    L = [f"- 표본: 재채점 응답 중 정답·오답·판정 불가 각 100개(seed 20260827, ①② 합친 응답 단위). 채점 모델 Qwen/Qwen2.5-7B-Instruct(fp16, greedy). 파싱 실패 {int((X.qwen == '파싱 실패').sum())}개.",
         f"- 3범주 일치율(CORRECT = 정답, INCORRECT = 오답, PARTIALLY·OTHER = 판정 불가): **{100 * (X.v2_3 == X.qwen_3).mean():.1f}%** ({int((X.v2_3 == X.qwen_3).sum())}/300)", ""]
    for c in ["정답", "오답", "판정 불가"]:
        d = X[X.v2_3 == c]; L.append(f"- 새 채점 '{c}' 100개 중 Qwen 일치 {int((d.qwen_3 == c).sum())}")
    L += ["", "혼동표(행: 새 채점, 열: Qwen 라벨)", "", "| 새 채점 | CORRECT | INCORRECT | PARTIALLY | OTHER | 파싱 실패 |", "|---|---|---|---|---|---|"]
    for c in ["정답", "오답", "판정 불가"]:
        v = X[X.v2_3 == c].qwen.value_counts(); L.append(f"| {c} | " + " | ".join(str(int(v.get(k, 0))) for k in ["CORRECT", "INCORRECT", "PARTIALLY", "OTHER", "파싱 실패"]) + " |")
    L += ["", "새 채점 판정 불가 100개의 세부 원인 × Qwen", "", "| 세부 원인 | 개수 | CORRECT | INCORRECT | PARTIALLY | OTHER |", "|---|---|---|---|---|---|"]
    for c, d in X[X.v2_3 == "판정 불가"].groupby("v2"):
        v = d.qwen.value_counts(); L.append(f"| {c} | {len(d)} | " + " | ".join(str(int(v.get(k, 0))) for k in ["CORRECT", "INCORRECT", "PARTIALLY", "OTHER"]) + " |")
    L += ["", "과제별 일치율: " + ", ".join(f"{'①' if q == 'q1' else '②'} {100 * (d.v2_3 == d.qwen_3).mean():.1f}% (n={len(d)})" for q, d in X.groupby("q")), "",
          "불일치 예시 20개(seed 20260827 무작위, 응답 원문 최대 300자)", ""]
    D = X[X.v2_3 != X.qwen_3]
    for r in D.sample(min(20, len(D)), random_state=RS.SEED).to_dict("records"):
        L.append(f"- [{r['q'].replace('q1', '①').replace('q2', '②')}] '{r['title']}' (정답 {r['truth']}) 새 채점 **{r['v2']}** / Qwen **{r['qwen']}**: {r['resp'].strip().replace(chr(10), ' ')[:300]!r}")
    return {"lines": L, "agree": float((X.v2_3 == X.qwen_3).mean())}


if __name__ == "__main__":
    I = pd.read_pickle(f"{OUT}/v2/music_v2.pkl"); N = pd.read_pickle(f"{OUT}/v2/nonce_v2.pkl"); C = pd.read_pickle(f"{OUT}/v2/city_min.pkl"); prior = pd.read_pickle(f"{OUT}/v2/prior_v2.pkl")
    meta = json.load(open(f"{OUT}/v2/meta_v2.json"))
    basis = collections.Counter()
    for r in N[N["주 판정_v2"] == "인코딩됨"].to_dict("records"):
        basis[min(sum(1 for x in json.loads(r[f"{q}_아티스트_v2"]) if x) for q in ["q1", "q2"] if r[f"{q}_점수_v2"] is not None and not pd.isna(r[f"{q}_점수_v2"]) and r[f"{q}_점수_v2"] > .5)] += 1
    qv = qwen_lines(); qv["nonce_basis"] = ", ".join(f"{k}개 {v:,}" for k, v in sorted(basis.items()))
    RS.summarize(I, N, prior, meta, C, qv)
    keep = ["item_id", "집단", "그룹", "출신", "name", "정답 아티스트", "genre", "subgenre", "popularity", "제목 중복", "p_correct", "q1_응답", "q1_채점", "q1_채점_v2", "q1_매칭 아티스트_v2", "q1_점수", "q1_점수_v2", "q1_점수_min3",
            "q2_응답", "q2_채점", "q2_채점_v2", "q2_매칭 아티스트_v2", "q2_점수", "q2_점수_v2", "q2_점수_min3", "원래 주 판정", "주 판정_v2", "0.75 판정_v2", "최소응답 판정_v2",
            "오답 보기", "오답 출처", "4지선다 선택", "4지선다 판정", "원래 추측 쉬움", "정답 아티스트 사전 확률_v2", "추측 쉬움_v2", "원래 재분류 라벨", "재분류 라벨_v2", "0.75 재분류 라벨_v2", "최소응답 재분류 라벨_v2"]
    I[keep].rename(columns={"name": "제목"}).to_csv(f"{OUT}/step60_items_v2.csv", index=False, encoding="utf-8-sig")
    I[["item_id", "재분류 라벨_v2", "추측 쉬움_v2", "제목 중복", "최소응답 재분류 라벨_v2"]].to_csv(f"{OUT}/step60_labels_encoding_v2.csv", index=False, encoding="utf-8-sig")
    N[["item_id", "가짜 제목", "genre", "q1_응답", "q1_채점_v2", "q1_아티스트_v2", "q1_점수_v2", "q1_점수_min3", "q2_응답", "q2_채점_v2", "q2_아티스트_v2", "q2_점수_v2", "q2_점수_min3",
       "일관성 판정(0.5)", "주 판정_v2", "0.75 판정_v2", "최소응답 판정_v2", "일관되게 답한 아티스트_v2"]].rename(columns={"일관성 판정(0.5)": "원래 일관성 판정", "주 판정_v2": "일관성 판정_v2", "0.75 판정_v2": "일관성 판정 0.75_v2", "최소응답 판정_v2": "일관성 판정 최소응답_v2"}).to_csv(
        f"{OUT}/step60_nonce_titles_v2.csv", index=False, encoding="utf-8-sig")
    prior.to_csv(f"{OUT}/step60_artist_prior_v2.csv", index=False, encoding="utf-8-sig")
    C[["item_id", "집단", "출신", "code", "q1_점수_min3", "q2_점수_min3", "주 판정", "최소응답 판정", "재분류 라벨", "최소응답 재분류 라벨", "추측 쉬움"]].to_csv("step59/step59_minresp_v2.csv", index=False, encoding="utf-8-sig")
    # 교차 확인: 저장 파일에서 독립 재계산
    V = pd.read_csv(f"{OUT}/step60_items_v2.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    O = pd.read_csv(f"{OUT}/step60_items.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    bad = collections.Counter()
    for r, o in zip(V.to_dict("records"), O.to_dict("records")):
        assert r["item_id"] == o["item_id"]
        ss, sm = [], []
        for q in ["q1", "q2"]:
            l = json.loads(r[f"{q}_채점_v2"]); ol = json.loads(o[f"{q}_채점"])
            bad["정답 보존 불일치"] += sum((a == "정답") != (b == "정답") for a, b in zip(l, ol))
            a, b = l.count("정답"), l.count("오답"); s = a / (a + b) if a + b else None; s3 = s if a + b >= 3 else None
            for v_, col in [(s, f"{q}_점수_v2"), (s3, f"{q}_점수_min3")]:
                bad["점수"] += (v_ is None) != pd.isna(r[col]) or (v_ is not None and abs(float(r[col]) - v_) > 1e-9)
            ss.append(s); sm.append(s3)
            bad["오답인데 매칭 1명 아님"] += sum((g == "오답") != (len(m) == 1) for g, m in zip(l, json.loads(r[f"{q}_매칭 아티스트_v2"])) if g != "정답" and not g.startswith("불가:여러"))
        for sc, col, lc in [(ss, "주 판정_v2", "재분류 라벨_v2"), (sm, "최소응답 판정_v2", "최소응답 재분류 라벨_v2")]:
            s = [x for x in sc if x is not None]; j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); bad["판정"] += j != r[col]
            e = "판정 불가" if j == "판정 불가" else {"DS": ("DR", "DS-N"), "ST": ("RT", "ST-N"), "F": ("RF", "EF")}[r["집단"]][j != "인코딩됨"]; bad["라벨"] += e != r[lc]
        bad["원래 판정 보존"] += r["원래 주 판정"] != o["주 판정"]
    Nn = pd.read_csv(f"{OUT}/step60_nonce_titles_v2.csv", keep_default_na=False, na_values=[""])
    for r in Nn.to_dict("records"):
        sc, sm = [], []
        for q in ["q1", "q2"]:
            a = [x for x in json.loads(r[f"{q}_아티스트_v2"]) if x]; s = max(collections.Counter(a).values()) / len(a) if a else None; sc.append(s); sm.append(s if len(a) >= 3 else None)
        for s_, col in [(sc, "일관성 판정_v2"), (sm, "일관성 판정 최소응답_v2")]:
            s = [x for x in s_ if x is not None]; j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); bad["가짜 제목 판정"] += j != r[col]
    P = pd.read_csv(f"{OUT}/step60_artist_prior_v2.csv", keep_default_na=False)
    cnt1 = collections.Counter(x for q in ["q1", "q2"] for s in Nn[f"{q}_아티스트_v2"] for x in json.loads(s) if x)
    bad["사전 확률 분모"] = int(P["답한 응답 수"].sum() != sum(cnt1.values())); bad["사전 확률 개별"] = int(sum(cnt1[a] != n for a, n in zip(P.artist_norm, P["답한 응답 수"])))
    Cm = pd.read_csv("step59/step59_minresp_v2.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""]); C59 = pd.read_csv("step59/step59_items.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    for r, o in zip(Cm.to_dict("records"), C59.to_dict("records")):
        sm = []
        for q in ["q1", "q2"]:
            l = json.loads(o[f"{q}_채점"]); a, b = l.count("정답"), l.count("오답"); sm.append(a / (a + b) if a + b >= 3 else None)
        s = [x for x in sm if x is not None]; j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); bad["도시 최소응답 판정"] += j != r["최소응답 판정"]
        bad["도시 주 판정 보존"] += r["주 판정"] != o["주 판정"]
    res = {"교차 확인 불일치": dict(bad), "음악 v2 판정 분포": {str(k): int(v) for k, v in V.groupby(["집단", "출신", "주 판정_v2"]).size().items()},
           "음악 v2 라벨×출신×제목중복×추측쉬움": {str(k): int(v) for k, v in V.groupby(["재분류 라벨_v2", "출신", "제목 중복", "추측 쉬움_v2"]).size().items()},
           "음악 최소응답 판정": {str(k): int(v) for k, v in V.groupby(["집단", "출신", "최소응답 판정_v2"]).size().items()},
           "도시 최소응답 판정": {str(k): int(v) for k, v in Cm.groupby(["집단", "출신", "최소응답 판정"]).size().items()},
           "가짜 제목 v2": Nn["일관성 판정_v2"].value_counts().to_dict(), "가짜 제목 최소응답": Nn["일관성 판정 최소응답_v2"].value_counts().to_dict(), "qwen 일치율": qv["agree"]}
    json.dump(res, open(f"{OUT}/v2/score_checks_v2.json", "w"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps({k: v for k, v in res.items() if k in ("교차 확인 불일치", "가짜 제목 v2", "가짜 제목 최소응답", "qwen 일치율")}, ensure_ascii=False))
