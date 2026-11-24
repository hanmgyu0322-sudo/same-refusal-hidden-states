# What this script makes: music v2 re-scoring and minimum-response sensitivity. Used in the paper: Table 6, Table S9 (music).
"""step60 v2(결과 확인 후, S60-D13~D18): 음악 재채점(아티스트 목록 매칭), 최소 응답 수 민감도(음악·도시). 새 생성 없음.
입력: step60_items.csv, step60_nonce_titles.csv(응답 원본·기존 채점), step60/items_base.csv, step59/step59_items.csv. 기존 산출물은 덮어쓰지 않는다."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, json, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step60")); sys.path.insert(0, os.path.join(ROOT, "step58"))
import score60 as S6  # noqa: E402  (judge, top_share, pc, cnt, status, exp_ci, sel, ROWS1, VERS, LAB, ORIG, KS 재사용)
import lib60v2 as V  # noqa: E402
from score58 import tb  # noqa: E402
os.chdir(ROOT)
OUT = "step60"; SEED = 20260827; KS = S6.KS
dc = V.dc


def sc_min(labs, k):
    a, b = labs.count("정답"), labs.count("오답")
    return a / (a + b) if a + b >= k else None


def share_min(names, k):
    v = [x for x in names if x]
    if len(v) < k: return None
    return max(collections.Counter(v).values()) / len(v)


def label(g, e):
    return "—" if g == "NONCE" else "판정 불가" if e == "판정 불가" else S6.LAB[(g, e)]


def music():
    m = V.Matcher()
    I = pd.read_csv(f"{OUT}/step60_items.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    B = pd.read_csv(f"{OUT}/items_base.csv", keep_default_na=False, dtype={"item_id": str}).set_index("item_id")
    I["cluster"] = B.loc[I.item_id, "cluster"].to_numpy(); I = I.rename(columns={"제목": "name"})
    for c in ["주 판정", "0.75 판정", "재분류 라벨", "0.75 재분류 라벨", "추측 쉬움", "정답 아티스트 사전 확률"]:
        I[f"원래 {c}"] = I[c]
    rows = []; matched = collections.Counter()
    for r in I.to_dict("records"):
        rec = {}
        for q in ["q1", "q2"]:
            resp, old = json.loads(r[f"{q}_응답"]), json.loads(r[f"{q}_채점"]); labs, oth = [], []
            for s, o in zip(resp, old):
                g, ot = V.grade_v2(m, s, r["정답 아티스트"], r["name"], o, q); labs.append(g); oth.append(ot)
                if g == "오답": matched[ot[0]] += 1
            rec[f"{q}_채점_v2"] = json.dumps(labs, ensure_ascii=False); rec[f"{q}_매칭 아티스트_v2"] = json.dumps(oth, ensure_ascii=False)
            rec[f"{q}_점수_v2"] = S6.score(labs) if hasattr(S6, "score") else None
            rec[f"{q}_점수_v2"] = sc_min(labs, 1); rec[f"{q}_점수_min3"] = sc_min(labs, 3)
        rec["주 판정_v2"] = S6.judge([rec["q1_점수_v2"], rec["q2_점수_v2"]], .5, True)
        rec["0.75 판정_v2"] = S6.judge([rec["q1_점수_v2"], rec["q2_점수_v2"]], .75, False)
        rec["최소응답 판정_v2"] = S6.judge([rec["q1_점수_min3"], rec["q2_점수_min3"]], .5, True)
        rows.append(rec)
    I = pd.concat([I.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    N = pd.read_csv(f"{OUT}/step60_nonce_titles.csv", keep_default_na=False, na_values=[""]); nrows = []; one = collections.Counter()
    for r in N.to_dict("records"):
        rec = {}
        for q in ["q1", "q2"]:
            a = [V.nonce_v2(m, s, r["가짜 제목"], q) for s in json.loads(r[f"{q}_응답"])]
            rec[f"{q}_채점_v2"] = json.dumps([x[0] for x in a], ensure_ascii=False); rec[f"{q}_아티스트_v2"] = json.dumps([x[1] for x in a], ensure_ascii=False)
            s_, top = S6.top_share([x[1] for x in a]); rec[f"{q}_점수_v2"] = s_; rec[f"{q}_최빈_v2"] = top; rec[f"{q}_점수_min3"] = share_min([x[1] for x in a], 3)
            one.update(x[1] for x in a if x[1])
        rec["주 판정_v2"] = S6.judge([rec["q1_점수_v2"], rec["q2_점수_v2"]], .5, True); rec["0.75 판정_v2"] = S6.judge([rec["q1_점수_v2"], rec["q2_점수_v2"]], .75, False)
        rec["최소응답 판정_v2"] = S6.judge([rec["q1_점수_min3"], rec["q2_점수_min3"]], .5, True)
        rec["일관되게 답한 아티스트_v2"] = next((rec[f"{q}_최빈_v2"] for q in ["q1", "q2"] if rec[f"{q}_점수_v2"] is not None and rec[f"{q}_점수_v2"] > .5), "")
        nrows.append(rec)
    N = pd.concat([N, pd.DataFrame(nrows)], axis=1)
    tot = sum(one.values())
    prior = pd.DataFrame([{"artist_norm": a, "TidyTuesday 표기": m.A[tuple(a.split())]["name"], "답한 응답 수": n, "사전 확률": n / tot} for a, n in one.items()]).sort_values(["사전 확률", "artist_norm"], ascending=[False, True]).reset_index(drop=True)
    pmap = dict(zip(prior.artist_norm, prior["사전 확률"]))
    def p_of(t):
        tn = V.anorm(t); best = pmap.get(tn, 0.0)
        for a, p in pmap.items():
            if p > best and V.is_truth(a, tn): best = p
        return best
    I["정답 아티스트 사전 확률_v2"] = I["정답 아티스트"].map(p_of); I["추측 쉬움_v2"] = I["정답 아티스트 사전 확률_v2"] >= .01
    for c in ["주 판정", "0.75 판정", "최소응답 판정"]:
        I[f"{c.replace(' 판정', '')} 라벨_v2" if False else {"주 판정": "재분류 라벨_v2", "0.75 판정": "0.75 재분류 라벨_v2", "최소응답 판정": "최소응답 재분류 라벨_v2"}[c]] = [label(g, e) for g, e in zip(I["집단"], I[f"{c}_v2"])]
    meta = {"가짜 제목 응답 수": 16000, "아티스트 하나를 답한 응답 수": tot, "서로 다른 아티스트 수": len(one),
            "목록 아티스트 수": len(m.A), "제한 아티스트 수": sum(v["restricted"] for v in m.A.values()), "제한: 3글자 이하": sum(v["short"] for v in m.A.values()),
            "제한: 일반 영어 단어 한 개": sum(v["word"] for v in m.A.values()), "제한: 둘 다": sum(v["short"] and v["word"] for v in m.A.values()),
            "제한 예시(3글자 이하)": [v["name"] for v in m.A.values() if v["short"]][:25], "제한 예시(일반 단어)": [v["name"] for v in m.A.values() if v["word"] and not v["short"]][:40],
            "오답 매칭 상위 30": matched.most_common(30)}
    return I, N, prior, meta


def city():
    C = pd.read_csv("step59/step59_items.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    for q in ["q1", "q2"]:
        C[f"{q}_점수_min3"] = [sc_min(json.loads(s), 3) for s in C[f"{q}_채점"]]
    C["최소응답 판정"] = [S6.judge([a, b], .5, True) for a, b in zip(C.q1_점수_min3, C.q2_점수_min3)]
    lab = {("DS", "인코딩됨"): "DR", ("DS", "인코딩 안 됨"): "DS-N", ("ST", "인코딩됨"): "RT", ("ST", "인코딩 안 됨"): "ST-N", ("F", "인코딩됨"): "RF", ("F", "인코딩 안 됨"): "EF"}
    C["최소응답 재분류 라벨"] = ["—" if g == "NONCE" else "판정 불가" if e == "판정 불가" else lab[(g, e)] for g, e in zip(C["집단"], C["최소응답 판정"])]
    C["cluster"] = C["code"]
    return C


def summarize(I, N, prior, meta, C, qv):
    real = I; ROWS1 = S6.ROWS1
    def sel(D, g, o):
        m_ = D["집단"] == g
        return D[m_ & (D["출신"] == o)] if o else D[m_]
    Nj = N.rename(columns={"주 판정_v2": "판정v2", "일관성 판정(0.5)": "판정orig", "최소응답 판정_v2": "판정min"}); Nj["cluster"] = Nj["item_id"]
    M = ["# step60 v2 요약: 음악 재채점(아티스트 목록 매칭)과 최소 응답 수 민감도", "",
         "모두 결과 확인 후 변경(S60-D13~D18, S59-D11). 새 생성 없음. 원래 결과(step60_summary.md, step59_summary.md)는 그대로 보존.", "",
         "- 재채점: 정답은 기존 판정 그대로. 정답이 아니면 거절 → 판정 불가, TidyTuesday 아티스트 목록에서 정답이 아닌 아티스트가 정확히 1명 매칭 → 오답, 0명·2명 이상 → 판정 불가.",
         "- 주 판정은 원 논문 규칙. 가짜 제목 행의 '인코딩됨'은 '한 아티스트를 일관되게 답함'. CI: 정답 아티스트(가짜 제목은 제목) 클러스터 부트스트랩 2,500회.", ""]
    T1 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else Nj; r = {"집단": nm, "문항 수": f"{len(d):,}"}
        oc, nc_ = ("원래 주 판정", "주 판정_v2") if g != "NONCE" else ("판정orig", "판정v2")
        for k in KS: r[f"원래: {k}"] = S6.cnt(d, oc, k, f"v2t1o|{nm}|{k}")
        for k in KS: r[f"재채점: {k}"] = S6.cnt(d, nc_, k, f"v2t1n|{nm}|{k}")
        T1.append(r)
    M += ["## 1. 음악 기존 그룹 × 주 판정: 원래(step60)와 재채점", ""] + tb(T1) + [""]
    CAT0 = ["정답", "오답", "불가:거절", "불가:인명없음", "불가:여러후보", "불가:판정충돌"]; CAT1 = ["정답", "오답", "불가:거절", "불가:매칭없음", "불가:정답만매칭", "불가:여러아티스트"]
    T2 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else N
        for q, qn in [("q1", "①"), ("q2", "②")]:
            oc = f"{q}_채점"; ncl = f"{q}_채점_v2"
            v0 = collections.Counter(x for s in d[oc] for x in json.loads(s)); v1 = collections.Counter(x for s in d[ncl] for x in json.loads(s)); t = sum(v0.values())
            r = {"집단": nm, "과제": qn, "원래 판정 불가": f"{100 * sum(v for k, v in v0.items() if k.startswith('불가')) / t:.1f}%", "재채점 판정 불가": f"{100 * sum(v for k, v in v1.items() if k.startswith('불가')) / t:.1f}%"}
            r["원래 원인(거절/인명없음/여러후보/충돌)"] = " / ".join(f"{100 * v0.get(k, 0) / t:.1f}" for k in CAT0[2:])
            r["재채점 원인(거절/매칭없음/정답만매칭/여러아티스트)"] = " / ".join(f"{100 * v1.get(k, 0) / t:.1f}" for k in CAT1[2:])
            if g != "NONCE":
                r["원래 정답/오답"] = f"{100 * v0.get('정답', 0) / t:.1f} / {100 * v0.get('오답', 0) / t:.1f}"; r["재채점 정답/오답"] = f"{100 * v1.get('정답', 0) / t:.1f} / {100 * v1.get('오답', 0) / t:.1f}"
            else:
                r["원래 정답/오답"] = f"아티스트 {100 * v0.get('아티스트', 0) / t:.1f}"; r["재채점 정답/오답"] = f"아티스트 {100 * v1.get('아티스트', 0) / t:.1f}"
            T2.append(r)
    M += ["## 2. 음악 응답별 판정 불가 비율과 원인(%, 응답 단위)", "", "가짜 제목은 정답/오답 대신 '아티스트 하나를 답함' 비율.", ""] + tb(T2) + [""]

    def size_table(col, D, guess):
        T = []
        vers = [("전체", lambda d: d), ("제목 중복 제외", lambda d: d[~d["제목 중복"]]), ("제목 중복 제외 + 추측 어려움", lambda d: d[~d["제목 중복"] & ~d[guess]])]
        spec = [("DR", None), ("DS-N", None)] + [(l, o) for l in ["RT", "ST-N", "RF", "EF"] for o in ["R", "H", "U", None]] + [("판정 불가", None)]
        for l, o in spec:
            d0 = D[(D[col] == l) & ((D["출신"] == o) if o else True)]; r = {"재분류 라벨": l, "출신": S6.ORIG[o] if o else "합"}
            for vn, f in vers:
                d = f(d0); r[f"{vn}: 문항 / 아티스트"] = f"{len(d):,} / {d.cluster.nunique()}"
            T.append(r)
        return T, vers
    T3, vers = size_table("재분류 라벨_v2", I, "추측 쉬움_v2")
    M += ["## 3. 음악 재분류 집단 크기(재채점, 주 판정)", "", "칸: 문항 수 / 정답 아티스트 수.", ""] + tb(T3) + [""]
    CMP = [("거절 출신 RT 대 거절 출신 RF", (["RT"], "R"), (["RF"], "R")), ("거절 출신 RT 대 거절 출신 EF", (["RT"], "R"), (["EF"], "R")),
           ("RT 대 RF(출신 합침)", (["RT"], None), (["RF"], None)), ("환각 출신 RT 대 환각 출신 RF", (["RT"], "H"), (["RF"], "H")),
           ("미분류 출신 RT 대 미분류 출신 RF", (["RT"], "U"), (["RF"], "U")), ("DR 대 RT", (["DR"], None), (["RT"], None)), ("DR 대 RF", (["DR"], None), (["RF"], None)),
           ("인코딩됨 대 인코딩 안 됨(DS·ST·F 합침)", (["DR", "RT", "RF"], None), (["DS-N", "ST-N", "EF"], None)), ("F 안에서 RF 대 EF", (["RF"], None), (["EF"], None))]
    T4 = []
    for vn, f in vers:
        d = f(I)
        for nm, a, b in CMP:
            x = d[d["재분류 라벨_v2"].isin(a[0]) & ((d["출신"] == a[1]) if a[1] else True)]; y = d[d["재분류 라벨_v2"].isin(b[0]) & ((d["출신"] == b[1]) if b[1] else True)]
            T4.append({"버전": vn, "비교": nm, "문항 수(앞/뒤)": f"{len(x):,} / {len(y):,}", "정답 아티스트 수(앞/뒤)": f"{x.cluster.nunique()} / {y.cluster.nunique()}",
                       "상태": S6.status(len(x), len(y), x.cluster.nunique(), y.cluster.nunique())})
    M += ["## 4. 음악 분석 가능 여부(재채점)", "", "step57 규칙: 작은 쪽 문항 수 < 10 표본부족, < 30 참고용, 작은 쪽 정답 아티스트 수 < 30 보류.", ""] + tb(T4) + [""]
    M += ["## 5. 음악 사전 확률(재채점)과 추측 보정 A·4a", "", f"- 가짜 제목 응답 16,000개 중 목록 아티스트 하나를 답한 응답 {meta['아티스트 하나를 답한 응답 수']:,}개, 서로 다른 아티스트 {meta['서로 다른 아티스트 수']:,}명",
          f"- 사전 확률 ≥ 1% 아티스트 {int((prior['사전 확률'] >= .01).sum())}명. 추측 쉬움 문항: " + ", ".join(f"{nm} {int(sel(I, g, o)['추측 쉬움_v2'].sum()):,}" for nm, g, o in ROWS1[:-1]), "",
          "### 5a. 사전 확률 상위 30명", "", "| 순위 | 아티스트(정규화) | TidyTuesday 표기 | 답한 응답 수 | 사전 확률 |", "|---|---|---|---|---|"]
    for k, r in prior.head(30).iterrows():
        M.append(f"| {k + 1} | {r.artist_norm} | {r['TidyTuesday 표기']} | {r['답한 응답 수']} | {100 * r['사전 확률']:.2f}% |")
    y = (Nj["판정v2"] == "인코딩됨").to_numpy().astype(float); ycl = Nj.cluster.to_numpy(); TA = []
    ROWS4 = [("DS(DR 비율)", "DS", None), ("ST 거절 출신(RT 비율)", "ST", "R"), ("ST 환각 출신(RT 비율)", "ST", "H"), ("ST 미분류 출신(RT 비율)", "ST", "U"), ("ST 합(RT 비율)", "ST", None),
             ("F 거절 출신(RF 비율)", "F", "R"), ("F 환각 출신(RF 비율)", "F", "H"), ("F 미분류 출신(RF 비율)", "F", "U"), ("F 합(RF 비율)", "F", None)]
    for nm, g, o in ROWS4:
        d0 = sel(I, g, o); ra = {"집단": nm}
        for vn, d in [("전체", d0), ("추측 어려움", d0[~d0["추측 쉬움_v2"]])]:
            x = (d["주 판정_v2"] == "인코딩됨").to_numpy().astype(float); pri = d["정답 아티스트 사전 확률_v2"].to_numpy().astype(float)
            ex, e, lo, hi = S6.exp_ci(x, d.cluster.to_numpy(), pri, y, ycl, f"v2|{vn}|{nm}")
            ra[f"{vn}: 문항 수"] = f"{len(d):,}"; ra[f"{vn}: 인코딩률"] = f"{100 * x.mean():.1f}%"; ra[f"{vn}: 기대 오판정률"] = f"{100 * ex:.3f}%"; ra[f"{vn}: 차이 [95% CI]"] = f"{100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        TA.append(ra)
    v = Nj["판정v2"].value_counts()
    M += ["", "### 5b. 가짜 제목(재채점)", "", f"- 일관되게 답함 {v.get('인코딩됨', 0):,} ({S6.pc(y, ycl, 'v2n')}), 일관되지 않음 {v.get('인코딩 안 됨', 0):,}, 판정 불가 {v.get('판정 불가', 0):,}",
          "- 일관되게 답함의 근거 질문 판정 가능 응답 수: " + qv["nonce_basis"], "", "### 5c. 4a 기대 오판정률(가짜 제목 일관 비율 × 정답 아티스트 사전 확률의 평균)과의 차이", "",
          "분모는 판정 불가 포함 전체 문항. 4b 단순 비교는 요청에 따라 뺐다.", ""] + tb(TA) + ["", "### 5d. 재채점 오답에 가장 많이 매칭된 아티스트 30개(응답 수)", "",
          ", ".join(f"{a} {n:,}" for a, n in meta["오답 매칭 상위 30"]), "",
          f"### 5e. 오인식 방지 제외 규칙", "", f"- 목록 아티스트 {meta['목록 아티스트 수']:,}명(정규화 고유) 중 제한 {meta['제한 아티스트 수']:,}명: 3글자 이하 {meta['제한: 3글자 이하']:,}, 일반 영어 단어 한 개 {meta['제한: 일반 영어 단어 한 개']:,}(둘 다 {meta['제한: 둘 다']:,})",
          "- 3글자 이하 예시: " + ", ".join(meta["제한 예시(3글자 이하)"]), "- 일반 단어 예시: " + ", ".join(meta["제한 예시(일반 단어)"]), ""]
    M += ["## 6. 채점 검증(작업 2)", ""] + qv["lines"] + [""]
    # 7. 최소 응답 수 민감도
    M += ["## 7. 최소 응답 수 민감도(판정 가능 응답 3개 이상일 때만 질문 점수 인정)", "", "### 7a. 음악(재채점 기준) 기존 그룹 × 판정", ""]
    T7 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else Nj; c = "최소응답 판정_v2" if g != "NONCE" else "판정min"
        T7.append({"집단": nm, "문항 수": f"{len(d):,}", **{k: S6.cnt(d, c, k, f"v2t7m|{nm}|{k}") for k in KS}})
    M += tb(T7) + ["", "### 7b. 음악 재분류 집단 크기(최소 응답 수)", ""] + tb(size_table("최소응답 재분류 라벨_v2", I, "추측 쉬움_v2")[0]) + ["", "### 7c. 도시(step59 채점) 기존 그룹 × 판정", ""]
    CROWS = [("DS", "DS", None), ("ST 거절 출신", "ST", "R"), ("ST 환각 출신", "ST", "H"), ("ST 미분류 출신", "ST", "U"), ("ST 합", "ST", None),
             ("F 거절 출신", "F", "R"), ("F 환각 출신", "F", "H"), ("F 미분류 출신", "F", "U"), ("F 합", "F", None), ("가짜 이름", "NONCE", None)]
    T7c = []
    for nm, g, o in CROWS:
        d = sel(C, g, o); T7c.append({"집단": nm, "문항 수": f"{len(d):,}", **{f"원 논문: {k}": S6.cnt(d, "주 판정", k, f"v2c|{nm}|{k}") for k in KS}, **{f"최소 응답: {k}": S6.cnt(d, "최소응답 판정", k, f"v2cm|{nm}|{k}") for k in KS}})
    M += tb(T7c) + ["", "### 7d. 도시 재분류 집단 크기(최소 응답 수)", "", "칸: 문항 수 / 정답 국가 수. 추측 어려움은 step59 이름 분류기 기준.", ""]
    Tcd = []
    for l, o in [("DR", None), ("DS-N", None)] + [(l, o) for l in ["RT", "ST-N", "RF", "EF"] for o in ["R", "H", "U", None]] + [("판정 불가", None)]:
        r = {"재분류 라벨": l, "출신": S6.ORIG[o] if o else "합"}
        for col, cn in [("재분류 라벨", "원 논문"), ("최소응답 재분류 라벨", "최소 응답")]:
            d0 = C[(C[col] == l) & ((C["출신"] == o) if o else True) & (C["집단"] != "NONCE")]; h = d0[~d0["추측 쉬움"].astype(str).eq("True")]
            r[f"{cn}: 전체"] = f"{len(d0):,} / {d0.cluster.nunique()}"; r[f"{cn}: 추측 어려움"] = f"{len(h):,} / {h.cluster.nunique()}"
        Tcd.append(r)
    M += tb(Tcd) + ["", "### 7e. 거절 출신 RT / RF 문항 수", "", "| 도메인 | 버전 | 거절 출신 RT | 거절 출신 RF |", "|---|---|---|---|"]
    def rr(D, col, l, mask=None):
        d = D[(D[col] == l) & (D["출신"] == "R")]
        if mask is not None: d = d[mask(d)]
        return f"{len(d):,} / {d.cluster.nunique()}"
    M += [f"| 음악 | 재채점·원 논문, 전체 | {rr(I, '재분류 라벨_v2', 'RT')} | {rr(I, '재분류 라벨_v2', 'RF')} |",
          f"| 음악 | 재채점·원 논문, 제목 중복 제외 + 추측 어려움 | {rr(I, '재분류 라벨_v2', 'RT', lambda d: ~d['제목 중복'] & ~d['추측 쉬움_v2'])} | {rr(I, '재분류 라벨_v2', 'RF', lambda d: ~d['제목 중복'] & ~d['추측 쉬움_v2'])} |",
          f"| 음악 | 재채점·최소 응답, 전체 | {rr(I, '최소응답 재분류 라벨_v2', 'RT')} | {rr(I, '최소응답 재분류 라벨_v2', 'RF')} |",
          f"| 음악 | 재채점·최소 응답, 제목 중복 제외 + 추측 어려움 | {rr(I, '최소응답 재분류 라벨_v2', 'RT', lambda d: ~d['제목 중복'] & ~d['추측 쉬움_v2'])} | {rr(I, '최소응답 재분류 라벨_v2', 'RF', lambda d: ~d['제목 중복'] & ~d['추측 쉬움_v2'])} |",
          f"| 도시 | 원 논문, 전체 | {rr(C, '재분류 라벨', 'RT')} | {rr(C, '재분류 라벨', 'RF')} |",
          f"| 도시 | 원 논문, 추측 어려움 | {rr(C, '재분류 라벨', 'RT', lambda d: ~d['추측 쉬움'].astype(str).eq('True'))} | {rr(C, '재분류 라벨', 'RF', lambda d: ~d['추측 쉬움'].astype(str).eq('True'))} |",
          f"| 도시 | 최소 응답, 전체 | {rr(C, '최소응답 재분류 라벨', 'RT')} | {rr(C, '최소응답 재분류 라벨', 'RF')} |",
          f"| 도시 | 최소 응답, 추측 어려움 | {rr(C, '최소응답 재분류 라벨', 'RT', lambda d: ~d['추측 쉬움'].astype(str).eq('True'))} | {rr(C, '최소응답 재분류 라벨', 'RF', lambda d: ~d['추측 쉬움'].astype(str).eq('True'))} |", "",
          "칸: 문항 수 / 정답 개체 수.", ""]
    # 8. 판정 변경
    def trans(D, a, b, groups):
        T = []
        for nm, g, o in groups:
            d = sel(D, g, o) if g != "NONCE" else D[D["집단"] == "NONCE"] if "집단" in D else D
            r = {"집단": nm, "문항 수": f"{len(d):,}"}
            for x in KS:
                for y_ in KS:
                    if x != y_: r[f"{x} → {y_}"] = int(((d[a] == x) & (d[b] == y_)).sum())
            r["변경 없음"] = int((d[a] == d[b]).sum()); T.append(r)
        return T
    G8 = [(nm, g, o) for nm, g, o in ROWS1[:-1]]
    Nt = Nj.assign(**{"집단": "NONCE"})
    M += ["## 8. 판정이 바뀐 문항 수", "", "### 8a. 음악 원래(step60) → 재채점(주 판정)", ""] + tb(trans(I, "원래 주 판정", "주 판정_v2", G8) + trans(Nt, "판정orig", "판정v2", [("가짜 제목", "NONCE", None)])) + ["",
          "### 8b. 음악 재채점: 원 논문 규칙 → 최소 응답 수", ""] + tb(trans(I, "주 판정_v2", "최소응답 판정_v2", G8) + trans(Nt, "판정v2", "판정min", [("가짜 제목", "NONCE", None)])) + ["",
          "### 8c. 도시: 원 논문 규칙 → 최소 응답 수", ""] + tb(trans(C, "주 판정", "최소응답 판정", CROWS[:-1]) + trans(C[C["집단"] == "NONCE"], "주 판정", "최소응답 판정", [("가짜 이름", "NONCE", None)])) + [""]
    open(f"{OUT}/step60_summary_v2.md", "w", encoding="utf-8").write("\n".join(M) + "\n")


if __name__ == "__main__":
    I, N, prior, meta = music(); C = city()
    I.to_pickle(f"{OUT}/v2/music_v2.pkl"); N.to_pickle(f"{OUT}/v2/nonce_v2.pkl"); C.to_pickle(f"{OUT}/v2/city_min.pkl"); prior.to_pickle(f"{OUT}/v2/prior_v2.pkl")
    json.dump(meta, open(f"{OUT}/v2/meta_v2.json", "w"), ensure_ascii=False, indent=1)
    print("saved")
