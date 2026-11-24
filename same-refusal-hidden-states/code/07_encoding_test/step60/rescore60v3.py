# What this script makes: music v3 scoring with the Qwen labels. Used in the paper: Table 6 (music).
"""step60 v3(S60-D18, 결과 확인 후): v2 '매칭 없음' 응답에 Qwen 채점을 적용해 점수·판정·라벨·사전 확률·4a를 다시 계산하고 v2와 나란히 보고.
입력: v2 pickle(music_v2/nonce_v2/prior_v2), v3/targets.csv, v3/qwen_raw.jsonl. 기존 산출물은 덮어쓰지 않는다."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, json, re, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step60")); sys.path.insert(0, os.path.join(ROOT, "step58"))
import score60 as S6  # noqa: E402
import lib60v2 as V  # noqa: E402
from score58 import tb  # noqa: E402
os.chdir(ROOT)
OUT = "step60"; V3 = "step60/v3"; SEED = 20260827; KS = S6.KS
LMAP = {"INCORRECT": "오답:LLM", "CORRECT": "불가:LLM정답", "PARTIALLY": "불가:LLM부분", "OTHER": "불가:LLM기타"}


def parse(o):
    m = re.search(r"\{.*?\}", o, re.S)
    if m:
        try:
            d = json.loads(m.group(0)); lab = str(d.get("label", "")).strip().upper(); per = str(d.get("performer", "") or "").strip()
            if lab in LMAP:
                return lab, per, "json"
        except Exception:
            pass
    for L in ["INCORRECT", "CORRECT", "PARTIALLY", "OTHER"]:
        if re.search(rf"\b{L}\b", o.upper()):
            return L, "", "단어"
    return "파싱 실패", "", "실패"


def score_l(labs, k=1):
    a = sum(x == "정답" for x in labs); b = sum(x.startswith("오답") for x in labs)
    return a / (a + b) if a + b >= k else None


def share_l(names, k=1):
    v = [x for x in names if x]
    if len(v) < k: return None
    return max(collections.Counter(v).values()) / len(v)


def label(g, e):
    return "—" if g == "NONCE" else "판정 불가" if e == "판정 불가" else S6.LAB[(g, e)]


def build():
    T = pd.read_csv(f"{V3}/targets.csv", keep_default_na=False, dtype={"item_id": str})
    raw = {json.loads(l)["pkey"]: json.loads(l)["out"] for l in open(f"{V3}/qwen_raw.jsonl", encoding="utf-8")}
    assert set(T.pkey) <= set(raw), f"미채점 {len(set(T.pkey) - set(raw))}"
    P = [parse(raw[k]) for k in T.pkey]; T["qwen_raw"] = [raw[k] for k in T.pkey]
    T["qwen"] = [p[0] for p in P]; T["performer"] = [p[1] for p in P]; T["파싱"] = [p[2] for p in P]
    T["performer_norm"] = [V.anorm(p) if p else "" for p in T.performer]
    T["v3"] = [LMAP.get(l, "불가:파싱실패") for l in T.qwen]
    key = {(r["item_id"], r["q"], int(r["k"])): r for r in T.to_dict("records")}
    I = pd.read_pickle(f"{OUT}/v2/music_v2.pkl"); N = pd.read_pickle(f"{OUT}/v2/nonce_v2.pkl")
    rows = []
    for r in I.to_dict("records"):
        rec = {}
        for q in ["q1", "q2"]:
            l2 = json.loads(r[f"{q}_채점_v2"]); l3 = []; per = []
            for k, g in enumerate(l2):
                t = key.get((r["item_id"], q, k))
                if t is not None:
                    assert g == t["v2"]; l3.append(t["v3"]); per.append(t["performer"])
                else:
                    l3.append(g); per.append("")
            rec[f"{q}_채점_v3"] = json.dumps(l3, ensure_ascii=False); rec[f"{q}_Qwen 공연자_v3"] = json.dumps(per, ensure_ascii=False)
            rec[f"{q}_점수_v3"] = score_l(l3); rec[f"{q}_점수_min3_v3"] = score_l(l3, 3)
        rec["주 판정_v3"] = S6.judge([rec["q1_점수_v3"], rec["q2_점수_v3"]], .5, True)
        rec["최소응답 판정_v3"] = S6.judge([rec["q1_점수_min3_v3"], rec["q2_점수_min3_v3"]], .5, True)
        rows.append(rec)
    I = pd.concat([I.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    nrows = []; one = collections.Counter()
    for r in N.to_dict("records"):
        rec = {}
        for q in ["q1", "q2"]:
            l2 = json.loads(r[f"{q}_채점_v2"]); a2 = json.loads(r[f"{q}_아티스트_v2"]); l3, a3 = [], []
            for k, (g, a) in enumerate(zip(l2, a2)):
                t = key.get((r["item_id"], q, k))
                if t is not None:
                    assert g == t["v2"]; l3.append(t["v3"])
                    a3.append((t["performer_norm"] or f"<이름 없음:{r['item_id']}:{q}:{k}>") if t["qwen"] == "INCORRECT" else None)
                else:
                    l3.append(g); a3.append(a)
            rec[f"{q}_채점_v3"] = json.dumps(l3, ensure_ascii=False); rec[f"{q}_아티스트_v3"] = json.dumps(a3, ensure_ascii=False)
            s_, top = S6.top_share(a3); rec[f"{q}_점수_v3"] = s_; rec[f"{q}_최빈_v3"] = top; rec[f"{q}_점수_min3_v3"] = share_l(a3, 3)
            one.update(x for x in a3 if x and not x.startswith("<이름 없음"))
        rec["주 판정_v3"] = S6.judge([rec["q1_점수_v3"], rec["q2_점수_v3"]], .5, True); rec["최소응답 판정_v3"] = S6.judge([rec["q1_점수_min3_v3"], rec["q2_점수_min3_v3"]], .5, True)
        rec["일관되게 답한 아티스트_v3"] = next((rec[f"{q}_최빈_v3"] for q in ["q1", "q2"] if rec[f"{q}_점수_v3"] is not None and rec[f"{q}_점수_v3"] > .5), "")
        nrows.append(rec)
    N = pd.concat([N.reset_index(drop=True), pd.DataFrame(nrows)], axis=1)
    unnamed = sum(1 for s in N.q1_아티스트_v3.tolist() + N.q2_아티스트_v3.tolist() for x in json.loads(s) if x and x.startswith("<이름 없음"))
    tot = sum(one.values()) + unnamed
    prior = pd.DataFrame([{"artist_norm": a, "답한 응답 수": n, "사전 확률": n / tot} for a, n in one.items()]).sort_values(["사전 확률", "artist_norm"], ascending=[False, True]).reset_index(drop=True)
    pmap = dict(zip(prior.artist_norm, prior["사전 확률"]))
    def p_of(t):
        tn = V.anorm(t); best = pmap.get(tn, 0.0)
        for a, p in pmap.items():
            if p > best and V.is_truth(a, tn): best = p
        return best
    I["정답 아티스트 사전 확률_v3"] = I["정답 아티스트"].map(p_of); I["추측 쉬움_v3"] = I["정답 아티스트 사전 확률_v3"] >= .01
    I["재분류 라벨_v3"] = [label(g, e) for g, e in zip(I["집단"], I["주 판정_v3"])]; I["최소응답 재분류 라벨_v3"] = [label(g, e) for g, e in zip(I["집단"], I["최소응답 판정_v3"])]
    meta = {"사전 확률 분모(아티스트 답 응답)": tot, "그중 이름 없는 INCORRECT": unnamed, "서로 다른 아티스트": len(one)}
    return I, N, T, prior, meta


def sel(D, g, o):
    m = D["집단"] == g
    return D[m & (D["출신"] == o)] if o else D[m]


ROWS1 = S6.ROWS1
CMP = [("거절 출신 RT 대 거절 출신 RF", (["RT"], "R"), (["RF"], "R")), ("거절 출신 RT 대 거절 출신 EF", (["RT"], "R"), (["EF"], "R")),
       ("RT 대 RF(출신 합침)", (["RT"], None), (["RF"], None)), ("환각 출신 RT 대 환각 출신 RF", (["RT"], "H"), (["RF"], "H")),
       ("미분류 출신 RT 대 미분류 출신 RF", (["RT"], "U"), (["RF"], "U")), ("DR 대 RT", (["DR"], None), (["RT"], None)), ("DR 대 RF", (["DR"], None), (["RF"], None)),
       ("인코딩됨 대 인코딩 안 됨(DS·ST·F 합침)", (["DR", "RT", "RF"], None), (["DS-N", "ST-N", "EF"], None)), ("F 안에서 RF 대 EF", (["RF"], None), (["EF"], None))]


def vers(guess):
    return [("전체", lambda d: d), ("제목 중복 제외", lambda d: d[~d["제목 중복"]]), ("제목 중복 제외 + 추측 어려움", lambda d: d[~d["제목 중복"] & ~d[guess]])]


def size_rows(D, cols):
    """cols: [(열 이름 접두, 라벨 열, 추측 열)]"""
    T = []
    spec = [("DR", None), ("DS-N", None)] + [(l, o) for l in ["RT", "ST-N", "RF", "EF"] for o in ["R", "H", "U", None]] + [("판정 불가", None)]
    for l, o in spec:
        r = {"재분류 라벨": l, "출신": S6.ORIG[o] if o else "합"}
        for pre, col, guess in cols:
            d0 = D[(D[col] == l) & ((D["출신"] == o) if o else True)]
            for vn, f in vers(guess):
                d = f(d0); r[f"{pre} {vn}"] = f"{len(d):,} / {d.cluster.nunique()}"
        T.append(r)
    return T


def summarize(I, N, T, prior, meta, X):
    Nj = N.copy(); Nj["cluster"] = Nj["item_id"]
    M = ["# step60 v3 요약: v2 '매칭 없음' 응답의 Qwen 재채점", "",
         "결과 확인 후 변경(S60-D18). 새 생성 없음. v1(step60_summary.md)·v2(step60_summary_v2.md) 결과는 그대로 보존. 프롬프트 원문은 step60_qwen_prompts_v3.md.", "",
         "- 대상: v2에서 정답이 아니고 거절이 아니며 다른 아티스트 매칭이 0명인 응답(불가:매칭없음, 불가:정답만매칭). 그 외 v2 채점은 그대로.",
         "- 적용(실행 전 고정): Qwen INCORRECT → 오답, CORRECT → 판정 불가(정답 판정은 k_check_v2만), PARTIALLY·OTHER → 판정 불가.",
         "- CI: 정답 아티스트(가짜 제목은 제목) 클러스터 부트스트랩 2,500회.", ""]
    # 0. 대상과 Qwen 라벨 분포
    M += ["## 0. 대상 응답과 Qwen 라벨", "", "| 집단 | 과제 | 대상 응답 | 그중 정답만매칭 | INCORRECT | CORRECT | PARTIALLY | OTHER | 파싱 실패 |", "|---|---|---|---|---|---|---|---|---|"]
    for s in ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U", "NONCE"]:
        for q, qn in [("q1", "①"), ("q2", "②")]:
            d = T[(T["sub"] == s) & (T.q == q)]; v = d.qwen.value_counts()
            M.append(f"| {s} | {qn} | {len(d):,} | {int((d.v2 == '불가:정답만매칭').sum())} | " + " | ".join(f"{int(v.get(k, 0)):,}" for k in ["INCORRECT", "CORRECT", "PARTIALLY", "OTHER", "파싱 실패"]) + " |")
    v = T.qwen.value_counts(); pv = T["파싱"].value_counts()
    M += [f"| 합계 | | {len(T):,} | {int((T.v2 == '불가:정답만매칭').sum())} | " + " | ".join(f"{int(v.get(k, 0)):,}" for k in ["INCORRECT", "CORRECT", "PARTIALLY", "OTHER", "파싱 실패"]) + " |", "",
          f"- 고유 프롬프트 {T.pkey.nunique():,}개를 채점(같은 프롬프트 {len(T) - T.pkey.nunique()}건은 같은 결과). 파싱: JSON {int(pv.get('json', 0)):,}, 라벨 단어 {int(pv.get('단어', 0)):,}, 실패 {int(pv.get('실패', 0)):,}.",
          f"- **Qwen CORRECT(판정 불가로 둠): {int((T.qwen == 'CORRECT').sum()):,}개**(실제 문항 {int(((T.qwen == 'CORRECT') & ~T.nonce.astype(str).eq('True')).sum()):,}). 그중 v2 정답만매칭 {int(((T.qwen == 'CORRECT') & (T.v2 == '불가:정답만매칭')).sum())}.",
          f"- INCORRECT인데 지목 공연자가 정답 아티스트와 같은(정규화 기준) 응답: {X['inc_truth']}개. INCORRECT인데 공연자 이름이 빈 응답: {int(((T.qwen == 'INCORRECT') & (T.performer == '')).sum()):,}개.", ""]
    T1 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else Nj; r = {"집단": nm, "문항 수": f"{len(d):,}"}
        for k in KS: r[f"v2: {k}"] = S6.cnt(d, "주 판정_v2", k, f"v3t1a|{nm}|{k}")
        for k in KS: r[f"v3: {k}"] = S6.cnt(d, "주 판정_v3", k, f"v3t1b|{nm}|{k}")
        T1.append(r)
    M += ["## 1. 음악 기존 그룹 × 주 판정: v2와 v3", "", "가짜 제목 행의 '인코딩됨'은 '일관되게 답함'.", ""] + tb(T1) + [""]
    T2 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else N
        for q, qn in [("q1", "①"), ("q2", "②")]:
            v2 = collections.Counter(x for s in d[f"{q}_채점_v2"] for x in json.loads(s)); v3 = collections.Counter(x for s in d[f"{q}_채점_v3"] for x in json.loads(s)); t = sum(v2.values())
            u2 = sum(n for k, n in v2.items() if k.startswith("불가")); u3 = sum(n for k, n in v3.items() if k.startswith("불가"))
            r = {"집단": nm, "과제": qn, "v2 판정 불가": f"{100 * u2 / t:.1f}%", "v3 판정 불가": f"{100 * u3 / t:.1f}%"}
            if g != "NONCE":
                r["v2 정답/오답"] = f"{100 * v2.get('정답', 0) / t:.1f} / {100 * v2.get('오답', 0) / t:.1f}"
                r["v3 정답/오답(목록)/오답(LLM)"] = f"{100 * v3.get('정답', 0) / t:.1f} / {100 * v3.get('오답', 0) / t:.1f} / {100 * v3.get('오답:LLM', 0) / t:.1f}"
            else:
                r["v2 정답/오답"] = f"아티스트 {100 * v2.get('아티스트', 0) / t:.1f}"; r["v3 정답/오답(목록)/오답(LLM)"] = f"아티스트 {100 * v3.get('아티스트', 0) / t:.1f} / LLM {100 * v3.get('오답:LLM', 0) / t:.1f}"
            r["v3 판정 불가 원인(거절/여러아티스트/LLM정답/LLM부분/LLM기타/파싱실패)"] = " / ".join(f"{100 * v3.get(k, 0) / t:.1f}" for k in ["불가:거절", "불가:여러아티스트", "불가:LLM정답", "불가:LLM부분", "불가:LLM기타", "불가:파싱실패"])
            T2.append(r)
    M += ["## 2. 응답별 판정 불가 비율(%, 응답 단위)", ""] + tb(T2) + [""]
    M += ["## 3. 재분류 집단 크기(문항 수 / 정답 아티스트 수, 주 판정)", "", "v2의 추측 어려움은 v2 사전 확률, v3는 v3 사전 확률 기준.", ""] + tb(size_rows(I, [("v2", "재분류 라벨_v2", "추측 쉬움_v2"), ("v3", "재분류 라벨_v3", "추측 쉬움_v3")])) + [""]
    T4 = []
    for vi, (vn, _) in enumerate(vers("x")):
        for nm, a, b in CMP:
            r = {"버전": vn, "비교": nm}
            for pre, col, guess in [("v2", "재분류 라벨_v2", "추측 쉬움_v2"), ("v3", "재분류 라벨_v3", "추측 쉬움_v3")]:
                d = vers(guess)[vi][1](I)
                x = d[d[col].isin(a[0]) & ((d["출신"] == a[1]) if a[1] else True)]; y = d[d[col].isin(b[0]) & ((d["출신"] == b[1]) if b[1] else True)]
                r[f"{pre} 문항(앞/뒤)"] = f"{len(x):,} / {len(y):,}"; r[f"{pre} 아티스트(앞/뒤)"] = f"{x.cluster.nunique()} / {y.cluster.nunique()}"
                r[f"{pre} 상태"] = S6.status(len(x), len(y), x.cluster.nunique(), y.cluster.nunique())
            T4.append(r)
    M += ["## 4. 분석 가능 여부(step60 지시서 3절 9개 비교)", "", "step57 규칙: 작은 쪽 문항 수 < 10 표본부족, < 30 참고용, 작은 쪽 정답 아티스트 수 < 30 보류.", ""] + tb(T4) + [""]
    T5 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else Nj; r = {"집단": nm, "문항 수": f"{len(d):,}"}
        for k in KS: r[f"v2: {k}"] = S6.cnt(d, "최소응답 판정_v2", k, f"v3t5a|{nm}|{k}")
        for k in KS: r[f"v3: {k}"] = S6.cnt(d, "최소응답 판정_v3", k, f"v3t5b|{nm}|{k}")
        T5.append(r)
    M += ["## 5. 최소 응답 3개 민감도", "", "### 5a. 기존 그룹 × 판정", ""] + tb(T5) + ["", "### 5b. 재분류 집단 크기(최소 응답 3개)", ""] + \
         tb(size_rows(I, [("v2", "최소응답 재분류 라벨_v2", "추측 쉬움_v2"), ("v3", "최소응답 재분류 라벨_v3", "추측 쉬움_v3")])) + ["", "### 5c. 거절 출신 RT / RF / EF (문항 수 / 정답 아티스트 수)", "",
         "| 판정 | 버전 | 집합 | 거절 출신 RT | 거절 출신 RF | 거절 출신 EF |", "|---|---|---|---|---|---|"]
    for jn, cv2, cv3 in [("원 논문", "재분류 라벨_v2", "재분류 라벨_v3"), ("최소 응답 3개", "최소응답 재분류 라벨_v2", "최소응답 재분류 라벨_v3")]:
        for pre, col, guess in [("v2", cv2, "추측 쉬움_v2"), ("v3", cv3, "추측 쉬움_v3")]:
            for vn, f in vers(guess):
                d = f(I); c = [d[(d[col] == l) & (d["출신"] == "R")] for l in ["RT", "RF", "EF"]]
                M.append(f"| {jn} | {pre} | {vn} | " + " | ".join(f"{len(x):,} / {x.cluster.nunique()}" for x in c) + " |")
    M += [""]
    def nb(col_s, rows_col):
        c = collections.Counter()
        for r in N.to_dict("records"):
            ks = [sum(1 for x in json.loads(r[f"{q}_{rows_col}"]) if x) for q in ["q1", "q2"] if r[f"{q}_{col_s}"] is not None and not pd.isna(r[f"{q}_{col_s}"]) and r[f"{q}_{col_s}"] > .5]
            if ks: c[min(ks)] += 1
        return ", ".join(f"{k}개 {v}" for k, v in sorted(c.items()))
    M += ["## 6. 가짜 제목 '일관되게 답함'", "", "| 버전 | 판정 | 일관되게 답함 | 일관되지 않음 | 판정 불가 |", "|---|---|---|---|---|"]
    for pre, a, b in [("v2", "주 판정_v2", "최소응답 판정_v2"), ("v3", "주 판정_v3", "최소응답 판정_v3")]:
        for jn, c in [("원 논문", a), ("최소 응답 3개", b)]:
            v = N[c].value_counts(); M.append(f"| {pre} | {jn} | {v.get('인코딩됨', 0):,} ({S6.pc((N[c] == '인코딩됨').to_numpy(), Nj.cluster.to_numpy(), f'v3n|{pre}|{jn}')}) | {v.get('인코딩 안 됨', 0):,} | {v.get('판정 불가', 0):,} |")
    M += ["", f"- 원 논문 규칙 '일관되게 답함'의 근거 질문 판정 가능 응답 수: v2 {nb('점수_v2', '아티스트_v2')} / v3 {nb('점수_v3', '아티스트_v3')}", ""]
    M += ["## 7. 사전 확률(v3)과 추측 보정", "", f"- 분모: 가짜 제목 응답 중 아티스트 하나를 답한 응답(v2 목록 매칭 + Qwen INCORRECT) {meta['사전 확률 분모(아티스트 답 응답)']:,}개(이름 없는 INCORRECT {meta['그중 이름 없는 INCORRECT']:,}개 포함), 서로 다른 아티스트 {meta['서로 다른 아티스트']:,}명",
          f"- 사전 확률 ≥ 1%: {int((prior['사전 확률'] >= .01).sum())}명. 추측 쉬움 문항(v3): " + ", ".join(f"{nm} {int(sel(I, g, o)['추측 쉬움_v3'].sum()):,}" for nm, g, o in ROWS1[:-1]) + f". (v2: 사전 확률 ≥ 1% 0명, 추측 쉬움 0개)", "",
          "### 7a. 사전 확률 상위 30명(v3)", "", "| 순위 | 아티스트(정규화) | 답한 응답 수 | 사전 확률 |", "|---|---|---|---|"]
    for k, r in prior.head(30).iterrows():
        M.append(f"| {k + 1} | {r.artist_norm} | {r['답한 응답 수']} | {100 * r['사전 확률']:.2f}% |")
    y2 = (Nj["주 판정_v2"] == "인코딩됨").to_numpy().astype(float); y3 = (Nj["주 판정_v3"] == "인코딩됨").to_numpy().astype(float); ycl = Nj.cluster.to_numpy(); TA = []
    ROWS4 = [("DS(DR 비율)", "DS", None), ("ST 거절 출신(RT 비율)", "ST", "R"), ("ST 환각 출신(RT 비율)", "ST", "H"), ("ST 미분류 출신(RT 비율)", "ST", "U"), ("ST 합(RT 비율)", "ST", None),
             ("F 거절 출신(RF 비율)", "F", "R"), ("F 환각 출신(RF 비율)", "F", "H"), ("F 미분류 출신(RF 비율)", "F", "U"), ("F 합(RF 비율)", "F", None)]
    for nm, g, o in ROWS4:
        d0 = sel(I, g, o); ra = {"집단": nm}
        for pre, jc, pc_, gc, y in [("v2", "주 판정_v2", "정답 아티스트 사전 확률_v2", "추측 쉬움_v2", y2), ("v3", "주 판정_v3", "정답 아티스트 사전 확률_v3", "추측 쉬움_v3", y3)]:
            for vn, d in [("전체", d0), ("추측 어려움", d0[~d0[gc]])]:
                x = (d[jc] == "인코딩됨").to_numpy().astype(float); pri = d[pc_].to_numpy().astype(float)
                ex, e, lo, hi = S6.exp_ci(x, d.cluster.to_numpy(), pri, y, ycl, f"v3|{pre}|{vn}|{nm}")
                ra[f"{pre} {vn}: n / 인코딩률 / 기대 오판정률"] = f"{len(d):,} / {100 * x.mean():.1f}% / {100 * ex:.3f}%"; ra[f"{pre} {vn}: 차이 [95% CI]"] = f"{100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        TA.append(ra)
    M += ["", "### 7b. 4a 기대 오판정률(가짜 제목 일관 비율 × 정답 아티스트 사전 확률의 평균)과의 차이", "", "분모는 판정 불가 포함 전체 문항.", ""] + tb(TA) + [""]
    def trans(D, a, b, groups, nonce=False):
        out = []
        for nm, g, o in groups:
            d = D if nonce else sel(D, g, o); r = {"집단": nm, "문항 수": f"{len(d):,}"}
            for x in KS:
                for y_ in KS:
                    if x != y_: r[f"{x} → {y_}"] = int(((d[a] == x) & (d[b] == y_)).sum())
            r["변경 없음"] = int((d[a] == d[b]).sum()); out.append(r)
        return out
    G8 = ROWS1[:-1]
    M += ["## 8. 판정이 바뀐 문항 수(v2 → v3)", "", "### 8a. 주 판정(원 논문 규칙)", ""] + tb(trans(I, "주 판정_v2", "주 판정_v3", G8) + trans(N, "주 판정_v2", "주 판정_v3", [("가짜 제목", "", None)], True)) + ["",
          "### 8b. 최소 응답 3개", ""] + tb(trans(I, "최소응답 판정_v2", "최소응답 판정_v3", G8) + trans(N, "최소응답 판정_v2", "최소응답 판정_v3", [("가짜 제목", "", None)], True)) + ["",
          "### 8c. 재분류 라벨(주 판정) v2 → v3 전이(실제 문항)", "", "| v2 라벨 | v3 라벨 | 문항 수 |", "|---|---|---|"]
    for (a, b), n in I.groupby(["재분류 라벨_v2", "재분류 라벨_v3"]).size().items():
        if a != b: M.append(f"| {a} | {b} | {n:,} |")
    M += [""]
    open(f"{OUT}/step60_summary_v3.md", "w", encoding="utf-8").write("\n".join(M) + "\n")


def review_tables(T):
    """검증용: Qwen INCORRECT 50개, OTHER 30개(seed 20260827), 원문 포함."""
    M = ["# step60 v3 검토용 표본(Qwen 재채점)", "", "무작위 표본(seed 20260827). 응답 원문은 줄바꿈을 공백으로 바꾸고 '|'는 '/'로 바꿨다(최대 400자).", ""]
    for lab, n in [("INCORRECT", 50), ("OTHER", 30)]:
        d = T[T.qwen == lab].sample(n, random_state=SEED)
        M += [f"## Qwen {lab} {n}개" + (" (오답으로 바뀜)" if lab == "INCORRECT" else " (판정 불가로 남음)"), "", "| # | 집단 | 과제 | 제목 | 정답 | Qwen 공연자 | 응답 원문 |", "|---|---|---|---|---|---|---|"]
        for k, r in enumerate(d.to_dict("records"), 1):
            t = r["resp"].strip().replace("\n", " ").replace("|", "/")[:400]
            M.append(f"| {k} | {r['sub']} | {'①' if r['q'] == 'q1' else '②'} | {r['title'][:50].replace('|', '/')} | {r['truth'] or '—'} | {r['performer'].replace('|', '/') or '—'} | {t} |")
        M.append("")
    open(f"{OUT}/step60_review_v3.md", "w", encoding="utf-8").write("\n".join(M) + "\n")


if __name__ == "__main__":
    I, N, T, prior, meta = build()
    tn = [V.anorm(t) for t in T.truth]
    X = {"inc_truth": int(sum(1 for q, p, t in zip(T.qwen, T.performer_norm, tn) if q == "INCORRECT" and p and t and V.is_truth(p, t)))}
    summarize(I, N, T, prior, meta, X); review_tables(T)
    I.to_pickle(f"{V3}/music_v3.pkl"); N.to_pickle(f"{V3}/nonce_v3.pkl"); T.to_pickle(f"{V3}/targets_scored.pkl"); prior.to_pickle(f"{V3}/prior_v3.pkl")
    json.dump({**meta, **X}, open(f"{V3}/meta_v3.json", "w"), ensure_ascii=False, indent=1)
    print("saved")
