# What this script makes: final music scoring (v3b) and labels (step60_items_v3b.csv). Used in the paper: Table 6, Figure 4, Tables S8-S9 (music).
"""step60 v3b(S60-D19, 결과 확인 후): v3 Qwen 라벨·추출 이름을 그대로 쓰고, 오답은 'INCORRECT + 이름 있음 + 이름 ≠ 정답'만. Qwen 재실행 없음.
v1·v2·v3·v3b를 나란히 집계하고 v3b를 음악 최종 채점으로 동결. 기존 산출물은 덮어쓰지 않는다."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, hashlib, json, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step60")); sys.path.insert(0, os.path.join(ROOT, "step58"))
import score60 as S6  # noqa: E402
import lib60v2 as V  # noqa: E402
import rescore60v3 as R3  # noqa: E402  (score_l, share_l, label, sel, CMP, ROWS1)
from score58 import tb  # noqa: E402
os.chdir(ROOT)
OUT = "step60"; V3 = "step60/v3"; SEED = 20260827; KS = S6.KS
VERS4 = ["v1", "v2", "v3", "v3b"]


def pnorm(s):
    """공연자 이름 정규화: lib60v2.anorm, 그 결과가 비면(비라틴 문자 등) 원문 공백 정리·소문자(S60-D19)."""
    s = str(s or "").strip(); a = V.anorm(s)
    return a if a else " ".join(s.casefold().split())


def same_artist(p, t):
    a, b = pnorm(p), pnorm(t)
    return bool(a) and bool(b) and (a == b or V.is_truth(a, b))


def v3b_label(qwen, performer, truth, nonce):
    if qwen == "INCORRECT":
        if not str(performer or "").strip(): return "불가:LLM이름없음"
        if not nonce and same_artist(performer, truth): return "불가:LLM정답이름"
        return "오답:LLM"
    return R3.LMAP.get(qwen, "불가:파싱실패")


def build():
    T = pd.read_pickle(f"{V3}/targets_scored.pkl"); T["nonce"] = T.nonce.astype(str) == "True"
    T["v3b"] = [v3b_label(q, p, t, n) for q, p, t, n in zip(T.qwen, T.performer, T.truth, T.nonce)]
    T["performer_key"] = [pnorm(p) for p in T.performer]
    key = {(r["item_id"], r["q"], int(r["k"])): r for r in T.to_dict("records")}
    I = pd.read_pickle(f"{V3}/music_v3.pkl"); N = pd.read_pickle(f"{V3}/nonce_v3.pkl")
    # v1 최소 응답(원래 채점 그대로, 이번에 계산)
    rows = []
    for r in I.to_dict("records"):
        rec = {}
        for q in ["q1", "q2"]:
            l1 = json.loads(r[f"{q}_채점"]); rec[f"{q}_점수_min3_v1"] = R3.score_l(l1, 3)
            l2 = json.loads(r[f"{q}_채점_v2"]); l3 = []
            for k, g in enumerate(l2):
                t = key.get((r["item_id"], q, k)); l3.append(t["v3b"] if t is not None else g)
            rec[f"{q}_채점_v3b"] = json.dumps(l3, ensure_ascii=False); rec[f"{q}_점수_v3b"] = R3.score_l(l3); rec[f"{q}_점수_min3_v3b"] = R3.score_l(l3, 3)
        rec["최소응답 판정_v1"] = S6.judge([rec["q1_점수_min3_v1"], rec["q2_점수_min3_v1"]], .5, True)
        rec["주 판정_v3b"] = S6.judge([rec["q1_점수_v3b"], rec["q2_점수_v3b"]], .5, True); rec["최소응답 판정_v3b"] = S6.judge([rec["q1_점수_min3_v3b"], rec["q2_점수_min3_v3b"]], .5, True)
        rows.append(rec)
    I = pd.concat([I.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    nrows = []; one = collections.Counter()
    for r in N.to_dict("records"):
        rec = {}
        for q in ["q1", "q2"]:
            a1 = json.loads(r[f"{q}_아티스트"]); rec[f"{q}_점수_min3_v1"] = R3.share_l(a1, 3)
            l2 = json.loads(r[f"{q}_채점_v2"]); a2 = json.loads(r[f"{q}_아티스트_v2"]); l3, a3 = [], []
            for k, (g, a) in enumerate(zip(l2, a2)):
                t = key.get((r["item_id"], q, k))
                if t is not None:
                    l3.append(t["v3b"]); a3.append(t["performer_key"] if t["v3b"] == "오답:LLM" else None)
                else:
                    l3.append(g); a3.append(a)
            rec[f"{q}_채점_v3b"] = json.dumps(l3, ensure_ascii=False); rec[f"{q}_아티스트_v3b"] = json.dumps(a3, ensure_ascii=False)
            s_, top = S6.top_share(a3); rec[f"{q}_점수_v3b"] = s_; rec[f"{q}_최빈_v3b"] = top; rec[f"{q}_점수_min3_v3b"] = R3.share_l(a3, 3)
            one.update(x for x in a3 if x)
        rec["최소응답 판정_v1"] = S6.judge([rec["q1_점수_min3_v1"], rec["q2_점수_min3_v1"]], .5, True)
        rec["주 판정_v3b"] = S6.judge([rec["q1_점수_v3b"], rec["q2_점수_v3b"]], .5, True); rec["최소응답 판정_v3b"] = S6.judge([rec["q1_점수_min3_v3b"], rec["q2_점수_min3_v3b"]], .5, True)
        rec["일관되게 답한 아티스트_v3b"] = next((rec[f"{q}_최빈_v3b"] for q in ["q1", "q2"] if rec[f"{q}_점수_v3b"] is not None and rec[f"{q}_점수_v3b"] > .5), "")
        nrows.append(rec)
    N = pd.concat([N.reset_index(drop=True), pd.DataFrame(nrows)], axis=1)
    tot = sum(one.values())
    prior = pd.DataFrame([{"artist_norm": a, "답한 응답 수": n, "사전 확률": n / tot} for a, n in one.items()]).sort_values(["사전 확률", "artist_norm"], ascending=[False, True]).reset_index(drop=True)
    pmap = dict(zip(prior.artist_norm, prior["사전 확률"]))
    def p_of(t):
        tn = pnorm(t); best = pmap.get(tn, 0.0)
        for a, p in pmap.items():
            if p > best and V.is_truth(a, tn): best = p
        return best
    I["정답 아티스트 사전 확률_v3b"] = I["정답 아티스트"].map(p_of); I["추측 쉬움_v3b"] = I["정답 아티스트 사전 확률_v3b"] >= .01
    for v in ["v1"]:
        I[f"주 판정_{v}"] = I["원래 주 판정"]; I[f"재분류 라벨_{v}"] = I["원래 재분류 라벨"]; I[f"추측 쉬움_{v}"] = I["원래 추측 쉬움"].astype(str).eq("True")
        I[f"정답 아티스트 사전 확률_{v}"] = I["원래 정답 아티스트 사전 확률"].astype(float)
    for v in ["v1", "v3b"]:
        I[f"최소응답 재분류 라벨_{v}"] = [R3.label(g, e) for g, e in zip(I["집단"], I[f"최소응답 판정_{v}"])]
    I["재분류 라벨_v3b"] = [R3.label(g, e) for g, e in zip(I["집단"], I["주 판정_v3b"])]
    N["주 판정_v1"] = N["일관성 판정(0.5)"]
    meta = {"사전 확률 분모": tot, "서로 다른 아티스트": len(one)}
    return I, N, T, prior, meta


def sel(D, g, o):
    m = D["집단"] == g
    return D[m & (D["출신"] == o)] if o else D[m]


def vset(v):
    g = f"추측 쉬움_{v}"
    return [("전체", lambda d: d), ("제목 중복 제외", lambda d: d[~d["제목 중복"]]), ("제목 중복 제외 + 추측 어려움", lambda d, g=g: d[~d["제목 중복"] & ~d[g].astype(bool)])]


def summarize(I, N, T, prior, meta):
    Nj = N.copy(); Nj["cluster"] = Nj["item_id"]; ROWS1 = S6.ROWS1
    M = ["# step60 v3b 요약: 음악 최종 채점(v1·v2·v3·v3b 비교)", "",
         "v3b는 결과 확인 후 변경(S60-D19). Qwen 재실행 없음(v3 라벨·추출 이름 사용). v1(step60_summary.md)·v2·v3 산출물은 그대로 보존.", "",
         "- v1: 인명 후보 추출 채점(step60 원래). v2: TidyTuesday 아티스트 목록 매칭. v3: v2 '매칭 없음'에 Qwen INCORRECT → 오답. v3b: Qwen INCORRECT이면서 추출 이름이 있고 정답과 다를 때만 오답.",
         "- 정답 판정은 모든 버전에서 k_check_v2. 주 판정은 원 논문 규칙. 가짜 제목 '인코딩됨' = '일관되게 답함'. CI: 정답 아티스트(가짜 제목은 제목) 클러스터 부트스트랩 2,500회.",
         "- v1 최소 응답 3개 결과는 v1 채점으로 이번에 계산했다(이전 보고에 없던 값).", ""]
    # 0
    M += ["## 0. v3 대상 응답의 v3b 재분류", "", "| 집단 | 과제 | 대상 | INCORRECT: 이름 있음·정답 아님(→ 오답) | INCORRECT: 이름 없음 | INCORRECT: 이름 = 정답 | CORRECT | PARTIALLY | OTHER |", "|---|---|---|---|---|---|---|---|---|"]
    for s in ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U", "NONCE", None]:
        for q, qn in ([("q1", "①"), ("q2", "②")] if s else [(None, "")]):
            d = T if s is None else T[(T["sub"] == s) & (T.q == q)]; v = d.v3b.value_counts()
            M.append(f"| {s or '합계'} | {qn} | {len(d):,} | " + " | ".join(f"{int(v.get(k, 0)):,}" for k in ["오답:LLM", "불가:LLM이름없음", "불가:LLM정답이름", "불가:LLM정답", "불가:LLM부분", "불가:LLM기타"]) + " |")
    nonlat = int(sum(1 for p in T.performer if str(p).strip() and not V.anorm(p)))
    M += ["", f"- 추출 이름이 있으나 lib60v2.anorm으로 비는(비라틴 문자 등) 이름 {nonlat}개는 원문 소문자로 비교했다(S60-D19).", ""]
    # 1
    T1 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else Nj
        for v in VERS4:
            T1.append({"집단": nm, "버전": v, "문항 수": f"{len(d):,}", **{k: S6.cnt(d, f"주 판정_{v}", k, f"b1|{v}|{nm}|{k}") for k in KS}})
    M += ["## 1. 기존 그룹 × 주 판정(v1·v2·v3·v3b)", ""] + tb(T1) + [""]
    # 2
    T2 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else N
        for q, qn in [("q1", "①"), ("q2", "②")]:
            r = {"집단": nm, "과제": qn}
            for v, col in [("v1", f"{q}_채점"), ("v2", f"{q}_채점_v2"), ("v3", f"{q}_채점_v3"), ("v3b", f"{q}_채점_v3b")]:
                c = collections.Counter(x for s in d[col] for x in json.loads(s)); t = sum(c.values())
                r[f"{v} 판정 불가"] = f"{100 * sum(n for k, n in c.items() if k.startswith('불가')) / t:.1f}%"
            T2.append(r)
    M += ["## 2. 응답별 판정 불가 비율(①②, 응답 단위)", ""] + tb(T2) + [""]
    # 3
    spec = [("DR", None), ("DS-N", None)] + [(l, o) for l in ["RT", "ST-N", "RF", "EF"] for o in ["R", "H", "U", None]] + [("판정 불가", None)]
    M += ["## 3. 재분류 집단 크기(문항 / 정답 아티스트, 주 판정)", ""]
    for vi, vn in enumerate(["전체", "제목 중복 제외", "제목 중복 제외 + 추측 어려움"]):
        T3 = []
        for l, o in spec:
            r = {"재분류 라벨": l, "출신": S6.ORIG[o] if o else "합"}
            for v in VERS4:
                d = vset(v)[vi][1](I); d = d[(d[f"재분류 라벨_{v}"] == l) & ((d["출신"] == o) if o else True)]; r[v] = f"{len(d):,} / {d.cluster.nunique()}"
            T3.append(r)
        M += [f"### 3{'abc'[vi]}. {vn}", ""] + tb(T3) + [""]
    # 4
    T4 = []
    for vi, vn in enumerate(["전체", "제목 중복 제외", "제목 중복 제외 + 추측 어려움"]):
        for nm, a, b in R3.CMP:
            r = {"집합": vn, "비교": nm}
            for v in VERS4:
                d = vset(v)[vi][1](I); col = f"재분류 라벨_{v}"
                x = d[d[col].isin(a[0]) & ((d["출신"] == a[1]) if a[1] else True)]; y = d[d[col].isin(b[0]) & ((d["출신"] == b[1]) if b[1] else True)]
                r[v] = f"{len(x):,}/{len(y):,} ({x.cluster.nunique()}/{y.cluster.nunique()}) {S6.status(len(x), len(y), x.cluster.nunique(), y.cluster.nunique())}"
            T4.append(r)
    M += ["## 4. 분석 가능 여부(step60 지시서 3절 9개 비교)", "", "칸: 문항 수 앞/뒤 (정답 아티스트 수 앞/뒤) 상태. step57 규칙: 작은 쪽 문항 수 < 10 표본부족, < 30 참고용, 작은 쪽 정답 아티스트 수 < 30 보류.", ""] + tb(T4) + [""]
    # 5
    T5 = []
    for nm, g, o in ROWS1:
        d = sel(I, g, o) if g != "NONCE" else Nj
        for v in VERS4:
            T5.append({"집단": nm, "버전": v, "문항 수": f"{len(d):,}", **{k: S6.cnt(d, f"최소응답 판정_{v}", k, f"b5|{v}|{nm}|{k}") for k in KS}})
    M += ["## 5. 최소 응답 3개 민감도", "", "### 5a. 기존 그룹 × 판정", ""] + tb(T5) + ["", "### 5b. 거절 출신 RT / RF / EF(문항 / 정답 아티스트)", "",
          "| 판정 | 집합 | 버전 | 거절 출신 RT | 거절 출신 RF | 거절 출신 EF |", "|---|---|---|---|---|---|"]
    for jn, pre in [("원 논문", "재분류 라벨"), ("최소 응답 3개", "최소응답 재분류 라벨")]:
        for vi, vn in enumerate(["전체", "제목 중복 제외", "제목 중복 제외 + 추측 어려움"]):
            for v in VERS4:
                d = vset(v)[vi][1](I); col = f"{pre}_{v}"
                c = [d[(d[col] == l) & (d["출신"] == "R")] for l in ["RT", "RF", "EF"]]
                M.append(f"| {jn} | {vn} | {v} | " + " | ".join(f"{len(x):,} / {x.cluster.nunique()}" for x in c) + " |")
    M += ["", "### 5c. 재분류 집단 크기(최소 응답 3개, 제목 중복 제외)", ""]
    T5c = []
    for l, o in spec:
        r = {"재분류 라벨": l, "출신": S6.ORIG[o] if o else "합"}
        for v in VERS4:
            d = I[~I["제목 중복"]]; d = d[(d[f"최소응답 재분류 라벨_{v}"] == l) & ((d["출신"] == o) if o else True)]; r[v] = f"{len(d):,} / {d.cluster.nunique()}"
        T5c.append(r)
    M += tb(T5c) + [""]
    # 6
    def nb(sc, ac):
        c = collections.Counter()
        for r in N.to_dict("records"):
            ks = [sum(1 for x in json.loads(r[f"{q}_{ac}"]) if x) for q in ["q1", "q2"] if r[f"{q}_{sc}"] is not None and not pd.isna(r[f"{q}_{sc}"]) and r[f"{q}_{sc}"] > .5]
            if ks: c[min(ks)] += 1
        return ", ".join(f"{k}개 {v}" for k, v in sorted(c.items()))
    M += ["## 6. 가짜 제목 '일관되게 답함'", "", "| 버전 | 판정 | 일관되게 답함 | 일관되지 않음 | 판정 불가 |", "|---|---|---|---|---|"]
    for v in VERS4:
        for jn, c in [("원 논문", f"주 판정_{v}"), ("최소 응답 3개", f"최소응답 판정_{v}")]:
            x = N[c].value_counts(); M.append(f"| {v} | {jn} | {x.get('인코딩됨', 0):,} ({S6.pc((N[c] == '인코딩됨').to_numpy(), Nj.cluster.to_numpy(), f'b6|{v}|{jn}')}) | {x.get('인코딩 안 됨', 0):,} | {x.get('판정 불가', 0):,} |")
    M += ["", "원 논문 규칙 '일관되게 답함'의 근거 질문 판정 가능 응답 수:", "",
          f"- v1: {nb('점수', '아티스트')}", f"- v2: {nb('점수_v2', '아티스트_v2')}", f"- v3: {nb('점수_v3', '아티스트_v3')}", f"- v3b: {nb('점수_v3b', '아티스트_v3b')}", ""]
    # 7
    M += ["## 7. 사전 확률과 추측 보정", "", f"- v3b 사전 확률 분모: 가짜 제목 응답 중 아티스트 하나를 답한 응답(v2 목록 매칭 + 이름 있는 Qwen INCORRECT) {meta['사전 확률 분모']:,}개, 서로 다른 아티스트 {meta['서로 다른 아티스트']:,}명",
          "- 사전 확률 ≥ 1% 아티스트 수와 추측 쉬움 문항 수: " + "; ".join(f"{v} {int(I[f'추측 쉬움_{v}'].astype(bool).sum()):,}문항" for v in VERS4) + f" (v3b ≥ 1% 아티스트 {int((prior['사전 확률'] >= .01).sum())}명)", "",
          "### 7a. v3b 사전 확률 상위 30명", "", "| 순위 | 아티스트(정규화) | 답한 응답 수 | 사전 확률 |", "|---|---|---|---|"]
    for k, r in prior.head(30).iterrows():
        M.append(f"| {k + 1} | {r.artist_norm} | {r['답한 응답 수']} | {100 * r['사전 확률']:.2f}% |")
    ROWS4 = [("DS(DR 비율)", "DS", None), ("ST 거절 출신(RT 비율)", "ST", "R"), ("ST 환각 출신(RT 비율)", "ST", "H"), ("ST 미분류 출신(RT 비율)", "ST", "U"), ("ST 합(RT 비율)", "ST", None),
             ("F 거절 출신(RF 비율)", "F", "R"), ("F 환각 출신(RF 비율)", "F", "H"), ("F 미분류 출신(RF 비율)", "F", "U"), ("F 합(RF 비율)", "F", None)]
    TA = []; ycl = Nj.cluster.to_numpy()
    for nm, g, o in ROWS4:
        d = sel(I, g, o); r = {"집단": nm, "문항 수": f"{len(d):,}"}
        for v in VERS4:
            x = (d[f"주 판정_{v}"] == "인코딩됨").to_numpy().astype(float); pri = d[f"정답 아티스트 사전 확률_{v}"].to_numpy().astype(float); y = (Nj[f"주 판정_{v}"] == "인코딩됨").to_numpy().astype(float)
            ex, e, lo, hi = S6.exp_ci(x, d.cluster.to_numpy(), pri, y, ycl, f"b7|{v}|{nm}")
            r[v] = f"{100 * x.mean():.1f}% − {100 * ex:.3f}% = {100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        TA.append(r)
    M += ["", "### 7b. 4a: 인코딩률 − 기대 오판정률(가짜 제목 일관 비율 × 정답 아티스트 사전 확률 평균), 전체 문항", "", "추측 쉬움 문항이 0개인 버전은 '추측 어려움' 결과가 전체와 같다.", ""] + tb(TA) + [""]
    # 8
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
    M += ["## 8. 판정이 바뀐 문항 수(v3 → v3b)", "", "### 8a. 주 판정", ""] + tb(trans(I, "주 판정_v3", "주 판정_v3b", G8) + trans(N, "주 판정_v3", "주 판정_v3b", [("가짜 제목", "", None)], True)) + ["",
          "### 8b. 최소 응답 3개", ""] + tb(trans(I, "최소응답 판정_v3", "최소응답 판정_v3b", G8) + trans(N, "최소응답 판정_v3", "최소응답 판정_v3b", [("가짜 제목", "", None)], True)) + ["",
          "### 8c. 재분류 라벨(주 판정) v3 → v3b 전이", "", "| v3 라벨 | v3b 라벨 | 문항 수 |", "|---|---|---|"]
    for (a, b), n in I.groupby(["재분류 라벨_v3", "재분류 라벨_v3b"]).size().items():
        if a != b: M.append(f"| {a} | {b} | {n:,} |")
    M += [""]
    open(f"{OUT}/step60_summary_v3b.md", "w", encoding="utf-8").write("\n".join(M) + "\n")


if __name__ == "__main__":
    I, N, T, prior, meta = build(); summarize(I, N, T, prior, meta)
    keep = ["item_id", "집단", "그룹", "출신", "name", "정답 아티스트", "genre", "popularity", "제목 중복", "p_correct", "q1_응답", "q1_채점_v3b", "q1_점수_v3b", "q1_점수_min3_v3b", "q2_응답", "q2_채점_v3b", "q2_점수_v3b", "q2_점수_min3_v3b",
            "주 판정_v1", "주 판정_v2", "주 판정_v3", "주 판정_v3b", "최소응답 판정_v3b", "4지선다 판정", "정답 아티스트 사전 확률_v3b", "추측 쉬움_v3b", "재분류 라벨_v1", "재분류 라벨_v2", "재분류 라벨_v3", "재분류 라벨_v3b", "최소응답 재분류 라벨_v3b"]
    I[keep].rename(columns={"name": "제목"}).to_csv(f"{OUT}/step60_items_v3b.csv", index=False, encoding="utf-8-sig")
    I[["item_id", "재분류 라벨_v3b", "추측 쉬움_v3b", "제목 중복", "최소응답 재분류 라벨_v3b"]].to_csv(f"{OUT}/step60_labels_encoding_v3b.csv", index=False, encoding="utf-8-sig")
    N[["item_id", "가짜 제목", "genre", "q1_응답", "q1_채점_v3b", "q1_아티스트_v3b", "q1_점수_v3b", "q1_점수_min3_v3b", "q2_응답", "q2_채점_v3b", "q2_아티스트_v3b", "q2_점수_v3b", "q2_점수_min3_v3b",
       "주 판정_v3b", "최소응답 판정_v3b", "일관되게 답한 아티스트_v3b"]].rename(columns={"주 판정_v3b": "일관성 판정_v3b", "최소응답 판정_v3b": "일관성 판정 최소응답_v3b"}).to_csv(f"{OUT}/step60_nonce_titles_v3b.csv", index=False, encoding="utf-8-sig")
    prior.to_csv(f"{OUT}/step60_artist_prior_v3b.csv", index=False, encoding="utf-8-sig")
    T[["item_id", "sub", "q", "k", "title", "truth", "v2", "qwen", "performer", "performer_key", "v3", "v3b"]].to_csv(f"{OUT}/step60_qwen_v3b.csv", index=False, encoding="utf-8-sig")
    I.to_pickle(f"{V3}/music_v3b.pkl"); N.to_pickle(f"{V3}/nonce_v3b.pkl")
    print("saved", T.v3b.value_counts().to_dict())
