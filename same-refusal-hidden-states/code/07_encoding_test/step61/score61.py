# What this script makes: scoring, verdicts, corrections and five-domain summary. Used in the paper: Table 6, Figure 4, Tables S8-S9.
"""step61 4·6절: 채점, 판정, 보정, 도메인별 집계(표 1~7), 5개 도메인 종합(표 8). 규칙은 지시서 4절과 deviation_log_step61.md.
사용: python3 step61/score61.py [check]  (check: 채점 점검 표만)"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, hashlib, json, re, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step61")); sys.path.insert(0, os.path.join(ROOT, "step60")); sys.path.insert(0, os.path.join(ROOT, "step58"))
import lib61 as L  # noqa: E402
import score60 as S6  # noqa: E402  (judge, top_share, pc, cnt, status, exp_ci, ORIG)
from rejudge58 import diff_ci  # noqa: E402
from score58 import tb  # noqa: E402
os.chdir(ROOT)
OUT = "step61"; SEED = L.SEED; KS = S6.KS; V, dc = L.V, L.dc
LAB = {("DS", "인코딩됨"): "DR", ("DS", "인코딩 안 됨"): "DS-N", ("ST", "인코딩됨"): "RT", ("ST", "인코딩 안 됨"): "ST-N", ("F", "인코딩됨"): "RF", ("F", "인코딩 안 됨"): "EF"}
QMAP = {"INCORRECT": "오답:LLM", "CORRECT": "불가:LLM정답", "PARTIALLY": "불가:LLM부분", "OTHER": "불가:LLM기타"}
SUBS = ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U", "NONCE"]
ROWS1 = [("DS", "DS", None), ("ST 거절 출신", "ST", "R"), ("ST 환각 출신", "ST", "H"), ("ST 미분류 출신", "ST", "U"), ("ST 합", "ST", None),
         ("F 거절 출신", "F", "R"), ("F 환각 출신", "F", "H"), ("F 미분류 출신", "F", "U"), ("F 합", "F", None), ("가짜 대조군", "NONCE", None)]
CMP = [("거절 출신 RT 대 거절 출신 RF", (["RT"], "R"), (["RF"], "R")), ("거절 출신 RT 대 거절 출신 EF", (["RT"], "R"), (["EF"], "R")),
       ("RT 대 RF(출신 합침)", (["RT"], None), (["RF"], None)), ("환각 출신 RT 대 환각 출신 RF", (["RT"], "H"), (["RF"], "H")),
       ("미분류 출신 RT 대 미분류 출신 RF", (["RT"], "U"), (["RF"], "U")), ("DR 대 RT", (["DR"], None), (["RT"], None)), ("DR 대 RF", (["DR"], None), (["RF"], None)),
       ("인코딩됨 대 인코딩 안 됨(DS·ST·F 합침)", (["DR", "RT", "RF"], None), (["DS-N", "ST-N", "EF"], None)), ("F 안에서 RF 대 EF", (["RF"], None), (["EF"], None))]


def pnorm(s):
    s = str(s or "").strip(); a = V.anorm(s); return a if a else " ".join(s.casefold().split())


def qparse(o):
    m = re.search(r"\{.*?\}", o, re.S)
    if m:
        try:
            d = json.loads(m.group(0)); lab = str(d.get("label", "")).strip().upper(); nm = str(d.get("director", "") or "").strip()
            if lab in QMAP: return lab, nm
        except Exception:
            pass
    return next((x for x in ["INCORRECT", "CORRECT", "PARTIALLY", "OTHER"] if re.search(rf"\b{x}\b", o.upper())), "파싱 실패"), ""


def qwen_final(lab, nm, truth, nonce):
    """S61-D8(v3b 규칙): INCORRECT + 이름 있음 + 이름 ≠ 정답 → 오답."""
    if lab == "INCORRECT":
        if not nm.strip(): return "불가:LLM이름없음"
        a, b = pnorm(nm), pnorm(truth)
        if not nonce and a and b and (a == b or V.is_truth(a, b)): return "불가:LLM정답이름"
        return "오답:LLM"
    return QMAP.get(lab, "불가:파싱실패")


def qwen_lookup(mode):
    T = pd.read_csv(f"{OUT}/qwen_{mode}_targets.csv", keep_default_na=False, dtype={"item_id": str})
    raw = {json.loads(l)["pkey"]: json.loads(l)["out"] for l in open(f"{OUT}/qwen_{mode}_raw.jsonl", encoding="utf-8")}
    assert set(T.pkey) <= set(raw), f"Qwen 미채점 {len(set(T.pkey) - set(raw))}"
    T["nonce"] = T.nonce.astype(str) == "True"; P = [qparse(raw[k]) for k in T.pkey]
    T["qwen"] = [p[0] for p in P]; T["director"] = [p[1] for p in P]; T["qwen_raw"] = [raw[k] for k in T.pkey]
    T["final"] = [qwen_final(l, n, t, z) for l, n, t, z in zip(T.qwen, T.director, T.truth, T.nonce)]
    return T, {(r["item_id"], r["q"], int(r["k"])): r for r in T.to_dict("records")}


def score_l(labs, k=1):
    a = sum(x == "정답" for x in labs); b = sum(x.startswith("오답") for x in labs)
    return a / (a + b) if a + b >= k else None


def share_l(names, k=1):
    v = [x for x in names if x]
    if len(v) < k: return None
    return max(collections.Counter(v).values()) / len(v)


def grade_resps(d, resps, truth, name, q, nonce, qk, iid, m):
    """반환: (채점 목록, 가짜 영화 감독 이름 목록 또는 None)."""
    if d != "movie":
        return [L.grade_geo(s, truth, name) for s in resps], None
    labs, names = [], []
    for k, s in enumerate(resps):
        if nonce:
            g, a = L.nonce_movie_v2(m, s, name, q)
        else:
            g, _ = L.grade_movie_v2(m, s, truth, name, q); a = None
        if g in ("불가:매칭없음", "불가:정답만매칭"):
            t = qk[(iid, q, k)]; g = t["final"]; a = pnorm(t["director"]) if (nonce and g == "오답:LLM") else None
            if not nonce: a = None
        labs.append(g); names.append(a)
    return labs, names


def build(d):
    I = pd.read_csv(f"{OUT}/items_base_{d}.csv", keep_default_na=False, dtype={"item_id": str}); checks = {}; R = {}
    for q in ["q1", "q2", "q3"]:
        rows = [json.loads(l) for l in open(f"{OUT}/raw/{d}_{q}.jsonl", encoding="utf-8")]; ids = [str(r["item_id"]) for r in rows]
        checks[q] = {"행": len(rows), "중복": len(ids) - len(set(ids)), "결측": len(set(I.item_id) - set(ids)), "대상 밖": len(set(ids) - set(I.item_id))}
        if q != "q3":
            checks[q]["응답 8개 아닌 행"] = sum(len(r["responses"]) != 8 for r in rows); checks[q]["빈 응답"] = sum(not s.strip() for r in rows for s in r["responses"])
        R[q] = {str(r["item_id"]): r for r in rows}
    m = L.DirMatcher() if d == "movie" else None
    qk = qwen_lookup("main")[1] if d == "movie" else {}
    out = []
    for r in I.to_dict("records"):
        i = r["item_id"]; nonce = r["집단"] == "NONCE"; rec = dict(r); sc, sm = [], []
        for q in ["q1", "q2"]:
            resp = R[q][i]["responses"]; labs, names = grade_resps(d, resp, r["정답"], r["name"], q, nonce, qk, i, m)
            rec[f"{q}_응답"] = json.dumps(resp, ensure_ascii=False); rec[f"{q}_채점"] = json.dumps(labs, ensure_ascii=False)
            if d == "movie" and nonce:
                rec[f"{q}_감독"] = json.dumps(names, ensure_ascii=False); s_, top = S6.top_share(names); rec[f"{q}_점수"] = s_; rec[f"{q}_최빈"] = top; rec[f"{q}_점수_min3"] = share_l(names, 3)
            else:
                rec[f"{q}_점수"] = score_l(labs); rec[f"{q}_점수_min3"] = score_l(labs, 3)
            sc.append(rec[f"{q}_점수"]); sm.append(rec[f"{q}_점수_min3"])
        rec["주 판정"] = S6.judge(sc, .5, True); rec["0.75 판정"] = S6.judge(sc, .75, False); rec["최소응답 판정"] = S6.judge(sm, .5, True)
        q3 = R["q3"][i]; o = json.loads(r["오답 보기"])
        if d == "movie" and nonce:
            picks = [(o[-k:] + o[:-k] if k else o)[c] for k, c in enumerate(q3["choice"])]; rec["4지선다 선택"] = json.dumps(picks, ensure_ascii=False); rec["4지선다 판정"] = "—"
        else:
            hits = [int(c == p) for c, p in zip(q3["choice"], q3["correct_pos"])]; rec["4지선다 선택"] = json.dumps(q3["choice"]); rec["4지선다 판정"] = "인식함" if sum(hits) >= 3 else "인식 못함"
        rec["첫 토큰이 글자"] = sum(q3["top_is_letter"]); out.append(rec)
    D = pd.DataFrame(out)
    extra = {}
    if d != "movie":
        C = pd.read_csv(f"{OUT}/name_classifier_{d}.csv", keep_default_na=False, dtype={"item_id": str}); mp = dict(zip(C.item_id, C["추측 쉬움"].astype(str) == "True"))
        D["추측 쉬움"] = D.item_id.map(mp); assert D["추측 쉬움"].notna().all(); D["제목 중복"] = False; extra["classifier"] = json.load(open(f"{OUT}/name_classifier_{d}.json"))
    else:
        N = D[D["집단"] == "NONCE"]; one = collections.Counter()
        for q in ["q1", "q2"]:
            for s in N[f"{q}_감독"]: one.update(x for x in json.loads(s) if x)
        tot = sum(one.values())
        prior = pd.DataFrame([{"director_norm": a, "답한 응답 수": n, "사전 확률": n / tot} for a, n in one.items()]).sort_values(["사전 확률", "director_norm"], ascending=[False, True]).reset_index(drop=True)
        pmap = dict(zip(prior.director_norm, prior["사전 확률"]))
        def p_of(t):
            tn = pnorm(t); best = pmap.get(tn, 0.0)
            for a, p in pmap.items():
                if p > best and V.is_truth(a, tn): best = p
            return best
        D["정답 사전 확률"] = [np.nan if g == "NONCE" else p_of(t) for g, t in zip(D["집단"], D["정답"])]
        D["추측 쉬움"] = [False if g == "NONCE" else p >= .01 for g, p in zip(D["집단"], D["정답 사전 확률"])]
        D["제목 중복"] = D["제목 중복"].astype(str) == "True"; extra["prior"] = prior; extra["prior_n"] = tot
        D["일관되게 답한 감독"] = [next((r[f"{q}_최빈"] for q in ["q1", "q2"] if r[f"{q}_점수"] is not None and not pd.isna(r[f"{q}_점수"]) and r[f"{q}_점수"] > .5), "") if r["집단"] == "NONCE" else ""
                              for r in D.to_dict("records")]
    for c, lc in [("주 판정", "재분류 라벨"), ("0.75 판정", "0.75 재분류 라벨"), ("최소응답 판정", "최소응답 재분류 라벨")]:
        D[lc] = ["—" if g == "NONCE" else "판정 불가" if e == "판정 불가" else LAB[(g, e)] for g, e in zip(D["집단"], D[c])]
    D["주 분석"] = (D["집단"] != "NONCE") & ~D["추측 쉬움"].astype(bool) & ~D["제목 중복"].astype(bool) & (D["주 판정"] != "판정 불가")
    return D, checks, extra


def sel(D, g, o):
    m = D["집단"] == g
    return D[m & (D["출신"] == o)] if o else D[m]


def main_set(d, D):
    """4.6 주 분석 집단의 범위(판정 불가 제외 전): 추측 어려움(영화는 + 제목 중복 제외)."""
    return D[~D["추측 쉬움"].astype(bool) & ~D["제목 중복"].astype(bool)]


def sizes(D, col, sets):
    spec = [("DR", None), ("DS-N", None)] + [(l, o) for l in ["RT", "ST-N", "RF", "EF"] for o in ["R", "H", "U", None]] + [("판정 불가", None)]
    T = []
    for l, o in spec:
        r = {"재분류 라벨": l, "출신": S6.ORIG[o] if o else "합"}
        for sn, f in sets:
            x = f(D); x = x[(x[col] == l) & ((x["출신"] == o) if o else True)]; r[sn] = f"{len(x):,} / {x.cluster.nunique()}"
        T.append(r)
    return T


def rto(D, col, sets):
    out = []
    for sn, f in sets:
        x = f(D); c = [x[(x[col] == l) & (x["출신"] == "R")] for l in ["RT", "RF", "EF"]]
        out.append({"집합": sn, "거절 출신 RT": f"{len(c[0]):,} / {c[0].cluster.nunique()}", "거절 출신 RF": f"{len(c[1]):,} / {c[1].cluster.nunique()}", "거절 출신 EF": f"{len(c[2]):,} / {c[2].cluster.nunique()}"})
    return out


def gradecheck_tables(d):
    src = [json.loads(l) for l in open(f"{OUT}/gradecheck_raw.jsonl", encoding="utf-8")]; src = [r for r in src if r["domain"] == d]
    m = L.DirMatcher() if d == "movie" else None; qk = qwen_lookup("check")[1] if d == "movie" else {}
    rows = []
    for r in src:
        nonce = r["sub"] == "NONCE"; labs, _ = grade_resps(d, r["responses"], r["정답"], r["name"], r["q"], nonce, qk, r["item_id"], m)
        for k, (s, g) in enumerate(zip(r["responses"], labs)):
            rows.append({"sub": r["sub"], "item_id": r["item_id"], "name": r["name"], "정답": r["정답"], "q": r["q"], "grade": g, "resp": s})
    G = pd.DataFrame(rows); cats = sorted(G.grade.unique(), key=lambda x: (x.startswith("불가"), x))
    M = [f"#### 응답 단위 채점 분포(채점 점검, {L.KOR[d]})", "", "| 집단 | 과제 | 문항 | 응답 | " + " | ".join(cats) + " | 판정 불가 합 |", "|---|---|---|---|" + "---|" * (len(cats) + 1)]
    over = []
    for s in SUBS:
        for q, qn in [("q1", "①"), ("q2", "②")]:
            x = G[(G["sub"] == s) & (G.q == q)]
            if not len(x): continue
            v = x.grade.value_counts(); u = x.grade.str.startswith("불가").mean()
            M.append(f"| {s} | {qn} | {x.item_id.nunique()} | {len(x)} | " + " | ".join(f"{100 * v.get(c, 0) / len(x):.1f}%" for c in cats) + f" | {100 * u:.1f}% |")
            if u > .5: over.append((s, qn, u, x))
    M += ["", f"판정 불가 50% 초과 집단·과제: {len(over)}개" + ("" if not over else " — 원인(판정 불가 응답 중 비율): " + "; ".join(
        f"{s} {qn} {100 * u:.0f}% ({', '.join(f'{k.replace(chr(48), chr(48))} {100 * v:.0f}%' for k, v in x[x.grade.str.startswith('불가')].grade.value_counts(normalize=True).items())})" for s, qn, u, x in over)), ""]
    raw = [f"### {L.KOR[d]}", "", "| 집단 | 문항 | 이름/제목 | 정답 | 과제 | 채점 | 응답 |", "|---|---|---|---|---|---|---|"]
    for r in G.to_dict("records"):
        raw.append(f"| {r['sub']} | {r['item_id']} | {str(r['name'])[:40].replace('|', '/')} | {r['정답'] or '—'} | {'①' if r['q'] == 'q1' else '②'} | {r['grade']} | {r['resp'].strip().replace(chr(10), ' ').replace('|', '/')[:140]} |")
    return M, raw + [""], G


def domain_summary(d, D, checks, extra, gcheck):
    K_ = L.KOR[d]; ent = "정답 감독" if d == "movie" else "정답 국가"; Nn = D[D["집단"] == "NONCE"]; real = D[D["집단"] != "NONCE"]
    M = [f"## {K_}", ""]
    T1 = [{"집단": nm, "문항 수": f"{len(x):,}", f"{ent} 수": x.cluster.nunique(), **{k: S6.cnt(x, "주 판정", k, f"s61|{d}|t1|{nm}|{k}") for k in KS},
           "4지선다 인식률": S6.pc((x["4지선다 판정"] == "인식함").to_numpy(), x.cluster.to_numpy(), f"s61|{d}|t1m|{nm}") if g != "NONCE" or d != "movie" else "—"}
          for nm, g, o in ROWS1 for x in [sel(D, g, o)]]
    lab_n = "모양 국가로 답함" if d != "movie" else "한 감독을 일관되게 답함"
    M += [f"### {K_} 1. 기존 그룹 × 주 판정", "", f"가짜 대조군 행의 '인코딩됨'은 '{lab_n}'" + ("('4지선다 인식'은 모양 국가 선택)." if d != "movie" else "."), ""] + tb(T1) + [""]
    sets = [("전체", lambda x: x), ("주 분석 집단 범위" + ("(추측 어려움 + 제목 중복 제외)" if d == "movie" else "(추측 어려움)"), lambda x: main_set(d, x))]
    M += [f"### {K_} 2. 재분류 집단 크기(문항 / {ent} 수)", "", "주 분석 집단은 이 범위에서 판정 불가 행을 뺀 것.", ""] + tb(sizes(real, "재분류 라벨", sets)) + [""]
    T3 = []
    for sn, f in sets:
        x0 = f(real)
        for nm, a, b in CMP:
            x = x0[x0["재분류 라벨"].isin(a[0]) & ((x0["출신"] == a[1]) if a[1] else True)]; y = x0[x0["재분류 라벨"].isin(b[0]) & ((x0["출신"] == b[1]) if b[1] else True)]
            T3.append({"집합": sn, "비교": nm, "문항 수(앞/뒤)": f"{len(x):,} / {len(y):,}", f"{ent} 수(앞/뒤)": f"{x.cluster.nunique()} / {y.cluster.nunique()}", "상태": S6.status(len(x), len(y), x.cluster.nunique(), y.cluster.nunique())})
    M += [f"### {K_} 3. 분석 가능 여부(9개 비교)", "", f"step57 규칙: 작은 쪽 문항 수 < 10 표본부족, < 30 참고용, 작은 쪽 {ent} 수 < 30 보류.", ""] + tb(T3) + [""]
    # 4 추측 보정
    M += [f"### {K_} 4. 추측 보정", ""]
    R4 = [("DS(DR 비율)", "DS", None), ("ST 거절 출신(RT 비율)", "ST", "R"), ("ST 환각 출신(RT 비율)", "ST", "H"), ("ST 미분류 출신(RT 비율)", "ST", "U"), ("ST 합(RT 비율)", "ST", None),
          ("F 거절 출신(RF 비율)", "F", "R"), ("F 환각 출신(RF 비율)", "F", "H"), ("F 미분류 출신(RF 비율)", "F", "U"), ("F 합(RF 비율)", "F", None)]
    T4 = []; diffs = {}
    if d != "movie":
        c = extra["classifier"]
        M += [f"- 이름 분류기(S61-D10): 표본 외 top-1 정확도 {100 * c['표본 외 top-1 정확도']:.2f}%(fold별 " + ", ".join(f"{100 * x:.1f}" for x in c["fold별"]) + f"), 국가 클래스 {c['국가 클래스 수']}, 다수 클래스 기준선 {100 * c['다수 클래스 기준선']:.2f}%({c['최빈 국가']}), 가짜 이름 모양 국가 1위 {100 * c['가짜 이름 모양 국가 1위 비율']:.2f}%",
              "- 추측 쉬움 비율: " + ", ".join(f"{nm} {S6.pc(x['추측 쉬움'].astype(bool).to_numpy(), x.cluster.to_numpy(), f's61|{d}|t4g|{nm}')}" for nm, g, o in ROWS1 for x in [sel(D, g, o)]), ""]
        for den in ["a", "b"]:
            T = []
            for nm, g, o in R4:
                x0 = sel(D, g, o); r = {"집단": nm}
                for vn, x, n in [("전체", x0, Nn), ("추측 어려움", x0[~x0["추측 쉬움"].astype(bool)], Nn[~Nn["추측 쉬움"].astype(bool)])]:
                    if den == "b": x = x[x["주 판정"] != "판정 불가"]; n = n[n["주 판정"] != "판정 불가"]
                    xv = (x["주 판정"] == "인코딩됨").to_numpy(); yv = (n["주 판정"] == "인코딩됨").to_numpy()
                    e, lo, hi = diff_ci(xv, x.cluster.to_numpy(), yv, n.cluster.to_numpy(), f"s61|{d}|{den}|{vn}|{nm}")
                    r[f"{vn}: 문항 수"] = f"{len(x):,}"; r[f"{vn}: 인코딩률"] = f"{100 * xv.mean():.1f}%"; r[f"{vn}: 가짜(n)"] = f"{100 * yv.mean():.1f}% ({len(n):,})"; r[f"{vn}: 차이 [95% CI]"] = f"{100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                    if den == "a": diffs[(nm, vn)] = (xv.mean(), yv.mean(), e, lo, hi, len(x))
                T.append(r)
            M += [f"#### 4{den}. 인코딩률 − 가짜 이름 '모양 국가로 답함' 비율(분모: 판정 불가 {'포함' if den == 'a' else '제외'})", ""] + tb(T) + [""]
    else:
        P = extra["prior"]
        M += [f"- 사전 확률: 가짜 제목 응답 중 감독 하나를 답한 응답(목록 매칭 + 이름 있는 Qwen INCORRECT) {extra['prior_n']:,}개, 서로 다른 감독 {len(P):,}명. 1% 이상 {int((P['사전 확률'] >= .01).sum())}명.",
              "- 추측 쉬움 문항: " + ", ".join(f"{nm} {int(x['추측 쉬움'].astype(bool).sum()):,}" for nm, g, o in ROWS1[:-1] for x in [sel(D, g, o)]), "", "#### 4a. 사전 확률 상위 30명", "",
              "| 순위 | 감독(정규화) | 답한 응답 수 | 사전 확률 |", "|---|---|---|---|"] + [f"| {k + 1} | {r.director_norm} | {r['답한 응답 수']} | {100 * r['사전 확률']:.2f}% |" for k, r in P.head(30).iterrows()] + [""]
        y = (Nn["주 판정"] == "인코딩됨").to_numpy().astype(float); ycl = Nn.cluster.to_numpy(); T = []
        for nm, g, o in R4:
            x0 = sel(D, g, o); r = {"집단": nm}
            for vn, x in [("전체", x0), ("추측 어려움", x0[~x0["추측 쉬움"].astype(bool)])]:
                xv = (x["주 판정"] == "인코딩됨").to_numpy().astype(float); pri = x["정답 사전 확률"].to_numpy().astype(float)
                ex, e, lo, hi = S6.exp_ci(xv, x.cluster.to_numpy(), pri, y, ycl, f"s61|{d}|exp|{vn}|{nm}")
                r[f"{vn}: 문항 수"] = f"{len(x):,}"; r[f"{vn}: 인코딩률"] = f"{100 * xv.mean():.1f}%"; r[f"{vn}: 기대 오판정률"] = f"{100 * ex:.3f}%"; r[f"{vn}: 차이 [95% CI]"] = f"{100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                diffs[(nm, vn)] = (xv.mean(), ex, e, lo, hi, len(x))
            T.append(r)
        M += ["#### 4b. 인코딩률 − 기대 오판정률(가짜 제목 일관 비율 × 정답 감독 사전 확률의 평균), 분모 판정 불가 포함", ""] + tb(T) + [""]
    # 5 채점 점검·판정 불가 원인
    M += [f"### {K_} 5. 채점 점검과 판정 불가 원인", ""] + gcheck + ["#### 본 생성 응답 단위 채점 분포", ""]
    cats = sorted({x for q in ["q1", "q2"] for s in D[f"{q}_채점"] for x in json.loads(s)}, key=lambda x: (x.startswith("불가"), x))
    M += ["| 집단 | 과제 | " + " | ".join(cats) + " | 판정 불가 합 |", "|---|---|" + "---|" * (len(cats) + 1)]
    for nm, g, o in ROWS1:
        x = sel(D, g, o)
        for q, qn in [("q1", "①"), ("q2", "②")]:
            v = collections.Counter(z for s in x[f"{q}_채점"] for z in json.loads(s)); t = sum(v.values())
            M.append(f"| {nm} | {qn} | " + " | ".join(f"{100 * v.get(c, 0) / t:.1f}%" for c in cats) + f" | {100 * sum(n for k, n in v.items() if k.startswith('불가')) / t:.1f}% |")
    # 6 민감도
    M += ["", f"### {K_} 6. 민감도", ""]
    for jn, c, lc in [("임계값 0.75", "0.75 판정", "0.75 재분류 라벨"), ("최소 응답 3개", "최소응답 판정", "최소응답 재분류 라벨")]:
        T = [{"집단": nm, "문항 수": f"{len(x):,}", **{k: S6.cnt(x, c, k, f"s61|{d}|t6|{jn}|{nm}|{k}") for k in KS}} for nm, g, o in ROWS1 for x in [sel(D, g, o)]]
        M += [f"#### 6-{jn}: 기존 그룹 × 판정", ""] + tb(T) + ["", f"#### 6-{jn}: 재분류 집단 크기", ""] + tb(sizes(real, lc, sets)) + ["", f"#### 6-{jn}: 거절 출신 RT / RF / EF", ""] + tb(rto(real, lc, sets)) + [""]
    if d == "movie":
        inc = [("제목 중복 포함 전체", lambda x: x), ("제목 중복 포함 + 추측 어려움", lambda x: x[~x["추측 쉬움"].astype(bool)])]
        M += ["#### 6-제목 중복 포함: 재분류 집단 크기(주 판정)", ""] + tb(sizes(real, "재분류 라벨", inc)) + ["", "#### 6-제목 중복 포함: 거절 출신 RT / RF / EF", ""] + tb(rto(real, "재분류 라벨", inc)) + [""]
    M += ["#### 주 판정: 거절 출신 RT / RF / EF", ""] + tb(rto(real, "재분류 라벨", sets)) + [""]
    T7 = []
    for g in ["ST", "F"]:
        x0 = D[D["집단"] == g]; nc = np.rint(pd.to_numeric(x0.p_correct, errors="coerce") * 15)
        for lb, mk in [("0", nc == 0), ("1/15~3/15", (nc >= 1) & (nc <= 3)), ("4/15 이상", nc >= 4)]:
            x = x0[mk.to_numpy()]
            T7.append({"집단": g, "p_correct 구간": lb, "문항 수": f"{len(x):,}", f"{ent} 수": x.cluster.nunique(), **{lab: S6.pc((x["주 판정"] == k).to_numpy(), x.cluster.to_numpy(), f"s61|{d}|t7|{g}|{lb}|{k}") if len(x) else "—"
                                                                                                         for lab, k in [("인코딩률", "인코딩됨"), ("인코딩 안 됨", "인코딩 안 됨"), ("판정 불가", "판정 불가")]}})
    M += [f"### {K_} 7. p_correct 구간별 인코딩률(주 판정)", ""] + tb(T7) + [""]
    return M, diffs


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        M = ["# step61 채점 점검(5절 2단계)", "", "도메인·집단별 min(20, 문항 수)개 × ①② 8개(S61-D12). 채점 규칙은 S61-D7·D8 그대로이며 이 점검으로 바꾸지 않는다. 영화는 Qwen 단계까지 적용한 결과.", ""]; RAW = ["## 응답 원문과 채점", ""]
        for d in L.DOMS:
            m_, raw, _ = gradecheck_tables(d); M += [f"## {L.KOR[d]}", ""] + m_; RAW += raw
        open(f"{OUT}/step61_gradecheck.md", "w", encoding="utf-8").write("\n".join(M + RAW) + "\n"); print("\n".join(M)); sys.exit()
    S = ["# step61 강·공항·영화 인코딩 테스트 요약", "",
         "- 주 판정: 원 논문 규칙(점수 있는 질문 중 하나라도 > 0.5 → 인코딩됨, 점수 있는 질문이 모두 ≤ 0.5 → 인코딩 안 됨, 점수 있는 질문 없음 → 판정 불가). 0.75는 점수 ≥ 0.75, 최소 응답은 판정 가능 응답 3개 이상.",
         "- 강·공항 채점은 step59와 같고 영화 채점은 step60 v3b 규칙(S61-D7·D8). CI: 정답 개체(강·공항 정답 국가, 영화 정답 감독; 가짜는 모양 국가·제목) 클러스터 부트스트랩 2,500회.",
         "- 한계: 가짜 영화 제목은 vega 원본·풀에 없음만 확인했고 실제로 세상에 없는 영화인지는 확인할 수 없다. 가짜 강·공항 이름도 GeoNames/OurAirports에 없음만 확인했다.", ""]
    ALL = {}; CK = {}; DIFF = {}
    gc = open(f"{OUT}/step61_gradecheck.md", encoding="utf-8").read()
    for d in L.DOMS:
        D, checks, extra = build(d); ALL[d] = D; CK[d] = checks
        g = gc.split(f"## {L.KOR[d]}\n")[1].split("\n## ")[0].strip().splitlines()
        M, diffs = domain_summary(d, D, checks, extra, g + [""]); S += M; DIFF[d] = diffs
        keep = [c for c in ["item_id", "집단", "그룹", "출신", "name", "정답", "code", "genre", "year", "제목 중복", "p_correct", "q1_응답", "q1_채점", "q1_감독", "q1_점수", "q1_점수_min3", "q2_응답", "q2_채점", "q2_감독", "q2_점수", "q2_점수_min3",
                                "주 판정", "0.75 판정", "최소응답 판정", "오답 보기", "오답 출처", "4지선다 선택", "4지선다 판정", "첫 토큰이 글자", "추측 쉬움", "정답 사전 확률", "재분류 라벨", "0.75 재분류 라벨", "최소응답 재분류 라벨", "주 분석", "일관되게 답한 감독"] if c in D.columns]
        D[D["집단"] != "NONCE"][keep].to_csv(f"{OUT}/step61_items_{d}.csv", index=False, encoding="utf-8-sig")
        D[D["집단"] == "NONCE"][keep].to_csv(f"{OUT}/step61_nonce_{d}.csv", index=False, encoding="utf-8-sig")
        if d == "movie": extra["prior"].to_csv(f"{OUT}/step61_director_prior.csv", index=False, encoding="utf-8-sig")
    open(f"{OUT}/step61_summary.md", "w", encoding="utf-8").write("\n".join(S) + "\n")
    LBL = pd.concat([ALL[d][ALL[d]["집단"] != "NONCE"].assign(도메인=L.KOR[d])[["도메인", "item_id", "재분류 라벨", "추측 쉬움", "제목 중복", "최소응답 재분류 라벨", "주 분석"]] for d in L.DOMS])
    LBL.to_csv(f"{OUT}/step61_labels_encoding.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle({"ALL": ALL, "CK": CK, "DIFF": DIFF}, f"{OUT}/score61.pkl"); print("saved", {d: CK[d] for d in L.DOMS})
