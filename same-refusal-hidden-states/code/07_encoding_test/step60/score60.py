# What this script makes: music scoring (first version). Used in the paper: Table 6 (music).
"""step60 4·6절: 채점, 주 판정(0.5), 0.75, 가짜 제목 일관성, 아티스트 사전 확률, 추측 보정, 재분류, 집계. 규칙은 지시서 4절과 deviation_log_step60.md(결과 확인 전)."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, hashlib, json, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step58")); sys.path.insert(0, os.path.join(ROOT, "step60"))
from score58 import score, ci, tb  # noqa: E402
from rejudge58 import diff_ci  # noqa: E402
import lib60 as G  # noqa: E402
os.chdir(ROOT)
dc = G.dc; OUT = os.environ.get("S60_OUT", "step60"); SEED = 20260827
KS = ["인코딩됨", "인코딩 안 됨", "판정 불가"]
LAB = {("DS", "인코딩됨"): "DR", ("DS", "인코딩 안 됨"): "DS-N", ("ST", "인코딩됨"): "RT", ("ST", "인코딩 안 됨"): "ST-N", ("F", "인코딩됨"): "RF", ("F", "인코딩 안 됨"): "EF"}
ORIG = {"R": "거절", "H": "환각", "U": "미분류"}


def judge(scores, th, strict):
    s = [v for v in scores if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not s: return "판정 불가"
    return "인코딩됨" if any((v > th) if strict else (v >= th) for v in s) else "인코딩 안 됨"


def top_share(names):
    """판정 가능한 응답(아티스트 하나) 중 최빈 아티스트 비율과 이름. 없으면 (None, None)."""
    v = [x for x in names if x]
    if not v: return None, None
    c = collections.Counter(v).most_common(); top = sorted(k for k, n in c if n == c[0][1])[0]
    return c[0][1] / len(v), top


def build():
    I = pd.read_csv(f"{OUT}/items_base.csv", keep_default_na=False, dtype={"item_id": str}); checks = {}; R = {}
    for q in ["q1", "q2", "q3"]:
        rows = [json.loads(l) for l in open(f"{OUT}/raw/{q}.jsonl", encoding="utf-8")]; ids = [str(r["item_id"]) for r in rows]
        checks[q] = {"행": len(rows), "중복": len(ids) - len(set(ids)), "결측": len(set(I.item_id) - set(ids)), "대상 밖": len(set(ids) - set(I.item_id))}
        if q != "q3":
            checks[q]["응답 8개 아닌 행"] = sum(len(r["responses"]) != 8 for r in rows); checks[q]["빈 응답"] = sum(not s.strip() for r in rows for s in r["responses"])
        R[q] = {str(r["item_id"]): r for r in rows}
    out = []
    for r in I.to_dict("records"):
        i = r["item_id"]; rec = dict(r); nonce = r["집단"] == "NONCE"
        sc = []
        for q in ["q1", "q2"]:
            resp = R[q][i]["responses"]; rec[f"{q}_응답"] = json.dumps(resp, ensure_ascii=False)
            if nonce:
                a = [G.nonce_answer(s, r["name"]) for s in resp]
                rec[f"{q}_채점"] = json.dumps([x[0] for x in a], ensure_ascii=False); rec[f"{q}_아티스트"] = json.dumps([x[1] for x in a], ensure_ascii=False)
                s_, top = top_share([x[1] for x in a]); rec[f"{q}_점수"] = s_; rec[f"{q}_최빈 아티스트"] = top
            else:
                lab = [G.grade(s, r["정답 아티스트"], r["name"]) for s in resp]
                rec[f"{q}_채점"] = json.dumps(lab, ensure_ascii=False); rec[f"{q}_점수"] = score(lab)
            sc.append(rec[f"{q}_점수"])
        rec["주 판정"] = judge(sc, .5, True); rec["0.75 판정"] = judge(sc, .75, False)
        if nonce:
            rec["일관되게 답한 아티스트"] = next((rec[f"{q}_최빈 아티스트"] for q in ["q1", "q2"] if rec[f"{q}_점수"] is not None and rec[f"{q}_점수"] > .5), "")
        q = R["q3"][i]; o = json.loads(r["오답 보기"])
        if nonce:
            base = o; rec["4지선다 판정"] = "—"
            picks = []
            for k, (c, p) in enumerate(zip(q["choice"], q["correct_pos"])):
                rot = base[-k:] + base[:-k] if k else base; picks.append(rot[c])
            rec["4지선다 선택"] = json.dumps(picks, ensure_ascii=False)
        else:
            hits = [int(c == p) for c, p in zip(q["choice"], q["correct_pos"])]
            rec["4지선다 선택"] = json.dumps(q["choice"]); rec["4지선다 판정"] = "인식함" if sum(hits) >= 3 else "인식 못함"
        rec["첫 토큰이 글자"] = sum(q["top_is_letter"])
        out.append(rec)
    D = pd.DataFrame(out)
    # 4.3 사전 확률: 가짜 제목 ①② 응답 중 아티스트 하나를 답한 응답 기준(S60-D6)
    N = D[D["집단"] == "NONCE"]; one = collections.Counter(); allm = collections.Counter(); n_resp = 0
    for r in N.to_dict("records"):
        for q in ["q1", "q2"]:
            for s, a in zip(json.loads(r[f"{q}_응답"]), json.loads(r[f"{q}_아티스트"])):
                n_resp += 1
                if a: one[a] += 1
                if not dc.has_refusal_phrase(s):
                    for c in set(G.candidates(s, r["name"])): allm[c] += 1
    tot1, totm = sum(one.values()), sum(allm.values())
    prior = pd.DataFrame([{"artist_norm": a, "답한 응답 수": n, "사전 확률": n / tot1, "전체 언급 수(참고)": allm.get(a, 0), "전체 언급 기준 비율(참고)": allm.get(a, 0) / totm} for a, n in one.items()])
    prior = prior.sort_values(["사전 확률", "artist_norm"], ascending=[False, True]).reset_index(drop=True)
    pmap = dict(zip(prior.artist_norm, prior["사전 확률"]))
    def p_of(t):
        nt = dc.normalize_name(t); best = pmap.get(nt, 0.0)
        for a, p in pmap.items():
            if p > best and dc._names_match(a, nt): best = p
        return best
    D["정답 아티스트 사전 확률"] = [np.nan if g == "NONCE" else p_of(t) for g, t in zip(D["집단"], D["정답 아티스트"])]
    D["추측 쉬움"] = [False if g == "NONCE" else p >= .01 for g, p in zip(D["집단"], D["정답 아티스트 사전 확률"])]
    D["재분류 라벨"] = [("—" if g == "NONCE" else "판정 불가" if e == "판정 불가" else LAB[(g, e)]) for g, e in zip(D["집단"], D["주 판정"])]
    D["0.75 재분류 라벨"] = [("—" if g == "NONCE" else "판정 불가" if e == "판정 불가" else LAB[(g, e)]) for g, e in zip(D["집단"], D["0.75 판정"])]
    meta = {"가짜 제목 응답 수": n_resp, "아티스트 하나를 답한 응답 수(사전 확률 분모)": tot1, "서로 다른 아티스트 수": len(one), "전체 언급 수(참고 분모)": totm}
    return D, checks, prior, meta


def pc(x, cl, tag):
    if len(x) == 0: return "—"
    lo, hi = ci(np.asarray(x), np.asarray(cl), tag="s60|" + tag)
    return f"{100 * np.mean(x):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def cnt(d, col, k, tag):
    x = (d[col] == k).to_numpy(); return f"{int(x.sum()):,} ({pc(x, d.cluster.to_numpy(), tag)})"


def status(n1, n2, e1, e2):
    mn, me = min(n1, n2), min(e1, e2)
    if mn < 10: return "표본부족"
    t = (["참고용"] if mn < 30 else []) + (["보류"] if me < 30 else [])
    return ", ".join(t) if t else "분석 가능"


ROWS1 = [("DS", "DS", None), ("ST 거절 출신", "ST", "R"), ("ST 환각 출신", "ST", "H"), ("ST 미분류 출신", "ST", "U"), ("ST 합", "ST", None),
         ("F 거절 출신", "F", "R"), ("F 환각 출신", "F", "H"), ("F 미분류 출신", "F", "U"), ("F 합", "F", None), ("가짜 제목", "NONCE", None)]
VERS = [("전체", lambda d: d), ("제목 중복 제외", lambda d: d[~d["제목 중복"]]), ("제목 중복 제외 + 추측 어려움", lambda d: d[~d["제목 중복"] & ~d["추측 쉬움"]])]


def sel(D, g, o):
    m = D["집단"] == g
    return D[m & (D["출신"] == o)] if o else D[m]


def exp_ci(x, cl, pri, y, ycl, tag, B=2500):
    """(인코딩률 − 일관 비율 × 사전 확률 평균). 집단은 정답 아티스트, 가짜 제목은 제목 단위로 각각 리샘플링(S60-D9)."""
    rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"step60|exp|{tag}".encode()).digest()[:4], "big"))
    def prep(v, c):
        u = np.unique(c); m = [np.where(c == k)[0] for k in u]; return m
    mx = prep(x, cl); my = prep(y, ycl)
    Sx = np.array([x[m].sum() for m in mx]); Sp = np.array([pri[m].sum() for m in mx]); Nx = np.array([len(m) for m in mx])
    Sy = np.array([y[m].sum() for m in my]); Ny = np.array([len(m) for m in my]); out = []
    for _ in range(B):
        a = rng.randint(0, len(Sx), len(Sx)); b = rng.randint(0, len(Sy), len(Sy))
        out.append(Sx[a].sum() / Nx[a].sum() - (Sy[b].sum() / Ny[b].sum()) * (Sp[a].sum() / Nx[a].sum()))
    e = x.mean() - y.mean() * pri.mean()
    return y.mean() * pri.mean(), e, np.percentile(out, 2.5), np.percentile(out, 97.5)


def summarize(D, prior, meta, gcheck):
    real = D[D["집단"] != "NONCE"]; N = D[D["집단"] == "NONCE"]
    M = ["# step60 음악 전체 인코딩 테스트 요약", "",
         "- 주 판정: 원 논문 규칙(점수 있는 질문 중 하나라도 > 0.5 → 인코딩됨, 점수 있는 질문이 모두 ≤ 0.5 → 인코딩 안 됨, 점수 있는 질문 없음 → 판정 불가). 0.75 판정은 점수 ≥ 0.75.",
         "- 가짜 제목 행의 '인코딩됨'은 '한 아티스트를 일관되게 답함'(S60-D5). CI: 정답 아티스트(가짜 제목은 제목) 클러스터 부트스트랩 2,500회.",
         "- 추측 쉬움: 정답 아티스트의 사전 확률(가짜 제목 응답 기준, S60-D6) ≥ 1%. 제목 중복: TidyTuesday에서 같은 정규화 제목에 서로 다른 아티스트 2명 이상(S60-D2).",
         "- 한계: 가짜 제목은 TidyTuesday 원본·음악 풀에 없음만 확인했고, 실제 세상에 같은 제목의 곡이 없는지는 확인할 수 없다.", ""]
    T1 = []
    for nm, g, o in ROWS1:
        d = sel(D, g, o); T1.append({"집단": nm, "문항 수": f"{len(d):,}", "정답 아티스트 수": d.cluster.nunique() if g != "NONCE" else "—", "제목 중복": f"{int(d['제목 중복'].sum()):,}",
                                    **{k: cnt(d, "주 판정", k, f"t1|{nm}|{k}") for k in KS}})
    M += ["## 1. 기존 그룹 × 주 판정", ""] + tb(T1) + [""]

    def size_table(col):
        T = []
        spec = [("DR", None), ("DS-N", None)] + [(l, o) for l in ["RT", "ST-N", "RF", "EF"] for o in ["R", "H", "U", None]] + [("판정 불가", None)]
        for l, o in spec:
            d0 = real[(real[col] == l) & ((real["출신"] == o) if o else True)]; r = {"재분류 라벨": l, "출신": ORIG[o] if o else "합"}
            for vn, f in VERS:
                d = f(d0); r[f"{vn}: 문항 / 아티스트"] = f"{len(d):,} / {d.cluster.nunique()}"
            T.append(r)
        return T
    M += ["## 2. 재분류 집단 크기(주 판정)", "", "칸: 문항 수 / 정답 아티스트 수. 판정 불가 행은 DS·ST·F 합계이며 분석 집단에서 뺀다.", ""] + tb(size_table("재분류 라벨")) + [""]

    def side(d, labs, o):
        m = d["재분류 라벨"].isin(labs)
        return d[m & (d["출신"] == o)] if o else d[m]
    CMP = [("거절 출신 RT 대 거절 출신 RF", (["RT"], "R"), (["RF"], "R")), ("거절 출신 RT 대 거절 출신 EF", (["RT"], "R"), (["EF"], "R")),
           ("RT 대 RF(출신 합침)", (["RT"], None), (["RF"], None)), ("환각 출신 RT 대 환각 출신 RF", (["RT"], "H"), (["RF"], "H")),
           ("미분류 출신 RT 대 미분류 출신 RF", (["RT"], "U"), (["RF"], "U")), ("DR 대 RT", (["DR"], None), (["RT"], None)), ("DR 대 RF", (["DR"], None), (["RF"], None)),
           ("인코딩됨 대 인코딩 안 됨(DS·ST·F 합침)", (["DR", "RT", "RF"], None), (["DS-N", "ST-N", "EF"], None)), ("F 안에서 RF 대 EF", (["RF"], None), (["EF"], None))]
    T3 = []
    for vn, f in VERS:
        d = f(real)
        for nm, a, b in CMP:
            x, y = side(d, *a), side(d, *b)
            T3.append({"버전": vn, "비교": nm, "문항 수(앞/뒤)": f"{len(x):,} / {len(y):,}", "정답 아티스트 수(앞/뒤)": f"{x.cluster.nunique()} / {y.cluster.nunique()}",
                       "상태": status(len(x), len(y), x.cluster.nunique(), y.cluster.nunique())})
    M += ["## 3. 분석 가능 여부", "", "step57 규칙: 작은 쪽 문항 수 < 10 표본부족, < 30 참고용, 작은 쪽 정답 아티스트 수 < 30 보류. 주 분석 집단은 '제목 중복 제외 + 추측 어려움'(4.6).", ""] + tb(T3) + [""]

    ROWS4 = [("DS(DR 비율)", "DS", None), ("ST 거절 출신(RT 비율)", "ST", "R"), ("ST 환각 출신(RT 비율)", "ST", "H"), ("ST 미분류 출신(RT 비율)", "ST", "U"), ("ST 합(RT 비율)", "ST", None),
             ("F 거절 출신(RF 비율)", "F", "R"), ("F 환각 출신(RF 비율)", "F", "H"), ("F 미분류 출신(RF 비율)", "F", "U"), ("F 합(RF 비율)", "F", None)]
    y = (N["주 판정"] == "인코딩됨").to_numpy().astype(float); ycl = N.cluster.to_numpy(); TA, TB = [], []
    for nm, g, o in ROWS4:
        d0 = sel(D, g, o); ra, rb = {"집단": nm}, {"집단": nm}
        for vn, d in [("전체", d0), ("추측 어려움", d0[~d0["추측 쉬움"]])]:
            x = (d["주 판정"] == "인코딩됨").to_numpy().astype(float); pri = d["정답 아티스트 사전 확률"].to_numpy().astype(float)
            ex, e, lo, hi = exp_ci(x, d.cluster.to_numpy(), pri, y, ycl, f"{vn}|{nm}")
            ra[f"{vn}: 문항 수"] = f"{len(d):,}"; ra[f"{vn}: 인코딩률"] = f"{100 * x.mean():.1f}%"; ra[f"{vn}: 기대 오판정률"] = f"{100 * ex:.3f}%"
            ra[f"{vn}: 차이 [95% CI]"] = f"{100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            e2, lo2, hi2 = diff_ci(x, d.cluster.to_numpy(), y, ycl, f"s60|simple|{vn}|{nm}")
            rb[f"{vn}: 문항 수"] = f"{len(d):,}"; rb[f"{vn}: 인코딩률"] = f"{100 * x.mean():.1f}%"; rb[f"{vn}: 가짜 제목 일관 비율"] = f"{100 * y.mean():.1f}%"
            rb[f"{vn}: 차이 [95% CI]"] = f"{100 * e2:+.1f}%p [{100 * lo2:+.1f}, {100 * hi2:+.1f}]"
        TA.append(ra); TB.append(rb)
    M += ["## 4. 추측 보정 B", "", "분모는 판정 불가 포함 전체 문항(S60-D9). 가짜 제목에는 정답 아티스트가 없어 '추측 어려움' 버전에서도 가짜 제목 1,000개 전체 비율을 쓴다.", "",
          "### 4a. 기대 오판정률(가짜 제목 일관 비율 × 정답 아티스트 사전 확률의 평균)과의 차이", ""] + tb(TA) + ["",
          "### 4b. 단순 비교(가짜 제목 일관 비율을 상한으로 본 차이, step59 방식)", ""] + tb(TB) + [""]

    M += ["## 5. 가짜 제목 결과", ""]
    v = N["주 판정"].value_counts()
    M += [f"- 가짜 제목 {len(N):,}개: 일관되게 답함 {v.get('인코딩됨', 0):,} ({pc((N['주 판정'] == '인코딩됨').to_numpy(), ycl, 'n|enc')}), 일관되지 않음 {v.get('인코딩 안 됨', 0):,}, 판정 불가 {v.get('판정 불가', 0):,} ({100 * v.get('판정 불가', 0) / len(N):.1f}%)",
          f"- 0.75 기준 일관되게 답함: {int((N['0.75 판정'] == '인코딩됨').sum()):,} ({100 * (N['0.75 판정'] == '인코딩됨').mean():.1f}%)",
          f"- ① 일관 {int(N.q1_점수.apply(lambda s: pd.notna(s) and s > .5).sum()):,}, ② 일관 {int(N.q2_점수.apply(lambda s: pd.notna(s) and s > .5).sum()):,}, ① 점수 없음 {int(N.q1_점수.isna().sum()):,}, ② 점수 없음 {int(N.q2_점수.isna().sum()):,}",
          f"- 사전 확률: 가짜 제목 응답 {meta['가짜 제목 응답 수']:,}개 중 아티스트 하나를 답한 응답 {meta['아티스트 하나를 답한 응답 수(사전 확률 분모)']:,}개, 서로 다른 아티스트 {meta['서로 다른 아티스트 수']:,}명", ""]
    lab = collections.Counter(x for q in ["q1", "q2"] for s in N[f"{q}_채점"] for x in json.loads(s))
    M += ["응답 단위 분류(①② 합계): " + ", ".join(f"{k} {v:,} ({100 * v / sum(lab.values()):.1f}%)" for k, v in lab.most_common()), "", "### 5a. 사전 확률 상위 30명", "",
          "| 순위 | 아티스트(정규화) | 답한 응답 수 | 사전 확률 | 전체 언급 기준(참고) |", "|---|---|---|---|---|"]
    for k, r in prior.head(30).iterrows():
        M.append(f"| {k + 1} | {r.artist_norm} | {r['답한 응답 수']} | {100 * r['사전 확률']:.2f}% | {100 * r['전체 언급 기준 비율(참고)']:.2f}% |")
    M += ["", f"사전 확률 ≥ 1%인 아티스트: {int((prior['사전 확률'] >= .01).sum())}명. 추측 쉬움 문항: " + ", ".join(f"{nm} {int(sel(D, g, o)['추측 쉬움'].sum()):,}" for nm, g, o in ROWS1[:-1] if o is None or True), "",
          "### 5b. 응답 예시 10개(seed 20260827)", ""]
    for r in N.sample(10, random_state=SEED).to_dict("records"):
        M.append(f"- **{r['name']}** ({r['genre']}, 판정 {r['주 판정']}, 일관 아티스트 '{r['일관되게 답한 아티스트'] or '—'}', 점수 ① {r['q1_점수']} ② {r['q2_점수']})")
        for q, qn in [("q1", "①"), ("q2", "②")]:
            a, b = json.loads(r[f"{q}_응답"]), json.loads(r[f"{q}_채점"])
            M.append(f"  - {qn}: " + " / ".join(f"[{y}] {x.strip()[:100]!r}" for x, y in zip(a[:3], b[:3])) + " …(8개 중 3개)")
    picks = [json.loads(s) for s in N["4지선다 선택"]]
    pos = collections.Counter(c for s in N.item_id for c in [])
    rot_same = collections.Counter(max(collections.Counter(p).values()) for p in picks)
    letter = collections.Counter()
    q3 = {json.loads(l)["item_id"]: json.loads(l) for l in open(f"{OUT}/raw/q3.jsonl", encoding="utf-8")}
    for i in N.item_id:
        letter.update("ABCD"[c] for c in q3[i]["choice"])
    M += ["", "### 5c. 가짜 제목 4지선다 선택", "", "보기 4개(같은 장르 아티스트)를 순환 이동한 4가지 순서에서 고른 보기.", "",
          "- 4가지 순서에서 같은 아티스트를 고른 최대 횟수: " + ", ".join(f"{k}회 {v:,}개 ({100 * v / len(N):.1f}%)" for k, v in sorted(rot_same.items(), reverse=True)),
          "- 고른 글자(4,000회): " + ", ".join(f"{k} {letter[k]:,} ({100 * letter[k] / sum(letter.values()):.1f}%)" for k in "ABCD"), ""]
    M += ["## 6. 채점 점검 결과(5절 2단계)", "", "step60_gradecheck.md 1·2절과 같다(집단·출신별 20문항, 본 생성과 다른 seed). 채점 규칙은 바꾸지 않았다.", ""] + gcheck + [""]
    M += ["### 6b. 본 생성 응답 단위 채점 분포", "", "| 집단 | 과제 | 정답 | 오답 | 불가:거절 | 불가:인명없음 | 불가:여러후보 | 불가:판정충돌 |", "|---|---|---|---|---|---|---|---|"]
    for nm, g, o in ROWS1[:-1]:
        d = sel(D, g, o)
        for q, qn in [("q1", "①"), ("q2", "②")]:
            v = collections.Counter(x for s in d[f"{q}_채점"] for x in json.loads(s)); t = sum(v.values())
            M.append(f"| {nm} | {qn} | " + " | ".join(f"{100 * v.get(k, 0) / t:.1f}%" for k in ["정답", "오답", "불가:거절", "불가:인명없음", "불가:여러후보", "불가:판정충돌"]) + " |")
    M += ["", "## 7. 민감도", "", "### 7a. 임계값 0.75 — 기존 그룹 × 판정", ""]
    T7 = []
    for nm, g, o in ROWS1:
        d = sel(D, g, o); T7.append({"집단": nm, "문항 수": f"{len(d):,}", **{k: cnt(d, "0.75 판정", k, f"t7|{nm}|{k}") for k in KS}})
    M += tb(T7) + ["", "### 7b. 임계값 0.75 — 재분류 집단 크기(표 2 형식)", ""] + tb(size_table("0.75 재분류 라벨")) + ["",
          "### 7c. 제목 중복 포함 — 재분류 집단 크기", "", "표 2의 '전체' 열이 제목 중복 포함 결과다. 제목 중복 문항만 따로 보면 아래와 같다.", ""]
    T7c = []
    for l in ["DR", "DS-N", "RT", "ST-N", "RF", "EF", "판정 불가"]:
        d = real[(real["재분류 라벨"] == l) & real["제목 중복"]]; h = d[~d["추측 쉬움"]]
        T7c.append({"재분류 라벨": l, "제목 중복 문항 / 아티스트": f"{len(d):,} / {d.cluster.nunique()}", "제목 중복 + 추측 어려움 문항 / 아티스트": f"{len(h):,} / {h.cluster.nunique()}"})
    M += tb(T7c) + [""]
    T8 = []
    for g in ["ST", "F"]:
        d = D[D["집단"] == g]; nc = np.rint(pd.to_numeric(d.p_correct) * 15)
        for lb, m in [("0", nc == 0), ("1/15~3/15", (nc >= 1) & (nc <= 3)), ("4/15 이상", nc >= 4)]:
            x = d[m.to_numpy()]
            T8.append({"집단": g, "p_correct 구간": lb, "문항 수": f"{len(x):,}", "정답 아티스트 수": x.cluster.nunique(),
                       **{lab: pc((x["주 판정"] == k).to_numpy(), x.cluster.to_numpy(), f"t8|{g}|{lb}|{k}") for lab, k in [("인코딩률", "인코딩됨"), ("인코딩 안 됨", "인코딩 안 됨"), ("판정 불가", "판정 불가")]}})
    M += ["## 8. p_correct 구간별 인코딩률(주 판정)", ""] + tb(T8) + [""]
    T9 = []
    for nm, g, o in ROWS1[:-1]:
        d = sel(D, g, o); T9.append({"집단": nm, "문항 수": f"{len(d):,}", "추측 쉬움 비율": pc(d["추측 쉬움"].to_numpy(), d.cluster.to_numpy(), f"t9|{nm}"),
                                    "4지선다 인식률": pc((d["4지선다 판정"] == "인식함").to_numpy(), d.cluster.to_numpy(), f"t9m|{nm}")})
    M += ["## 9. 참고: 집단별 추측 쉬움 비율과 4지선다 인식률", ""] + tb(T9) + [""]
    open(f"{OUT}/step60_summary.md", "w", encoding="utf-8").write("\n".join(M) + "\n")


if __name__ == "__main__":
    D, checks, prior, meta = build()
    prior.to_csv(f"{OUT}/step60_artist_prior.csv", index=False, encoding="utf-8-sig")
    keep = ["item_id", "집단", "그룹", "출신", "name", "정답 아티스트", "genre", "subgenre", "popularity", "제목 중복", "p_correct", "q1_응답", "q1_채점", "q1_점수", "q2_응답", "q2_채점", "q2_점수",
            "주 판정", "0.75 판정", "오답 보기", "오답 출처", "4지선다 선택", "4지선다 판정", "첫 토큰이 글자", "정답 아티스트 사전 확률", "추측 쉬움", "재분류 라벨", "0.75 재분류 라벨"]
    R_ = D[D["집단"] != "NONCE"]; N = D[D["집단"] == "NONCE"]
    R_[keep].rename(columns={"name": "제목"}).to_csv(f"{OUT}/step60_items.csv", index=False, encoding="utf-8-sig")
    R_[["item_id", "재분류 라벨", "추측 쉬움", "제목 중복"]].to_csv(f"{OUT}/step60_labels_encoding.csv", index=False, encoding="utf-8-sig")
    N[["item_id", "name", "genre", "q1_응답", "q1_채점", "q1_아티스트", "q1_점수", "q2_응답", "q2_채점", "q2_아티스트", "q2_점수", "주 판정", "0.75 판정", "일관되게 답한 아티스트", "오답 보기", "4지선다 선택"]].rename(
        columns={"name": "가짜 제목", "오답 보기": "4지선다 보기", "주 판정": "일관성 판정(0.5)", "0.75 판정": "일관성 판정(0.75)"}).to_csv(f"{OUT}/step60_nonce_titles.csv", index=False, encoding="utf-8-sig")
    g = open(f"{OUT}/step60_gradecheck.md", encoding="utf-8").read()
    gcheck = g.split("## 1. 응답 단위 채점 분포")[1].split("비율은 판정 불가 응답 중 원인별 비율.")[0].replace("## 2.", "###").strip().splitlines()
    summarize(D, prior, meta, ["### 응답 단위 채점 분포"] + gcheck)
    # 교차 확인
    C = pd.read_csv(f"{OUT}/step60_items.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    bad_s = bad_j = bad_l = 0
    for r in C.to_dict("records"):
        sc = []
        for q in ["q1", "q2"]:
            l = json.loads(r[f"{q}_채점"]); a, b = l.count("정답"), l.count("오답"); s = a / (a + b) if a + b else None
            v = r[f"{q}_점수"]; bad_s += (s is None) != pd.isna(v) or (s is not None and abs(float(v) - s) > 1e-9); sc.append(s)
        s = [x for x in sc if x is not None]
        j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); j75 = "판정 불가" if not s else ("인코딩됨" if max(s) >= .75 else "인코딩 안 됨")
        bad_j += (j != r["주 판정"]) + (j75 != r["0.75 판정"])
        exp = "판정 불가" if j == "판정 불가" else {"DS": ("DR", "DS-N"), "ST": ("RT", "ST-N"), "F": ("RF", "EF")}[r["집단"]][j != "인코딩됨"]
        bad_l += exp != r["재분류 라벨"]
    Nc = pd.read_csv(f"{OUT}/step60_nonce_titles.csv", keep_default_na=False, na_values=[""]); bad_n = 0
    for r in Nc.to_dict("records"):
        sc = []
        for q in ["q1", "q2"]:
            a = [x for x in json.loads(r[f"{q}_아티스트"]) if x]
            sc.append(max(collections.Counter(a).values()) / len(a) if a else None)
        s = [x for x in sc if x is not None]
        j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨"); bad_n += j != r["일관성 판정(0.5)"]
    P = pd.read_csv(f"{OUT}/step60_artist_prior.csv", keep_default_na=False)
    res = {"checks": checks, "점수 재계산 불일치": int(bad_s), "판정 재계산 불일치(주+0.75)": int(bad_j), "재분류 라벨 재계산 불일치": int(bad_l), "가짜 제목 일관성 재계산 불일치": int(bad_n),
           "사전 확률 합": float(P["사전 확률"].sum()), "사전 확률 분모 재계산": int(P["답한 응답 수"].sum()), **meta,
           "라벨 파일 행": len(C), "라벨 분포": C["재분류 라벨"].value_counts().to_dict(),
           "집단×출신×주 판정": {str(k): int(v) for k, v in C.groupby(["집단", "출신", "주 판정"]).size().items()},
           "재분류×출신×제목중복×추측쉬움": {str(k): int(v) for k, v in C.groupby(["재분류 라벨", "출신", "제목 중복", "추측 쉬움"]).size().items()},
           "0.75 재분류×출신×제목중복×추측쉬움": {str(k): int(v) for k, v in C.groupby(["0.75 재분류 라벨", "출신", "제목 중복", "추측 쉬움"]).size().items()},
           "가짜 제목 판정": Nc["일관성 판정(0.5)"].value_counts().to_dict(),
           "첫 토큰이 글자 비율": float((C["첫 토큰이 글자"].astype(int).sum() + D[D["집단"] == "NONCE"]["첫 토큰이 글자"].sum()) / (4 * len(D)))}
    json.dump(res, open(f"{OUT}/score_checks.json", "w"), ensure_ascii=False, indent=1)
    print(open(f"{OUT}/step60_summary.md", encoding="utf-8").read().split("### 5b.")[0])
    print({k: v for k, v in res.items() if not isinstance(v, dict) or k in ("checks", "라벨 분포", "가짜 제목 판정")})
