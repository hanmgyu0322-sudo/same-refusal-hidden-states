# What this script makes: scoring rules of the encoding test (city). Used in the paper: Table 6, Tables S8-S9.
"""step58 4·5절: 응답 3분류, 질문 점수, 인코딩 판정, 4지선다 판정, 집계. 규칙은 지시서 §4 고정(S58-D2·D3)."""
import hashlib, json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, ROOT); sys.path.insert(0, "step53")
import common_v21 as cv  # noqa: E402
import k_check_v2 as K  # noqa: E402
OUT = "step58"; SEED = 20260827
assert hashlib.sha256(open("step53/k_check_v2.py", "rb").read()).hexdigest() == open("step53/k_check_v2.sha256").read().split()[0]


def grade(resp, truth, item):
    """반환: 정답 / 오답 / 불가:거절 / 불가:여러국가 / 불가:국가없음. 에코 제거와 국가 추출은 k_check_v2.geo_correct와 동일."""
    if cv.has_refusal_phrase(resp):
        return "불가:거절"
    t = K.strip_echo(resp, item)
    if cv.normalize(str(item)) != cv.normalize(str(truth)):
        t = K.remove_ci(t, str(item))
    c = K.extract_countries_v2(t)
    if len(c) == 0:
        return "불가:국가없음"
    if len(c) >= 2:
        return "불가:여러국가"
    return "정답" if c[0] == cv.canonicalize(str(truth)) else "오답"


def score(labs):
    a, b = labs.count("정답"), labs.count("오답")
    return a / (a + b) if a + b else None


def load_raw(q):
    rows = [json.loads(l) for l in open(f"{OUT}/raw/{q}.jsonl", encoding="utf-8")]
    return rows


def build():
    I = pd.read_csv(f"{OUT}/items_base.csv", keep_default_na=False, dtype={"item_id": str})
    n = len(I); checks = {}
    R = {}
    for q in ["q1", "q2", "q3"]:
        rows = load_raw(q); ids = [str(r["item_id"]) for r in rows]
        checks[q] = {"행": len(rows), "중복": len(ids) - len(set(ids)), "결측": n - len(set(ids) & set(I.item_id)), "대상 밖": len(set(ids) - set(I.item_id))}
        if q != "q3":
            checks[q]["응답 8개 아닌 행"] = sum(len(r["responses"]) != 8 for r in rows)
            checks[q]["빈 응답"] = sum(not s.strip() for r in rows for s in r["responses"])
        R[q] = {str(r["item_id"]): r for r in rows}
    out = []
    for r in I.to_dict("records"):
        i, truth, nm = r["item_id"], r["정답 국가"], r["name"]
        rec = dict(r)
        for q in ["q1", "q2"]:
            resp = R[q][i]["responses"]; lab = [grade(s, truth, nm) for s in resp]
            rec[f"{q}_응답"] = json.dumps(resp, ensure_ascii=False); rec[f"{q}_채점"] = json.dumps(lab, ensure_ascii=False); rec[f"{q}_점수"] = score(lab)
        s1, s2 = rec["q1_점수"], rec["q2_점수"]
        if (s1 is not None and s1 > .5) or (s2 is not None and s2 > .5):
            enc = "인코딩됨"
        elif s1 is not None and s2 is not None:
            enc = "인코딩 안 됨"
        else:
            enc = "판정 불가"
        rec["인코딩 판정"] = enc
        q = R["q3"][i]; hits = [int(c == p) for c, p in zip(q["choice"], q["correct_pos"])]
        rec["순서별 선택"] = json.dumps(q["choice"]); rec["순서별 정답 위치"] = json.dumps(q["correct_pos"]); rec["순서별 정답"] = json.dumps(hits)
        rec["순서별 로그확률"] = json.dumps(q["logprob"]); rec["첫 토큰이 글자"] = sum(q["top_is_letter"]); rec["인식 판정"] = "인식함" if sum(hits) >= 3 else "인식 못함"
        out.append(rec)
    D = pd.DataFrame(out).drop(columns=["code", "그룹"])
    D["cluster"] = I["code"].to_numpy(); D["세부"] = I["그룹"].to_numpy()
    return D, checks


def ci(x, cl, B=2500, tag=""):
    x = np.asarray(x, float); u = np.unique(cl); mem = [np.where(cl == c)[0] for c in u]
    rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"step58|{tag}".encode()).digest()[:4], "big")); s = []
    Ssum = np.array([x[m].sum() for m in mem]); Sn = np.array([len(m) for m in mem])
    for _ in range(B):
        k = rng.randint(0, len(u), len(u)); s.append(Ssum[k].sum() / Sn[k].sum())
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def pc(x, cl, tag):
    lo, hi = ci(x, cl, tag=tag)
    return f"{100 * np.mean(x):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def tb(rows):
    c = list(rows[0]); return ["| " + " | ".join(c) + " |", "|" + "---|" * len(c)] + ["| " + " | ".join(str(r[k]) for k in c) + " |" for r in rows]


GROUPS = [("바로 정답(DS)", lambda d: d["집단"] == "DS"), ("ST", lambda d: d["집단"] == "ST"), ("거절 출신 F", lambda d: (d["집단"] == "F") & (d["출신"] == "R")),
          ("환각 출신 F", lambda d: (d["집단"] == "F") & (d["출신"] == "H")), ("미분류 출신 F", lambda d: (d["집단"] == "F") & (d["출신"] == "U")), ("가짜 이름", lambda d: d["집단"] == "NONCE")]


def summarize(D, checks):
    M = ["# step58 도시 인코딩 테스트 요약", ""]; warn = []; T1 = []
    for nm, f in GROUPS:
        d = D[f(D)]; cl = d.cluster.to_numpy(); rr = {"집단": nm, "문항 수": len(d)}
        for k in ["인코딩됨", "인코딩 안 됨", "판정 불가"]:
            x = (d["인코딩 판정"] == k).to_numpy(); rr[k] = f"{int(x.sum()):,} ({pc(x, cl, nm + k)})"
        rr["4지선다 인식률"] = pc((d["인식 판정"] == "인식함").to_numpy(), cl, nm + "mcq"); T1.append(rr)
    ds = (D[D["집단"] == "DS"]["인코딩 판정"] == "인코딩됨").mean(); nn = (D[D["집단"] == "NONCE"]["인코딩 판정"] == "인코딩됨").mean()
    if ds < .8: warn.append(f"**경고: 바로 정답 대조군의 인코딩률이 {100 * ds:.1f}%로 80% 미만이다. 테스트가 인코딩을 제대로 못 잡는다.**")
    if nn > .3: warn.append(f"**경고: 가짜 이름의 추측률이 {100 * nn:.1f}%로 30%를 넘는다. 이름 모양으로 맞히는 비율이 높아 인코딩률이 부풀었을 수 있다.**")
    M += warn + ([""] if warn else [])
    M += ["## 1. 집단별 인코딩률", ""] + tb(T1) + ["", "가짜 이름 행의 '인코딩됨'은 '모양 국가로 답함'이고, '4지선다 인식'은 모양 국가를 고른 것이다. CI: 정답 국가(가짜 이름은 모양 국가) 클러스터 부트스트랩 2,500회.", ""]
    F = D[D["집단"] == "F"]; T2 = []
    for nm, m in [("F 전체", F.index == F.index), ("거절 출신", F["출신"] == "R"), ("환각 출신", F["출신"] == "H"), ("미분류 출신", F["출신"] == "U")]:
        d = F[m]; T2.append({"구분": nm, "문항 수": len(d), **{lab: f"{int((d['인코딩 판정'] == k).sum()):,} ({pc((d['인코딩 판정'] == k).to_numpy(), d.cluster.to_numpy(), nm + k)})" for lab, k in
                            [("인코딩됨(Recall Failure 쪽)", "인코딩됨"), ("인코딩 안 됨(Encoding Failure 쪽)", "인코딩 안 됨"), ("판정 불가", "판정 불가")]}})
    M += ["## 2. F 나누기", ""] + tb(T2) + [""]
    T3 = []
    for nm, f in GROUPS:
        d = D[f(D)]; a = d.q1_점수.apply(lambda v: pd.notna(v) and v > .5); b = d.q2_점수.apply(lambda v: pd.notna(v) and v > .5); n = len(d)
        lab = {q: pd.Series([x for s in d[f"{q}_채점"] for x in json.loads(s)]).value_counts() for q in ["q1", "q2"]}
        T3.append({"집단": nm, "①만 통과": f"{100 * (a & ~b).sum() / n:.1f}%", "②만 통과": f"{100 * (~a & b).sum() / n:.1f}%", "둘 다 통과": f"{100 * (a & b).sum() / n:.1f}%", "둘 다 아님": f"{100 * (~a & ~b).sum() / n:.1f}%",
                   "① 점수 없음": f"{100 * d.q1_점수.isna().mean():.1f}%", "② 점수 없음": f"{100 * d.q2_점수.isna().mean():.1f}%",
                   **{f"{q} 응답 {k}": f"{100 * lab[q].get(k, 0) / lab[q].sum():.1f}%" for q, s in [("①", "q1"), ("②", "q2")] for k in [] }})
    M += ["## 3. 과제별 결과", ""] + tb(T3) + ["", "응답 단위 채점 분포:", ""]
    T3b = []
    for nm, f in GROUPS:
        d = D[f(D)]
        for q, s in [("①", "q1"), ("②", "q2")]:
            v = pd.Series([x for c in d[f"{s}_채점"] for x in json.loads(c)]).value_counts(); t = v.sum()
            T3b.append({"집단": nm, "과제": q, **{k: f"{100 * v.get(k, 0) / t:.1f}%" for k in ["정답", "오답", "불가:거절", "불가:여러국가", "불가:국가없음"]}})
    M += tb(T3b) + ["", "## 4. 주 판정 × 4지선다 인식", ""]
    T4 = []
    for nm, f in GROUPS:
        d = D[f(D)]
        for e in ["인코딩됨", "인코딩 안 됨", "판정 불가"]:
            x = d[d["인코딩 판정"] == e]; T4.append({"집단": nm, "인코딩 판정": e, "인식함": int((x["인식 판정"] == "인식함").sum()), "인식 못함": int((x["인식 판정"] != "인식함").sum())})
    M += tb(T4) + ["", "## 5. p_correct 구간별 인코딩률", ""]
    T5 = []
    for nm, g in [("F", "F"), ("ST", "ST")]:
        d = D[D["집단"] == g]; p = pd.to_numeric(d.p_correct); nc = np.rint(p * 15)
        for lb, m in [("0", nc == 0), ("1/15~3/15", (nc >= 1) & (nc <= 3)), ("4/15 이상", nc >= 4)]:
            x = d[m]; e = (x["인코딩 판정"] == "인코딩됨").to_numpy()
            T5.append({"집단": nm, "p_correct 구간": lb, "문항 수": len(x), "정답 국가 수": x.cluster.nunique(), "인코딩률": pc(e, x.cluster.to_numpy(), nm + lb) if len(x) else "—"})
    M += tb(T5) + ["", "## 6. 응답 예시(집단별 무작위 5개, seed 20260827)", ""]
    for nm, f in GROUPS:
        d = D[f(D)].sample(5, random_state=SEED)
        M += [f"### {nm}", ""]
        for r in d.to_dict("records"):
            M += [f"- **{r['name']}** (정답/모양 국가 {r['정답 국가']}, 판정 {r['인코딩 판정']}, 점수 ① {r['q1_점수']} ② {r['q2_점수']}, 인식 {r['인식 판정']})"]
            for q, s in [("①", "q1"), ("②", "q2")]:
                a, b = json.loads(r[f"{s}_응답"]), json.loads(r[f"{s}_채점"])
                M += [f"  - {q}: " + " / ".join(f"[{y}] {x.strip()[:110]!r}" for x, y in zip(a[:3], b[:3])) + " …(8개 중 3개)"]
        M += [""]
    open(f"{OUT}/step58_summary.md", "w", encoding="utf-8").write("\n".join(M) + "\n")
    return T1, T2, T3, T3b, T4, T5, warn


if __name__ == "__main__":
    D, checks = build()
    D.drop(columns=["cluster", "세부"]).to_csv(f"{OUT}/step58_items.csv", index=False, encoding="utf-8-sig")
    res = summarize(D, checks)
    # 교차 확인: 저장한 csv에서 독립으로 다시 센다
    C = pd.read_csv(f"{OUT}/step58_items.csv", keep_default_na=False, dtype={"item_id": str}); cc = {}
    bad = 0
    for r in C.to_dict("records"):
        for q in ["q1", "q2"]:
            l = json.loads(r[f"{q}_채점"]); a, b = l.count("정답"), l.count("오답"); s = a / (a + b) if a + b else ""
            if (s == "" and r[f"{q}_점수"] != "") or (s != "" and abs(float(r[f"{q}_점수"]) - s) > 1e-9): bad += 1
    xt = C.groupby(["집단", "출신", "인코딩 판정"]).size().to_dict()
    json.dump({"checks": checks, "점수 재계산 불일치": bad, "교차표": {str(k): int(v) for k, v in xt.items()}, "첫 토큰이 글자 비율": float(C["첫 토큰이 글자"].astype(int).sum() / (4 * len(C)))}, open(f"{OUT}/score_checks.json", "w"), ensure_ascii=False, indent=1)
    print(open(f"{OUT}/step58_summary.md", encoding="utf-8").read().split("## 6.")[0]); print(checks, "점수 불일치", bad)
