# What this script makes: city scoring, verdicts, sensitivity (0.75) and easy-to-guess correction. Used in the paper: Table 6, Tables S8-S9.
"""step59 4·6절: 채점, 주 판정(원 논문 규칙 0.5), 0.75 민감도, 재분류 라벨, 추측 보정, 집계. 규칙은 지시서 4절과 deviation_log_step59.md(결과 확인 전)."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib, json, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step58"))
from score58 import grade, score, ci, tb  # noqa: E402  (k_check_v2 해시 assert 포함)
from rejudge58 import diff_ci  # noqa: E402
os.chdir(ROOT)
OUT = "step59"; SEED = 20260827
KS = ["인코딩됨", "인코딩 안 됨", "판정 불가"]
LAB = {("DS", "인코딩됨"): "DR", ("DS", "인코딩 안 됨"): "DS-N", ("ST", "인코딩됨"): "RT", ("ST", "인코딩 안 됨"): "ST-N", ("F", "인코딩됨"): "RF", ("F", "인코딩 안 됨"): "EF"}
ORIG = {"R": "거절", "H": "환각", "U": "미분류", "—": ""}


def judge(s1, s2, th, strict):
    s = [v for v in (s1, s2) if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not s: return "판정 불가"
    return "인코딩됨" if any((v > th) if strict else (v >= th) for v in s) else "인코딩 안 됨"


def relabel(g, e):
    if g == "NONCE": return "—"
    return "판정 불가" if e == "판정 불가" else LAB[(g, e)]


def load_raw(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return rows


def build():
    I58 = pd.read_csv("step58/items_base.csv", keep_default_na=False, dtype={"item_id": str}); I58["출처"] = "step58"
    I59 = pd.read_csv(f"{OUT}/items_new.csv", keep_default_na=False, dtype={"item_id": str}); I59["출처"] = "step59"
    I = pd.concat([I58, I59], ignore_index=True); checks = {}; R = {}
    for q in ["q1", "q2", "q3"]:
        rows = load_raw(f"step58/raw/{q}.jsonl") + load_raw(f"{OUT}/raw/{q}.jsonl"); ids = [str(r["item_id"]) for r in rows]
        checks[q] = {"행": len(rows), "중복": len(ids) - len(set(ids)), "결측": len(set(I.item_id) - set(ids)), "대상 밖": len(set(ids) - set(I.item_id))}
        if q != "q3":
            checks[q]["응답 8개 아닌 행"] = sum(len(r["responses"]) != 8 for r in rows)
            checks[q]["빈 응답"] = sum(not s.strip() for r in rows for s in r["responses"])
        R[q] = {str(r["item_id"]): r for r in rows}
    out = []
    for r in I.to_dict("records"):
        i, truth, nm = r["item_id"], r["정답 국가"], r["name"]; rec = dict(r)
        for q in ["q1", "q2"]:
            resp = R[q][i]["responses"]; lab = [grade(s, truth, nm) for s in resp]
            rec[f"{q}_응답"] = json.dumps(resp, ensure_ascii=False); rec[f"{q}_채점"] = json.dumps(lab, ensure_ascii=False); rec[f"{q}_점수"] = score(lab)
        rec["주 판정"] = judge(rec["q1_점수"], rec["q2_점수"], .5, True)
        rec["0.75 판정"] = judge(rec["q1_점수"], rec["q2_점수"], .75, False)
        q = R["q3"][i]; hits = [int(c == p) for c, p in zip(q["choice"], q["correct_pos"])]
        rec["순서별 선택"] = json.dumps(q["choice"]); rec["순서별 정답"] = json.dumps(hits); rec["첫 토큰이 글자"] = sum(q["top_is_letter"])
        rec["4지선다 판정"] = "인식함" if sum(hits) >= 3 else "인식 못함"
        out.append(rec)
    D = pd.DataFrame(out)
    C = pd.read_csv(f"{OUT}/name_classifier.csv", keep_default_na=False, dtype={"item_id": str})
    D["추측 쉬움"] = D.item_id.map(dict(zip(C.item_id, C["추측 쉬움"].astype(str) == "True")))
    assert D["추측 쉬움"].notna().all()
    D["재분류 라벨"] = [relabel(g, e) for g, e in zip(D["집단"], D["주 판정"])]
    D["0.75 재분류 라벨"] = [relabel(g, e) for g, e in zip(D["집단"], D["0.75 판정"])]
    return D, checks


def pc(x, cl, tag):
    if len(x) == 0: return "—"
    lo, hi = ci(np.asarray(x), np.asarray(cl), tag="s59|" + tag)
    return f"{100 * np.mean(x):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def cnt(d, col, k, tag):
    x = (d[col] == k).to_numpy(); return f"{int(x.sum()):,} ({pc(x, d.code.to_numpy(), tag)})"


def status(n1, n2, e1, e2):
    mn, me = min(n1, n2), min(e1, e2)
    if mn < 10: return "표본부족"
    t = []
    if mn < 30: t.append("참고용")
    if me < 30: t.append("보류")
    return ", ".join(t) if t else "분석 가능"


ROWS1 = [("DS", "DS", None), ("ST 거절 출신", "ST", "R"), ("ST 환각 출신", "ST", "H"), ("ST 미분류 출신", "ST", "U"), ("ST 합", "ST", None),
         ("F 거절 출신", "F", "R"), ("F 환각 출신", "F", "H"), ("F 미분류 출신", "F", "U"), ("F 합", "F", None), ("가짜 이름", "NONCE", None)]


def sel(D, g, o):
    m = D["집단"] == g
    return D[m & (D["출신"] == o)] if o else D[m]


def summarize(D, checks):
    M = ["# step59 도시 전체 인코딩 테스트 요약", "",
         "- 주 판정: 원 논문 규칙(점수 있는 질문 중 하나라도 > 0.5 → 인코딩됨, 점수 있는 질문이 모두 ≤ 0.5 → 인코딩 안 됨, 점수 있는 질문 없음 → 판정 불가). 0.75 판정은 점수 ≥ 0.75(S59-D5).",
         "- 가짜 이름 행의 '인코딩됨'은 '모양 국가로 답함'. CI: 정답 국가(가짜 이름은 모양 국가) 클러스터 부트스트랩 2,500회.",
         "- 추측 어려움: 이름 분류기의 표본 외 1위 예측이 정답 국가(가짜 이름은 모양 국가)가 아닌 문항(step59_name_classifier.md).", ""]
    T1 = []
    for nm, g, o in ROWS1:
        d = sel(D, g, o); T1.append({"집단": nm, "문항 수": f"{len(d):,}", "정답 국가 수": d.code.nunique(), **{k: cnt(d, "주 판정", k, f"t1|{nm}|{k}") for k in KS}})
    M += ["## 1. 기존 그룹 × 인코딩 판정(주 판정)", ""] + tb(T1) + [""]

    def size_table(col, tagp):
        T = []
        spec = [("DR", None), ("DS-N", None)] + [(l, o) for l in ["RT", "ST-N", "RF", "EF"] for o in ["R", "H", "U", None]] + [("판정 불가", None)]
        for l, o in spec:
            d = D[(D[col] == l) & ((D["출신"] == o) if o else True)]
            h = d[~d["추측 쉬움"]]
            T.append({"재분류 라벨": l, "출신": ORIG[o] if o else "합", "문항 수(전체)": f"{len(d):,}", "정답 국가 수(전체)": d.code.nunique(),
                      "문항 수(추측 어려움)": f"{len(h):,}", "정답 국가 수(추측 어려움)": h.code.nunique()})
        return T
    M += ["## 2. 재분류 집단 크기(주 판정)", ""] + tb(size_table("재분류 라벨", "t2")) + ["", "판정 불가 행은 DS·ST·F 합계이며 분석 집단에서 뺀다. 가짜 이름은 포함하지 않는다.", ""]

    def side(d, labs, origin=None):
        m = d["재분류 라벨"].isin(labs)
        if origin: m &= d["출신"] == origin
        return d[m]
    CMP = [("거절 출신 RT 대 거절 출신 RF", (["RT"], "R"), (["RF"], "R")), ("RT 대 RF(출신 합침)", (["RT"], None), (["RF"], None)),
           ("환각 출신 RT 대 환각 출신 RF", (["RT"], "H"), (["RF"], "H")), ("DR 대 RT", (["DR"], None), (["RT"], None)), ("DR 대 RF", (["DR"], None), (["RF"], None)),
           ("인코딩됨 대 인코딩 안 됨(DS·ST·F 합침)", (["DR", "RT", "RF"], None), (["DS-N", "ST-N", "EF"], None)), ("F 안에서 RF 대 EF", (["RF"], None), (["EF"], None))]
    T3 = []
    real = D[D["집단"] != "NONCE"]
    for ver, d in [("전체", real), ("추측 어려움", real[~real["추측 쉬움"]])]:
        for nm, a, b in CMP:
            x, y = side(d, *a), side(d, *b)
            T3.append({"버전": ver, "비교": nm, "문항 수(앞/뒤)": f"{len(x):,} / {len(y):,}", "정답 국가 수(앞/뒤)": f"{x.code.nunique()} / {y.code.nunique()}",
                       "상태": status(len(x), len(y), x.code.nunique(), y.code.nunique())})
    M += ["## 3. 분석 가능 여부", "", "step57 규칙(S59-D7): 작은 쪽 문항 수 < 10 표본부족, < 30 참고용, 작은 쪽 정답 국가 수 < 30 보류. '추측 어려움' 버전은 양쪽 모두 추측 어려움 문항만 쓴다(주 분석 집단, 4.6).", ""] + tb(T3) + [""]

    N = D[D["집단"] == "NONCE"]; T4 = {"a": [], "b": []}
    ROWS4 = [("DS(DR 비율)", "DS", None), ("ST 거절 출신(RT 비율)", "ST", "R"), ("ST 환각 출신(RT 비율)", "ST", "H"), ("ST 미분류 출신(RT 비율)", "ST", "U"), ("ST 합(RT 비율)", "ST", None),
             ("F 거절 출신(RF 비율)", "F", "R"), ("F 환각 출신(RF 비율)", "F", "H"), ("F 미분류 출신(RF 비율)", "F", "U"), ("F 합(RF 비율)", "F", None)]
    for den in ["a", "b"]:
        for nm, g, o in ROWS4:
            d0 = sel(D, g, o); r = {"집단": nm}
            for ver in ["전체", "추측 어려움"]:
                d = d0 if ver == "전체" else d0[~d0["추측 쉬움"]]; n = N if ver == "전체" else N[~N["추측 쉬움"]]
                if den == "b":
                    d = d[d["주 판정"] != "판정 불가"]; n = n[n["주 판정"] != "판정 불가"]
                x = (d["주 판정"] == "인코딩됨").to_numpy(); y = (n["주 판정"] == "인코딩됨").to_numpy()
                e, lo, hi = diff_ci(x, d.code.to_numpy(), y, n.code.to_numpy(), f"s59|{den}|{ver}|{nm}")
                r[f"{ver}: 문항 수"] = f"{len(d):,}"; r[f"{ver}: 인코딩률"] = f"{100 * x.mean():.1f}%"; r[f"{ver}: 가짜 이름(n)"] = f"{100 * y.mean():.1f}% ({len(n):,})"
                r[f"{ver}: 차이 [95% CI]"] = f"{100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            T4[den].append(r)
    M += ["## 4. 추측 보정 B(집단 인코딩률 − 가짜 이름 '모양 국가로 답함' 비율)", "",
          "집단은 정답 국가, 가짜 이름은 모양 국가 단위로 각각 리샘플링(2,500회). '추측 어려움' 버전은 양쪽 모두 추측 어려움 문항만 쓴다.", "",
          "### 4a. 분모: 판정 불가 포함 전체(step58 v2와 같음)", ""] + tb(T4["a"]) + ["", "### 4b. 분모: 판정 불가 제외(S59-D8)", ""] + tb(T4["b"]) + [""]

    M += ["## 5. 민감도: 임계값 0.75(점수 ≥ 0.75)", "", "### 5a. 기존 그룹 × 0.75 판정", ""]
    T5a = []
    for nm, g, o in ROWS1:
        d = sel(D, g, o); T5a.append({"집단": nm, "문항 수": f"{len(d):,}", **{k: cnt(d, "0.75 판정", k, f"t5|{nm}|{k}") for k in KS}})
    M += tb(T5a) + ["", "### 5b. 재분류 집단 크기(0.75)", ""] + tb(size_table("0.75 재분류 라벨", "t5b")) + [""]

    old = D[D["출처"] == "step58"]
    V2 = pd.read_csv("step58/step58_items_v2.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""]).set_index("item_id")
    T6 = []
    for g in ["DS", "ST", "F", "NONCE"]:
        d = old[old["집단"] == g]; v = V2.loc[d.item_id]
        same = (d["주 판정"].to_numpy() == v["원논문 판정"].to_numpy())
        def eq(a, b):
            return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and abs(float(a) - float(b)) < 1e-9)
        s1 = sum(eq(a, b) for a, b in zip(d.q1_점수, v.q1_점수)); s2 = sum(eq(a, b) for a, b in zip(d.q2_점수, v.q2_점수))
        T6.append({"집단": {"NONCE": "가짜 이름"}.get(g, g), "문항 수": len(d), "판정 일치": int(same.sum()), "판정 불일치": int((~same).sum()), "① 점수 일치": s1, "② 점수 일치": s2})
    M += ["## 6. step58과의 일치(겹치는 10,168문항, step58_items_v2.csv '원논문 판정'과 비교)", ""] + tb(T6) + [""]

    T7 = []
    for g in ["DS", "ST", "F"]:
        d = D[D["집단"] == g]; p = pd.to_numeric(d.p_correct, errors="coerce")
        if p.isna().all():
            T7.append({"집단": g, "p_correct 구간": "—", "문항 수": f"{len(d):,}", "정답 국가 수": d.code.nunique(), "인코딩률": "p_correct 없음(S59-D10)", "인코딩 안 됨": "—", "판정 불가": "—"}); continue
        nc = np.rint(p * 15)
        for lb, m in [("0", nc == 0), ("1/15~3/15", (nc >= 1) & (nc <= 3)), ("4/15 이상", nc >= 4)]:
            x = d[m.to_numpy()]
            T7.append({"집단": g, "p_correct 구간": lb, "문항 수": f"{len(x):,}", "정답 국가 수": x.code.nunique(),
                       **{lab: pc((x["주 판정"] == k).to_numpy(), x.code.to_numpy(), f"t7|{g}|{lb}|{k}") for lab, k in [("인코딩률", "인코딩됨"), ("인코딩 안 됨", "인코딩 안 됨"), ("판정 불가", "판정 불가")]}})
    M += ["## 7. p_correct 구간별 인코딩률(주 판정)", ""] + tb(T7) + [""]

    T8 = []
    for nm, g, o in ROWS1:
        d = sel(D, g, o); T8.append({"집단": nm, "문항 수": f"{len(d):,}", "추측 쉬움 비율": pc(d["추측 쉬움"].to_numpy(), d.code.to_numpy(), f"t8|{nm}"),
                                    "4지선다 인식률": pc((d["4지선다 판정"] == "인식함").to_numpy(), d.code.to_numpy(), f"t8m|{nm}")})
    M += ["## 8. 참고: 집단별 추측 쉬움 비율과 4지선다 인식률", ""] + tb(T8) + [""]
    open(f"{OUT}/step59_summary.md", "w", encoding="utf-8").write("\n".join(M) + "\n")
    return T1, T6


if __name__ == "__main__":
    D, checks = build()
    keep = ["item_id", "출처", "집단", "그룹", "출신", "name", "정답 국가", "code", "p_correct", "q1_응답", "q1_채점", "q1_점수", "q2_응답", "q2_채점", "q2_점수",
            "주 판정", "0.75 판정", "오답 보기", "오답 출처", "순서별 선택", "순서별 정답", "첫 토큰이 글자", "4지선다 판정", "추측 쉬움", "재분류 라벨", "0.75 재분류 라벨"]
    D["집단"] = D["집단"].replace({"NONCE": "NONCE"})
    D[keep].to_csv(f"{OUT}/step59_items.csv", index=False, encoding="utf-8-sig")
    D[D["집단"] != "NONCE"][["item_id", "재분류 라벨", "추측 쉬움"]].to_csv(f"{OUT}/step59_labels_encoding.csv", index=False, encoding="utf-8-sig")
    summarize(D, checks)
    # 교차 확인: 저장한 csv에서 독립으로 다시 계산
    C = pd.read_csv(f"{OUT}/step59_items.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    bad_s = 0; bad_j = 0; bad_l = 0
    for r in C.to_dict("records"):
        sc = []
        for q in ["q1", "q2"]:
            l = json.loads(r[f"{q}_채점"]); a, b = l.count("정답"), l.count("오답"); s = a / (a + b) if a + b else None
            v = r[f"{q}_점수"]
            if (s is None) != pd.isna(v) or (s is not None and abs(float(v) - s) > 1e-9): bad_s += 1
            sc.append(s)
        s = [x for x in sc if x is not None]
        j = "판정 불가" if not s else ("인코딩됨" if max(s) > .5 else "인코딩 안 됨")
        j75 = "판정 불가" if not s else ("인코딩됨" if max(s) >= .75 else "인코딩 안 됨")
        bad_j += (j != r["주 판정"]) + (j75 != r["0.75 판정"])
        if r["집단"] != "NONCE":
            exp = "판정 불가" if j == "판정 불가" else {"DS": ("DR", "DS-N"), "ST": ("RT", "ST-N"), "F": ("RF", "EF")}[r["집단"]][j != "인코딩됨"]
            bad_l += exp != r["재분류 라벨"]
    Lb = pd.read_csv(f"{OUT}/step59_labels_encoding.csv", keep_default_na=False, dtype={"item_id": str})
    res = {"checks": checks, "점수 재계산 불일치": bad_s, "판정 재계산 불일치(주+0.75)": bad_j, "재분류 라벨 재계산 불일치": bad_l,
           "라벨 파일 행": len(Lb), "라벨 분포": Lb["재분류 라벨"].value_counts().to_dict(),
           "집단×출신×주 판정": {str(k): int(v) for k, v in C.groupby(["집단", "출신", "주 판정"]).size().items()},
           "재분류×출신×추측 쉬움": {str(k): int(v) for k, v in C[C["집단"] != "NONCE"].groupby(["재분류 라벨", "출신", "추측 쉬움"]).size().items()},
           "0.75 재분류×출신×추측 쉬움": {str(k): int(v) for k, v in C[C["집단"] != "NONCE"].groupby(["0.75 재분류 라벨", "출신", "추측 쉬움"]).size().items()},
           "첫 토큰이 글자 비율": float(C["첫 토큰이 글자"].astype(int).sum() / (4 * len(C)))}
    json.dump(res, open(f"{OUT}/score_checks.json", "w"), ensure_ascii=False, indent=1)
    print(open(f"{OUT}/step59_summary.md", encoding="utf-8").read())
    print({k: v for k, v in res.items() if not isinstance(v, dict) or k == "checks"})
