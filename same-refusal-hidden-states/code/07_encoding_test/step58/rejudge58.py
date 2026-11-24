# What this script makes: applies the 0.5 decision rule of Calderon et al. to the stored city scores. Used in the paper: Table 6.
"""step58 재판정(S58-D12, 결과 확인 후): 기존 응답 채점과 질문 점수는 그대로 두고 판정 규칙만 원 논문(Calderon et al.) 규칙으로 다시 적용.
입력은 step58_items.csv와 items_base.csv(클러스터 코드)만 사용. 새 생성 없음. 기존 산출물은 덮어쓰지 않는다."""
import hashlib, json, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from score58 import ci, pc, tb, GROUPS  # noqa: E402  (부트스트랩 함수 그대로 재사용)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
KS = ["인코딩됨", "인코딩 안 됨", "판정 불가"]


def paper_rule(s1, s2):
    s = [v for v in (s1, s2) if pd.notna(v)]
    if not s: return "판정 불가"
    return "인코딩됨" if any(v > .5 for v in s) else "인코딩 안 됨"


def q1_rule(s1):
    if pd.isna(s1): return "판정 불가"
    return "인코딩됨" if s1 > .5 else "인코딩 안 됨"


def diff_ci(x, cx, y, cy, tag, B=2500):
    """집단 비율 - 가짜 이름 비율. 두 집단을 각자의 클러스터(정답 국가 / 모양 국가)로 독립 리샘플링."""
    rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"step58|diff|{tag}".encode()).digest()[:4], "big"))
    def prep(v, c):
        v = np.asarray(v, float); u = np.unique(c); m = [np.where(c == k)[0] for k in u]
        return np.array([v[i].sum() for i in m]), np.array([len(i) for i in m])
    Sx, Nx = prep(x, cx); Sy, Ny = prep(y, cy); out = []
    for _ in range(B):
        a = rng.randint(0, len(Sx), len(Sx)); b = rng.randint(0, len(Sy), len(Sy))
        out.append(Sx[a].sum() / Nx[a].sum() - Sy[b].sum() / Ny[b].sum())
    return np.mean(x) - np.mean(y), np.percentile(out, 2.5), np.percentile(out, 97.5)


def cnt(d, col, k, tag):
    x = (d[col] == k).to_numpy(); return f"{int(x.sum()):,} ({pc(x, d.cluster.to_numpy(), tag)})"


if __name__ == "__main__":
    D = pd.read_csv("step58_items.csv", dtype={"item_id": str}, keep_default_na=False, na_values=[""])
    base = pd.read_csv("items_base.csv", dtype={"item_id": str}, keep_default_na=False)
    D["cluster"] = D.item_id.map(dict(zip(base.item_id, base.code))).to_numpy()
    assert D.cluster.notna().all() and len(D) == 10168
    D["원논문 판정"] = [paper_rule(a, b) for a, b in zip(D.q1_점수, D.q2_점수)]
    D["①만 판정"] = [q1_rule(a) for a in D.q1_점수]
    D.drop(columns=["cluster"]).rename(columns={"인코딩 판정": "사전규칙 판정"}).to_csv("step58_items_v2.csv", index=False, encoding="utf-8-sig")

    M = ["# step58 재판정 요약(v2, 원 논문 규칙)", "",
         "응답 채점과 질문 점수는 step58_items.csv 그대로이며 판정 규칙만 바꿨다(S58-D12, 결과 확인 후 변경). 사전 규칙 결과는 step58_summary.md에 그대로 보존.", "",
         "- 사전 규칙: ① 또는 ② 점수 > 0.5 → 인코딩됨, 둘 다 점수 있고 ≤ 0.5 → 인코딩 안 됨, 그 외 판정 불가",
         "- 원 논문 규칙: 점수 있는 질문만 사용. 하나라도 > 0.5 → 인코딩됨, 점수 있는 질문이 있고 모두 ≤ 0.5 → 인코딩 안 됨, 점수 있는 질문 없음 → 판정 불가",
         "- ①만: ① 점수 > 0.5 → 인코딩됨, ≤ 0.5 → 인코딩 안 됨, 점수 없음 → 판정 불가",
         "- 가짜 이름 행의 '인코딩됨'은 '모양 국가로 답함'. CI: 정답 국가(가짜 이름은 모양 국가) 클러스터 부트스트랩 2,500회.", ""]

    T1 = []
    for nm, f in GROUPS:
        d = D[f(D)]; r = {"집단": nm, "문항 수": len(d)}
        for k in KS: r[f"사전: {k}"] = cnt(d, "인코딩 판정", k, nm + k)  # 기존 summary와 같은 tag → 같은 CI
        for k in KS: r[f"원논문: {k}"] = cnt(d, "원논문 판정", k, "v2p|" + nm + k)
        T1.append(r)
    M += ["## 1. 집단별 결과: 사전 규칙과 원 논문 규칙", ""] + tb(T1) + [""]

    F = D[D["집단"] == "F"]; T2 = []
    for nm, m in [("F 전체", F.index == F.index), ("거절 출신", F["출신"] == "R"), ("환각 출신", F["출신"] == "H"), ("미분류 출신", F["출신"] == "U")]:
        d = F[m]; T2.append({"구분": nm, "문항 수": len(d), **{lab: cnt(d, "원논문 판정", k, "v2f|" + nm + k) for lab, k in
                            [("인코딩됨(Recall Failure 쪽)", "인코딩됨"), ("인코딩 안 됨(Encoding Failure 쪽)", "인코딩 안 됨"), ("판정 불가", "판정 불가")]}})
    M += ["## 2. F 7,668개 나누기(원 논문 규칙)", ""] + tb(T2) + [""]

    T3 = []
    for nm, f in GROUPS:
        d = D[f(D)]; T3.append({"집단": nm, "문항 수": len(d), **{k: cnt(d, "①만 판정", k, "v2q1|" + nm + k) for k in KS}})
    M += ["## 3. ①만 사용한 판정", ""] + tb(T3) + [""]

    NN = D[D["집단"] == "NONCE"]; T4 = []
    for nm, f in GROUPS[:-1]:
        d = D[f(D)]; r = {"집단": nm}
        for lab, col in [("원 논문 규칙", "원논문 판정"), ("①만", "①만 판정")]:
            x = (d[col] == "인코딩됨").to_numpy(); y = (NN[col] == "인코딩됨").to_numpy()
            e, lo, hi = diff_ci(x, d.cluster.to_numpy(), y, NN.cluster.to_numpy(), nm + col)
            r[f"{lab}: 집단 인코딩률"] = f"{100 * x.mean():.1f}%"; r[f"{lab}: 가짜 이름 비율"] = f"{100 * y.mean():.1f}%"
            r[f"{lab}: 차이 [95% CI]"] = f"{100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        T4.append(r)
    M += ["## 4. 추측률 비교(집단 인코딩률 − 가짜 이름 '모양 국가' 비율)", ""] + tb(T4) + ["",
          "CI: 집단은 정답 국가, 가짜 이름은 모양 국가 단위로 각각 독립 리샘플링해 차이를 계산(2,500회). 비율의 분모는 판정 불가를 포함한 전체 문항 수.", ""]

    T5 = []
    for g in ["F", "ST"]:
        d = D[D["집단"] == g]; nc = np.rint(pd.to_numeric(d.p_correct) * 15)
        for lb, m in [("0", nc == 0), ("1/15~3/15", (nc >= 1) & (nc <= 3)), ("4/15 이상", nc >= 4)]:
            x = d[m.to_numpy()]
            T5.append({"집단": g, "p_correct 구간": lb, "문항 수": len(x), "정답 국가 수": x.cluster.nunique(),
                       "인코딩률(사전 규칙)": pc((x["인코딩 판정"] == "인코딩됨").to_numpy(), x.cluster.to_numpy(), g + lb),
                       "인코딩률(원 논문 규칙)": pc((x["원논문 판정"] == "인코딩됨").to_numpy(), x.cluster.to_numpy(), "v2pc|" + g + lb),
                       "인코딩 안 됨(원 논문 규칙)": pc((x["원논문 판정"] == "인코딩 안 됨").to_numpy(), x.cluster.to_numpy(), "v2pcn|" + g + lb),
                       "판정 불가(원 논문 규칙)": pc((x["원논문 판정"] == "판정 불가").to_numpy(), x.cluster.to_numpy(), "v2pcu|" + g + lb)})
    M += ["## 5. p_correct 구간별 결과(원 논문 규칙)", ""] + tb(T5) + [""]

    T6 = []
    for nm, f in GROUPS + [("전체", lambda d: d.index == d.index)]:
        d = D[f(D)]; r = {"집단": nm, "문항 수": len(d)}
        for a in KS:
            for b in KS:
                if a != b: r[f"{a} → {b}"] = int(((d["인코딩 판정"] == a) & (d["원논문 판정"] == b)).sum())
        r["변경 없음"] = int((d["인코딩 판정"] == d["원논문 판정"]).sum()); T6.append(r)
    M += ["## 6. 판정이 바뀐 문항 수(사전 규칙 → 원 논문 규칙)", ""] + tb(T6) + [""]
    open("step58_summary_v2.md", "w", encoding="utf-8").write("\n".join(M) + "\n")

    # 교차 확인: 저장한 v2 csv에서 점수로 판정을 다시 계산하고 개수를 다시 센다
    C = pd.read_csv("step58_items_v2.csv", dtype={"item_id": str}, keep_default_na=False, na_values=[""])
    chk = {"행": len(C), "사전규칙 판정이 step58_items.csv와 다른 행": int((C["사전규칙 판정"].to_numpy() != D["인코딩 판정"].to_numpy()).sum())}
    def indep(s1, s2):
        a = None if pd.isna(s1) else float(s1) > .5; b = None if pd.isna(s2) else float(s2) > .5
        if a is None and b is None: return "판정 불가"
        return "인코딩됨" if (a or b) else "인코딩 안 됨"
    chk["원논문 판정 재계산 불일치"] = int(sum(indep(a, b) != c for a, b, c in zip(C.q1_점수, C.q2_점수, C["원논문 판정"])))
    chk["①만 판정 재계산 불일치"] = int(sum((("판정 불가" if pd.isna(a) else ("인코딩됨" if float(a) > .5 else "인코딩 안 됨")) != c) for a, c in zip(C.q1_점수, C["①만 판정"])))
    chk["원논문 집계"] = {str(k): int(v) for k, v in C.groupby(["집단", "출신", "원논문 판정"]).size().items()}
    chk["①만 집계"] = {str(k): int(v) for k, v in C.groupby(["집단", "출신", "①만 판정"]).size().items()}
    chk["전이"] = {str(k): int(v) for k, v in C.groupby(["사전규칙 판정", "원논문 판정"]).size().items()}
    # 원 논문 규칙에서 '인코딩됨'은 사전 규칙과 정의가 같으므로 개수가 같아야 한다
    chk["인코딩됨 개수 사전=원논문"] = bool(((C["사전규칙 판정"] == "인코딩됨") == (C["원논문 판정"] == "인코딩됨")).all())
    json.dump(chk, open("rejudge_checks.json", "w"), ensure_ascii=False, indent=1)
    print(open("step58_summary_v2.md", encoding="utf-8").read()); print(json.dumps({k: v for k, v in chk.items() if not isinstance(v, dict)}, ensure_ascii=False))
