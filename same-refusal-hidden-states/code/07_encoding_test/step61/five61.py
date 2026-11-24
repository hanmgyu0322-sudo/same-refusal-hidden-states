# What this script makes: five-domain encoding summary (step61_five_domain_summary.md). Used in the paper: Table 6.
"""step61 6절 표 8: 5개 도메인 종합. 도시 = step59_items.csv(+ step59_minresp_v2.csv), 음악 = step60 v3b 최종, 강·공항·영화 = step61. 값은 각 파일에서 다시 읽어 계산(S61-D14)."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step61")); sys.path.insert(0, os.path.join(ROOT, "step60")); sys.path.insert(0, os.path.join(ROOT, "step58"))
import lib61 as L  # noqa: E402
import score60 as S6  # noqa: E402
from rejudge58 import diff_ci  # noqa: E402
from score58 import tb  # noqa: E402
os.chdir(ROOT)
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
B = lambda s: s.astype(str).eq("True")


def load():
    """도메인별 표준 열: 집단, 출신, cluster, 판정, 라벨, 최소판정, 최소라벨, 추측쉬움, 제목중복, 사전확률(음악·영화), 가짜는 집단 NONCE."""
    out, src = {}, {}
    C = pd.read_csv("step59/step59_items.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""]); Cm = pd.read_csv("step59/step59_minresp_v2.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    assert (C.item_id.to_numpy() == Cm.item_id.to_numpy()).all()
    out["도시"] = pd.DataFrame({"집단": C["집단"], "출신": C["출신"], "cluster": C["code"], "판정": C["주 판정"], "라벨": C["재분류 라벨"], "최소판정": Cm["최소응답 판정"], "최소라벨": Cm["최소응답 재분류 라벨"],
                              "추측쉬움": B(C["추측 쉬움"]), "제목중복": False, "사전확률": np.nan})
    src["도시"] = ["step59/step59_items.csv", "step59/step59_minresp_v2.csv", "step59/step59_labels_encoding.csv"]
    M = pd.read_csv("step60/step60_items_v3b.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""]); N = pd.read_csv("step60/step60_nonce_titles_v3b.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
    m = pd.DataFrame({"집단": M["집단"], "출신": M["출신"], "cluster": M["정답 아티스트"].map(L.dc.normalize_name), "판정": M["주 판정_v3b"], "라벨": M["재분류 라벨_v3b"], "최소판정": M["최소응답 판정_v3b"],
                      "최소라벨": M["최소응답 재분류 라벨_v3b"], "추측쉬움": B(M["추측 쉬움_v3b"]), "제목중복": B(M["제목 중복"]), "사전확률": M["정답 아티스트 사전 확률_v3b"].astype(float)})
    n = pd.DataFrame({"집단": "NONCE", "출신": "—", "cluster": N.item_id, "판정": N["일관성 판정_v3b"], "라벨": "—", "최소판정": N["일관성 판정 최소응답_v3b"], "최소라벨": "—", "추측쉬움": False, "제목중복": False, "사전확률": np.nan})
    out["음악"] = pd.concat([m, n], ignore_index=True); src["음악"] = ["step60/step60_items_v3b.csv", "step60/step60_nonce_titles_v3b.csv", "step60/step60_labels_encoding_v3b.csv"]
    for d in L.DOMS:
        I = pd.read_csv(f"step61/step61_items_{d}.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""]); N = pd.read_csv(f"step61/step61_nonce_{d}.csv", keep_default_na=False, dtype={"item_id": str}, na_values=[""])
        cl = I["정답"].map(L.dc.normalize_name) if d == "movie" else I["code"]
        x = pd.DataFrame({"집단": I["집단"], "출신": I["출신"], "cluster": cl, "판정": I["주 판정"], "라벨": I["재분류 라벨"], "최소판정": I["최소응답 판정"], "최소라벨": I["최소응답 재분류 라벨"],
                          "추측쉬움": B(I["추측 쉬움"]), "제목중복": B(I["제목 중복"]), "사전확률": I["정답 사전 확률"].astype(float) if "정답 사전 확률" in I else np.nan})
        y = pd.DataFrame({"집단": "NONCE", "출신": "—", "cluster": N.item_id if d == "movie" else N["code"], "판정": N["주 판정"], "라벨": "—", "최소판정": N["최소응답 판정"], "최소라벨": "—",
                          "추측쉬움": B(N["추측 쉬움"]) if d != "movie" else False, "제목중복": False, "사전확률": np.nan})
        out[L.KOR[d]] = pd.concat([x, y], ignore_index=True); src[L.KOR[d]] = [f"step61/step61_items_{d}.csv", f"step61/step61_nonce_{d}.csv", "step61/step61_labels_encoding.csv"]
    return out, src


DOM5 = ["도시", "강", "공항", "음악", "영화"]
TXT = {"도시": "geo", "강": "geo", "공항": "geo", "음악": "person", "영화": "person"}
GR = [("DS", "DS", None), ("ST 거절", "ST", "R"), ("ST 환각", "ST", "H"), ("ST 미분류", "ST", "U"), ("ST 합", "ST", None), ("F 거절", "F", "R"), ("F 환각", "F", "H"), ("F 미분류", "F", "U"), ("F 합", "F", None)]


def sel(D, g, o):
    m = D["집단"] == g
    return D[m & (D["출신"] == o)] if o else D[m]


def mainrange(D):
    return D[~D["추측쉬움"] & ~D["제목중복"]]


if __name__ == "__main__":
    A, SRC = load()
    M = ["# step61 5개 도메인 종합", "", "도시는 step59, 음악은 step60 v3b 최종, 강·공항·영화는 step61 값을 각 파일에서 다시 읽어 계산했다(8e).",
         "- 주 분석 집단(4.6): 도시·강·공항은 추측 어려움, 음악·영화는 제목 중복 제외 + 추측 어려움, 판정 불가 제외.",
         "- 주 판정은 원 논문 규칙. CI: 정답 개체 클러스터 부트스트랩 2,500회.", ""]
    T = []
    for nm, g, o in GR:
        r = {"집단": nm}
        for dn in DOM5:
            x = sel(mainrange(A[dn]), g, o); x = x[x["판정"] != "판정 불가"]
            r[dn] = f"{S6.pc((x['판정'] == '인코딩됨').to_numpy(), x.cluster.to_numpy(), f'f8a|{dn}|{nm}')} (n={len(x):,})" if len(x) else "—"
        T.append(r)
    M += ["## 8a. 도메인 × 기존 그룹 인코딩됨 비율(주 분석 집단)", "", "칸: 인코딩됨 비율 [95% CI] (n = 판정 불가를 뺀 주 분석 집단 문항 수).", ""] + tb(T) + [""]
    T = []
    for dn in DOM5:
        for vn, f in [("전체", lambda x: x), ("주 분석 범위", mainrange)]:
            for on, o in [("거절", "R"), ("환각", "H"), ("미분류", "U"), ("합", None)]:
                x = sel(f(A[dn]), "F", o); n = len(x)
                r = {"도메인": dn, "범위": vn, "출신": on, "F 문항": f"{n:,}"}
                for l in ["RF", "EF", "판정 불가"]:
                    k = int((x["라벨"] == l).sum()); r[l] = f"{k:,} ({100 * k / n:.1f}%)" if n else "—"
                T.append(r)
    M += ["## 8b. 도메인별 F 나누기(주 판정)", "", "'주 분석 범위'는 판정 불가를 빼기 전의 추측 어려움(음악·영화는 + 제목 중복 제외) 문항.", ""] + tb(T) + [""]
    T = []
    for dn in DOM5:
        D = A[dn]; N = D[D["집단"] == "NONCE"]
        for on, o in [("거절", "R"), ("환각", "H"), ("미분류", "U"), ("합", None)]:
            x0 = sel(D, "F", o); r = {"도메인": dn, "F 출신": on}
            for vn, x, n in [("전체", x0, N), ("추측 어려움", x0[~x0["추측쉬움"]], N[~N["추측쉬움"]])]:
                xv = (x["판정"] == "인코딩됨").to_numpy().astype(float)
                if TXT[dn] == "geo":
                    yv = (n["판정"] == "인코딩됨").to_numpy().astype(float); e, lo, hi = diff_ci(xv, x.cluster.to_numpy(), yv, n.cluster.to_numpy(), f"s61|f8c|{dn}|{vn}|{on}")
                    r[f"{vn}: RF 비율 / 대조군"] = f"{100 * xv.mean():.1f}% / {100 * yv.mean():.1f}% (가짜 '모양 국가로 답함')"
                else:
                    yv = (N["판정"] == "인코딩됨").to_numpy().astype(float)
                    ex, e, lo, hi = S6.exp_ci(xv, x.cluster.to_numpy(), x["사전확률"].to_numpy().astype(float), yv, N.cluster.to_numpy(), f"s61|f8c|{dn}|{vn}|{on}")
                    r[f"{vn}: RF 비율 / 대조군"] = f"{100 * xv.mean():.1f}% / {100 * ex:.3f}% (기대 오판정률)"
                r[f"{vn}: n"] = f"{len(x):,}"; r[f"{vn}: 차이 [95% CI]"] = f"{100 * e:+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            T.append(r)
    M += ["## 8c. 도메인별 추측 보정: F 출신별 RF 비율과 대조군 차이", "", "도시·강·공항: RF 비율 − 가짜 이름 '모양 국가로 답함' 비율(diff_ci, 판정 불가 포함 분모, 추측 어려움 버전은 가짜도 추측 어려움만). 음악·영화: RF 비율 − 기대 오판정률(가짜 일관 비율 × 정답 사전 확률 평균, exp_ci). 추측 쉬움 문항이 없는 도메인은 두 버전이 같다.", ""] + tb(T) + [""]
    T = []
    for dn in DOM5:
        D = mainrange(A[dn])
        for jn, lc in [("주 판정", "라벨"), ("최소 응답 3개", "최소라벨")]:
            c = [D[(D[lc] == l) & (D["출신"] == "R")] for l in ["RT", "RF", "EF"]]
            T.append({"도메인": dn, "판정": jn, "거절 출신 RT": f"{len(c[0]):,} / {c[0].cluster.nunique()}", "거절 출신 RF": f"{len(c[1]):,} / {c[1].cluster.nunique()}", "거절 출신 EF": f"{len(c[2]):,} / {c[2].cluster.nunique()}"})
    M += ["## 8d. 도메인별 거절 출신 RT / RF / EF(주 분석 범위, 문항 수 / 정답 개체 수)", ""] + tb(T) + [""]
    M += ["## 8e. 출처 파일과 해시", "", "| 도메인 | 파일 | SHA256 |", "|---|---|---|"]
    for dn in DOM5:
        for p in SRC[dn]: M.append(f"| {dn} | `{p}` | {h(p)} |")
    open("step61/step61_five_domain_summary.md", "w", encoding="utf-8").write("\n".join(M) + "\n"); print("\n".join(M))
