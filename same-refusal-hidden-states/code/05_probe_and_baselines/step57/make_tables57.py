# What this script makes: collects probe results into step57_pairwise.csv, step57_layerwise_all.csv, step57_first_word_composition.csv. Used in the paper: Tables 3-5, S1-S4, Figure 3.
"""step57 표 생성: 작업3(step57_pairwise, step57_first_word_composition) / 작업4(step57_transfer) / 작업5(step57_layerwise_*).
판정 태그는 지시서 §2 사전 규칙만 기계적으로 적용. 값 매니페스트(MANIFEST)를 함께 기록.
사용: python3 step57/make_tables57.py part1|part2|transfer"""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib57 as L  # noqa: E402

RES = "step57/results"
MAN = "step57/results/manifest_rows.jsonl"


def man(target, cell, src, field, val):
    with open(MAN, "a", encoding="utf-8") as f:
        f.write(json.dumps({"target": target, "cell": cell, "source": src, "field": field, "value": str(val)}, ensure_ascii=False) + "\n")


def f3(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def tags(j):
    """§2 사전 규칙. 반환: (태그 목록, 매트릭스 범주)."""
    if "nested" not in j:
        return ["표본부족"], "표본부족"
    t = []; mn = min(j["n_pos"], j["n_neg"]); me = min(j["n_groups_pos"], j["n_groups_neg"])
    if mn < 30: t.append("참고용")
    if me < 30: t.append("판단보류")
    best = best_baseline(j)
    if best[1] is not None and j["nested"]["mean_auc"] - best[1] < 0.05: t.append(f"교란 가능성({best[0]} {j['nested']['mean_auc'] - best[1]:+.3f})")
    v1 = j["v1"]["mean_shuffled_auc"]
    if not (0.45 <= v1 <= 0.55): t.append("V-1 FAIL")
    lo = j["ci"]["cluster_ci"][0]; sig = lo is not None and lo > 0.5
    t.append("유의" if sig else "비유의")
    if me < 30: cat = "보류"
    elif not sig: cat = "비유의"
    elif "V-1 FAIL" in t or mn < 30: cat = "단서"
    elif any(s.startswith("교란") for s in t): cat = "교란"
    else: cat = "유의"
    return t, cat


def best_baseline(j):
    bl = {k: v["auc"] for k, v in j["baseline"].items() if v["auc"] is not None and (k != "popularity" or v["coverage"] >= 0.5)}
    if j.get("first_word_auc") is not None: bl["first_word"] = j["first_word_auc"]
    if not bl: return (None, None)
    k = max(bl, key=bl.get); return (k, bl[k])


def pairwise():
    rows, comp = [], []
    for fmt, tracks in [("C", list(L.TRACKS)), ("Q", L.Q_PRIORITY)]:
        for t in tracks:
            for d in L.DOMS:
                p = f"{RES}/pairwise/{fmt}/{d}__{t}.json"
                if not os.path.exists(p):
                    sk = [s for s in json.load(open(f"{RES}/skipped_tracks.json"))] if os.path.exists(f"{RES}/skipped_tracks.json") else []
                    note = "예상 시간의 3배 초과로 건너뜀" if any(s["domain"] == d and s["track"] == t and s["format"] == fmt for s in sk) else "결과 없음"
                    rows.append({"트랙": t, "비교": L.TRACK_NAME[t], "도메인": L.KR[d], "형식": fmt, "판정 범주": note}); continue
                j = json.load(open(p)); tg, cat = tags(j)
                r = {"트랙": t, "비교": L.TRACK_NAME[t], "도메인": L.KR[d], "형식": fmt, "n 양/음": f"{j['n_pos']}/{j['n_neg']}",
                     "정답 개체 양/음": f"{j['n_groups_pos']}/{j['n_groups_neg']}", "소수 쪽 정답 개체": min(j["n_groups_pos"], j["n_groups_neg"])}
                if "nested" in j:
                    bk, bv = best_baseline(j); ci = j["ci"]["cluster_ci"]
                    v2 = j["v2"]
                    r.update({"AUC": round(j["nested"]["mean_auc"], 4), "CI": f"[{ci[0]:.3f}, {ci[1]:.3f}]", "대표층": j["nested"]["representative_layer"],
                              "V-1": round(j["v1"]["mean_shuffled_auc"], 3), "V-2 길이차 / 매칭 AUC": f"{v2['relative_diff'] * 100:.1f}% / {f3(v2['length_matched_auc'])}",
                              "V-3": f3(j["v3"].get("undersample_mean_auc") if isinstance(j["v3"], dict) else None),
                              "기준선 유명도": f3(j["baseline"]["popularity"]["auc"]), "기준선 표면": f3(j["baseline"]["surface"]["auc"]),
                              "기준선 길이": f3(j["baseline"]["length"]["auc"]), "기준선 첫 단어": f3(j["first_word_auc"]),
                              "최고 기준선": f"{bk} {bv:.3f}" if bk else "—", "프로브−최고 기준선": round(j["nested"]["mean_auc"] - bv, 4) if bv is not None else None,
                              "길이층화(안정만)": f"{f3(j['strata']['length']['auc'])} ({f3(j['strata']['length']['auc_stable_only'])})",
                              "유명도층화(안정만)": f"{f3(j['strata']['popularity']['auc'])} ({f3(j['strata']['popularity'].get('auc_stable_only'))})"})
                    fw = f"{RES}/pairwise/{fmt}/{d}__{t}__fw.json"
                    if os.path.exists(fw):
                        z = json.load(open(fw)); s = z.get("fw_strata", {})
                        parts = [f"{k} {f3(v['auc'])}{' ' + str([round(c, 3) for c in v['ci']]) if v.get('ci') else ''} (n {v['n_pos']}/{v['n_neg']}, 개체 {v['ent_pos']}/{v['ent_neg']}{', 불안정' if v.get('unstable') else ''})"
                                 for k, v in s.items() if k != "_summary" and v.get("auc") is not None]
                        r["응답 형태 고정 층화"] = "; ".join(parts) if parts else "양쪽이 함께 있는 첫 단어 층 없음"
                        r["층화 포함 문항 비율"] = f"{100 * s.get('_summary', {}).get('covered_frac', 0):.1f}%"
                    man("step57_pairwise", f"{t}|{d}|{fmt}|AUC", p, "nested.mean_auc", j["nested"]["mean_auc"])
                    man("step57_pairwise", f"{t}|{d}|{fmt}|CI", p, "ci.cluster_ci", ci)
                r["판정 태그"] = "; ".join(tg); r["판정 범주"] = cat
                rows.append(r)
                fw = f"{RES}/pairwise/{fmt}/{d}__{t}__fw.json"
                if fmt == "C" and os.path.exists(fw):
                    c = json.load(open(fw))["composition"]; pos, neg = L.TRACK_NAME[t].split(" vs ")
                    for side, nm in [("양성", pos), ("음성", neg)]:
                        cc = c[side]; tot = sum(v["n"] for v in cc.values())
                        comp.append({"트랙": t, "비교": L.TRACK_NAME[t], "도메인": L.KR[d], "그룹": nm,
                                     **{f"{k} n (%)": f"{v['n']} ({100 * v['n'] / tot:.1f}%)" if tot else "0" for k, v in zip(["I …", "The …", "There …", "기타"], [cc["i"], cc["the"], cc["there"], cc["기타"]])}})
    df = pd.DataFrame(rows); df.to_csv("step57/step57_pairwise.csv", index=False, encoding="utf-8-sig")
    cols = ["트랙", "비교", "도메인", "형식", "n 양/음", "정답 개체 양/음", "AUC", "CI", "대표층", "V-1", "V-2 길이차 / 매칭 AUC", "V-3", "기준선 유명도", "기준선 표면", "기준선 길이",
            "기준선 첫 단어", "프로브−최고 기준선", "길이층화(안정만)", "유명도층화(안정만)", "응답 형태 고정 층화", "판정 태그", "판정 범주"]
    md = ["### step57 그룹 간 1:1 비교 (T01~T18 × 5개 도메인, 형식 C 전부 + 형식 Q 우선 8개 트랙)", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.fillna("").to_dict("records"):
        md.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    md += ["", "T19~T24(기원·결과가 모두 다른 6쌍)는 사용자 결정(범위 축소, S57-D1)으로 계산하지 않았다.",
           "판정 태그(§2 사전 규칙): 참고용 n<30 / 판단보류 정답 개체<30 / 교란 가능성 프로브−최고 기준선<0.05(첫 단어 포함, 유명도는 커버리지 50% 이상만) / V-1 FAIL 0.45~0.55 밖 / 유의 CI 하한>0.5.",
           "판정 범주(S57-D4, 결과 확인 전 정의): 표본부족 → 보류(소수 쪽 정답 개체<30) → 비유의(CI 하한≤0.5) → 단서(유의이나 V-1 FAIL 또는 n<30) → 교란(유의이나 교란 가능성) → 유의."]
    open("step57/step57_pairwise.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    pd.DataFrame(comp).to_csv("step57/step57_first_word_composition.csv", index=False, encoding="utf-8-sig")
    return df


def transfer():
    T = json.load(open(f"{RES}/transfer.json")); rows = []
    for r in T:
        bt = r.get("baseline_test", {})
        rows.append({"도메인": L.KR[r["domain"]], "방향": r["dir"], "학습": r["train"], "시험": r["test"], "학습 n 양/음": r["n_train"], "시험 n 양/음": r["n_test"],
                     "시험 정답 개체 양/음": r["ent_test"], "층": r.get("layer"), "기원 내 AUC(학습 트랙)": f3(r.get("indomain_auc")), "전이 AUC": f3(r.get("transfer_auc")),
                     "전이 CI": str([round(v, 3) for v in r["transfer_ci"]]) if r.get("transfer_ci") else "—", "그룹 분리 전이 AUC": f3(r.get("group_sep_auc")),
                     "그룹 분리 n": r.get("group_sep_n", "—"), **{f"시험 기준선 {k}": f3(bt.get(k)) for k in ["popularity", "surface", "length", "first_word"]},
                     "비고": r.get("note", "")})
        if r.get("transfer_auc") is not None:
            man("step57_transfer", f"{r['dir']}|{r['domain']}", f"{RES}/transfer.json", "transfer_auc", r["transfer_auc"])
    df = pd.DataFrame(rows); df.to_csv("step57/step57_transfer.csv", index=False, encoding="utf-8-sig")
    cols = list(df.columns)
    md = ["### step57 교차전이 6방향(형식 C): 기원 내 ST vs F로 학습 → 다른 기원의 ST vs F에 재학습 없이 적용", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.fillna("").itertuples(index=False)]
    md += ["", "그룹 분리 전이: 학습 세트에 등장한 정답 개체의 시험 문항을 뺀 AUC. 시험 기준선: 시험 세트 안에서 같은 그룹 CV로 계산한 단독 AUC."]
    open("step57/step57_transfer.md", "w", encoding="utf-8").write("\n".join(md) + "\n")


def layerwise():
    long = []
    for d in L.DOMS:
        rows = []
        for fmt in ["C", "Q"]:
            for p in sorted(glob.glob(f"{RES}/layerwise/{fmt}/{d}__T*.json")):
                j = json.load(open(p)); t = j["track"]
                if "layer_mean_auc" not in j:
                    rows.append({"트랙": t, "비교": L.TRACK_NAME[t], "형식": fmt, "비고": j.get("note")}); continue
                rl = j["representative_layer"]
                r = {"트랙": t, "비교": L.TRACK_NAME[t], "형식": fmt, "n 양/음": f"{j['n_pos']}/{j['n_neg']}", "정답 개체 양/음": f"{j['ent_pos']}/{j['ent_neg']}", "대표층(중첩 CV)": rl}
                for k in range(32):
                    m, s = j["layer_mean_auc"][k], j["layer_sd_auc"][k]
                    r[f"층 {k + 1}"] = f"{m:.3f} (±{s:.3f})" + (" *" if k + 1 == rl else "")
                    long.append({"도메인": L.KR[d], "트랙": t, "형식": fmt, "층": k + 1, "평균 AUC": m, "표준편차": s, "대표층": k + 1 == rl,
                                 "n 양/음": r["n 양/음"], "정답 개체 양/음": r["정답 개체 양/음"]})
                    man(f"step57_layerwise_{d}", f"{t}|{fmt}|L{k + 1}", p, f"layer_mean_auc[{k}]", m)
                rows.append(r)
        df = pd.DataFrame(rows); df.to_csv(f"step57/step57_layerwise_{d}.csv", index=False, encoding="utf-8-sig")
        cols = list(df.columns)
        md = [f"### step57 층별 AUC — {L.KR[d]} (층마다 바깥 그룹 5-fold × 5회 반복, 평균 (±표준편차); * = 작업3 중첩 CV 대표층)", "",
              "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        md += ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
        open(f"step57/step57_layerwise_{d}.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    pd.DataFrame(long).to_csv("step57/step57_layerwise_all.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "part1": pairwise()
    elif a == "transfer": transfer()
    elif a == "part2": layerwise()
