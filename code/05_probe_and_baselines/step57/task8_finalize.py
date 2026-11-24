# What this script makes: final counts, summary matrix and verification of step57. Used in the paper: Table 2.
"""step57 작업8 — 최종 분포표, 트랙 × 도메인 요약 매트릭스(§2 규칙만, S57-D4 범주), 검증(합계 독립 카운트·교차 일치·입력 해시·매니페스트),
재현 점검 재실행(차이 0.0 아니면 중단), 이상치 목록, 결과 동결 해시.  사용: python3 step57/task8_finalize.py"""
import glob, hashlib, json, os, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib57 as L  # noqa: E402
import make_tables57 as M  # noqa: E402

RES = "step57/results"; G7 = ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U"]
POOL = {"city": 35000, "river": 20000, "airport": 4071, "music": 26229, "movie": 1861}
V = {"합계": [], "교차": [], "해시": [], "재현": None, "이상치": [], "매트릭스 대조": []}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def distribution():
    lab = L.labels(); rows = []
    for d in L.DOMS:
        x = lab[lab["도메인"] == L.KR[d]]
        r = {"도메인": L.KR[d]}
        for g in G7:
            s = x[x["그룹"] == g]; r[f"{g} n"] = len(s); r[f"{g} p_correct 평균"] = (s.p_correct.astype(float).mean() if g != "DS" and len(s) else np.nan)
        r["합계"] = len(x); rows.append(r)
        # 독립 카운트: step54 라벨 + U 유도 판정에서 다시 센다
        s54 = pd.read_csv("step54/step54_g1g4_final.csv", keep_default_na=False); s54 = s54[s54.domain == d]
        two = pd.read_csv("step53/results/two_groups_final.csv", keep_default_na=False); two = two[two.domain == d]
        uok = json.load(open(f"{RES}/task1_checks.json"))
        ind = {"DS": int((two.group == "A_DirectRecall").sum()), "ST_R": int((s54.label == "G2").sum()), "F_R": int((s54.label == "G1").sum()),
               "ST_H": int((s54.label == "G4").sum()), "F_H": int((s54.label == "G3").sum()),
               "ST_U": next(c for c in uok["sum_check"] if c["도메인"] == L.KR[d])["독립"]["ST_U"], "F_U": next(c for c in uok["sum_check"] if c["도메인"] == L.KR[d])["독립"]["F_U"]}
        ok = all(r[f"{g} n"] == ind[g] for g in G7) and sum(ind.values()) == POOL[d] == len(x)
        V["합계"].append({"도메인": L.KR[d], **{g: r[f"{g} n"] for g in G7}, "합계": len(x), "풀": POOL[d], "독립 카운트 일치": ok})
        if not ok:
            L.halt(f"합계 독립 카운트 불일치 {d}")
    df = pd.DataFrame(rows); df.to_csv("step57/step57_distribution_figure_data.csv", index=False, encoding="utf-8-sig")
    cols = ["도메인"] + [f"{g} n" for g in G7] + ["합계"] + [f"{g} p_correct 평균" for g in G7 if g != "DS"]
    md = ["### step57 최종 분포(새 용어, 완화 기준)와 그룹별 p_correct 평균", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join((f"{r[c]:.3f}" if isinstance(r[c], float) else f"{r[c]:,}" if isinstance(r[c], (int, np.integer)) else str(r[c])) for c in cols) + " |" for r in df.to_dict("records")]
    counts = open("step57/step57_counts.md", encoding="utf-8").read()
    open("step57/step57_counts.md", "w", encoding="utf-8").write(counts.split("\n\n### step57 최종 분포")[0].rstrip() + "\n\n" + "\n".join(md) + "\n")


def matrix(pw):
    out = ["# step57 트랙 × 도메인 요약 매트릭스", "", "§2 사전 규칙만 기계적으로 적용(S57-D4): 표본부족 → 보류(소수 쪽 정답 개체<30) → 비유의(CI 하한≤0.5) → 단서(유의이나 V-1 FAIL 또는 n<30) → 교란(유의이나 프로브−최고 기준선<0.05) → 유의.", ""]
    for fmt, tracks in [("C", list(L.TRACKS)), ("Q", L.Q_PRIORITY)]:
        out += [f"## 형식 {fmt}", "", "| 트랙 | 비교 | " + " | ".join(L.KR[d] for d in L.DOMS) + " |", "|---|---|" + "---|" * 5]
        for t in tracks:
            cells = []
            for d in L.DOMS:
                r = pw[(pw["트랙"] == t) & (pw["도메인"] == L.KR[d]) & (pw["형식"] == fmt)].iloc[0]
                cat = r["판정 범주"]; auc = r.get("AUC")
                cells.append(f"{cat}" + (f" ({auc:.3f})" if isinstance(auc, float) and not np.isnan(auc) else ""))
                # 대조: 결과 JSON에서 다시 계산한 범주와 같은지
                p = f"{RES}/pairwise/{fmt}/{d}__{t}.json"
                if os.path.exists(p):
                    _, c2 = M.tags(json.load(open(p)))
                    V["매트릭스 대조"].append({"트랙": t, "도메인": L.KR[d], "형식": fmt, "표": cat, "JSON 재계산": c2, "일치": cat == c2})
            out.append(f"| {t} | {L.TRACK_NAME[t]} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["T19~T24는 사용자 결정(범위 축소, S57-D1)으로 계산하지 않았다."]
    open("step57/step57_summary_matrix.md", "w", encoding="utf-8").write("\n".join(out) + "\n")


def cross(pw):
    lab = L.labels()
    for fmt, tracks in [("C", list(L.TRACKS)), ("Q", L.Q_PRIORITY)]:
        for t in tracks:
            pos, neg = L.TRACKS[t]
            for d in L.DOMS:
                x = lab[lab["도메인"] == L.KR[d]]; npos, nneg = int(x["그룹"].isin(pos).sum()), int(x["그룹"].isin(neg).sum())
                r = pw[(pw["트랙"] == t) & (pw["도메인"] == L.KR[d]) & (pw["형식"] == fmt)].iloc[0]
                V["교차"].append({"항목": f"{fmt} {t} {L.KR[d]} n 양/음 = 라벨 개수", "값1": r.get("n 양/음"), "값2": f"{npos}/{nneg}",
                                  "일치": str(r.get("n 양/음")) == f"{npos}/{nneg}" or "건너뜀" in str(r.get("판정 범주"))})
    p5 = pd.read_csv("step57/step57_pcorrect_P5.csv")
    for r in p5.itertuples():
        if not np.isnan(r.프로브_AUC if hasattr(r, "프로브_AUC") else np.nan):
            pass
    for _, r in p5.iterrows():
        if pd.notna(r["프로브 AUC"]):
            t = r["트랙"].split()[0]; a = pw[(pw["트랙"] == t) & (pw["도메인"] == r["도메인"]) & (pw["형식"] == "C")].iloc[0]["AUC"]
            V["교차"].append({"항목": f"P-5 프로브 AUC = pairwise {t} {r['도메인']}", "값1": round(r["프로브 AUC"], 4), "값2": a, "일치": abs(round(r["프로브 AUC"], 4) - a) < 1e-9})
    for tr in json.load(open(f"{RES}/transfer.json")):
        if tr.get("indomain_auc") is not None:
            t = {"R": "T04", "H": "T05", "U": "T06"}[tr["train"][3]]
            a = pw[(pw["트랙"] == t) & (pw["도메인"] == L.KR[tr["domain"]]) & (pw["형식"] == "C")].iloc[0]["AUC"]
            V["교차"].append({"항목": f"교차전이 {tr['dir']} {tr['domain']} 기원 내 AUC = pairwise {t}", "값1": round(tr["indomain_auc"], 4), "값2": a, "일치": abs(round(tr["indomain_auc"], 4) - a) < 1e-9})
    for p in glob.glob(f"{RES}/layerwise/*/*.json"):
        j = json.load(open(p))
        if "representative_layer" in j:
            fmt = p.split("/")[-2]; a = json.load(open(f"{RES}/pairwise/{fmt}/{j['domain']}__{j['track']}.json"))["nested"]["representative_layer"]
            V["교차"].append({"항목": f"층별 {fmt} {j['domain']} {j['track']} 대표층 = pairwise", "값1": j["representative_layer"], "값2": a, "일치": j["representative_layer"] == a})


def hashes():
    for f in ["step57/input_hash_check.txt", "step57/frozen_inputs_step57.txt"]:
        for l in open(f):
            if l.startswith("#") or not l.strip():
                continue
            h, p = l.split()[0], l.split()[1]
            V["해시"].append({"파일": p, "일치": sha(p) == h})
    V["해시"].append({"파일": L.LABELS, "일치": sha(L.LABELS) == open(L.LABEL_SHA).read().split()[0]})
    bad = [h for h in V["해시"] if not h["일치"]]
    if bad:
        L.halt(f"입력 해시 불일치 {bad[:3]}")


def recheck():
    out = subprocess.run([sys.executable, "-c", (
        "import os,sys,json,shutil; sys.argv=['x']; os.environ['STEP53_HB']='step57/heartbeat_recheck.txt';"
        "src=open('step57/precheck.py',encoding='utf-8').read().replace('OUT = \"step57/precheck\"','OUT = \"step57/precheck_final\"');"
        "exec(compile(src,'step57/precheck.py','exec'),{'__file__':os.path.abspath('step57/precheck.py'),'__name__':'__main__'})")],
        capture_output=True, text=True)
    r = json.load(open("step57/precheck_final/precheck_result.json"))
    V["재현"] = r
    if not all(x["reproduced"] for x in r):
        L.halt("마지막 재현 점검 불일치")


def anomalies(pw):
    for _, r in pw.iterrows():
        if pd.isna(r.get("AUC")):
            continue
        tag = f"{r['형식']} {r['트랙']} {r['도메인']}"
        if r["AUC"] >= 0.99: V["이상치"].append(f"{tag}: AUC {r['AUC']:.4f} ≥ 0.99 (응답 형태·정답 개체 수 확인 대상; 첫 단어 기준선 {r['기준선 첫 단어']})")
        if not (0.45 <= r["V-1"] <= 0.55): V["이상치"].append(f"{tag}: V-1 {r['V-1']}")
        for k in ["길이층화(안정만)", "유명도층화(안정만)"]:
            s = str(r.get(k, "")); m = s.split("(")[-1].rstrip(")")
            try:
                if float(m) > r["AUC"] + 1e-9: V["이상치"].append(f"{tag}: {k} 안정 분위 평균 {m} > 비층화 AUC {r['AUC']:.4f}")
            except ValueError:
                pass
    if os.path.exists(f"{RES}/skipped_tracks.json"):
        for s in json.load(open(f"{RES}/skipped_tracks.json")):
            V["이상치"].append(f"건너뛴 트랙: {s}")


def manifest():
    rows = [json.loads(l) for l in open(M.MAN, encoding="utf-8")] if os.path.exists(M.MAN) else []
    pd.DataFrame(rows).drop_duplicates(["target", "cell"]).to_csv("step57/step57_value_manifest.csv", index=False, encoding="utf-8-sig")
    return len(rows)


def freeze():
    files = sorted([p for p in glob.glob(f"{RES}/**/*", recursive=True) if os.path.isfile(p) and "/ckpt/" not in p] +
                   glob.glob("step57/induction_u/*.jsonl") + glob.glob("step57/samples/*.jsonl") + [L.LABELS])
    with open("step57/results_frozen_hash_step57.txt", "w") as f:
        f.write(f"# step57 결과 동결 {pd.Timestamp.utcnow():%Y-%m-%dT%H:%M:%SZ}, 파일 {len(files)}개\n")
        for p in files:
            f.write(f"{sha(p)}  {p}\n")
    return len(files)


if __name__ == "__main__":
    L.progress("작업8 종합·검증 시작")
    hashes(); distribution()
    pw = M.pairwise(); M.transfer(); M.layerwise()
    matrix(pw); cross(pw); anomalies(pw)
    nman = manifest()
    bad = [c for c in V["교차"] if not c["일치"]] + [m for m in V["매트릭스 대조"] if not m["일치"]]
    recheck()
    nf = freeze()
    json.dump(V, open(f"{RES}/task8_verification.json", "w"), indent=1, ensure_ascii=False, default=str)
    L.progress(f"작업8 종료: 합계 {sum(h['독립 카운트 일치'] for h in V['합계'])}/5, 교차 {len(V['교차'])}건 중 불일치 {len([c for c in V['교차'] if not c['일치']])}, "
               f"매트릭스 대조 불일치 {len([m for m in V['매트릭스 대조'] if not m['일치']])}, 재현 {[x['reproduced'] for x in V['재현']]}, 매니페스트 {nman}행, 동결 {nf}개")
