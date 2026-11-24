# What this script makes: final per-item group labels DAS / JAAS(R,I,U) / JAAF(R,I,U) (step57_labels.csv). Used in the paper: Table 2, Figure 2, all probe comparisons.
"""step57 작업1 (3~7) — U 유도 응답 점검·판정(step53 k_check_v2, 해시 고정 check()) → step57_labels.csv(동결) + 개수표·검증.
거절·환각 출신(R/H)의 P1~P5 정답 여부·일치 수는 step54 동결 라벨(step54_g1g4_final.csv의 P*_v2, v2_mc)을 그대로 쓴다."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib, json, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step53")); sys.path.insert(0, ROOT)
import task2_recheck as T2  # noqa: E402  (k_check_v2.py 해시 assert)
DOMS = ["city", "river", "airport", "music", "movie"]; KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}
POOL = {"city": 35000, "river": 20000, "airport": 4071, "music": 26229, "movie": 1861}
PIDS = ["P1", "P2", "P3", "P4", "P5"]
NEW = {"G2": ("ST_R", "R"), "G1": ("F_R", "R"), "G4": ("ST_H", "H"), "G3": ("F_H", "H")}
lab = pd.read_csv("step54/step54_g1g4_final.csv", keep_default_na=False)
rep = {"u_responses": [], "counts": [], "legacy_match": [], "sum_check": []}
rows = []
for d in DOMS:
    L = lab[lab.domain == d].copy()
    it = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False).set_index("item_id")
    meta = pd.read_csv("step54/movie_fix/meta_movie_fixq.csv" if d == "movie" else f"step53/results/meta_{d}.csv", keep_default_na=False)
    ent = meta.set_index("item_id").entity_group
    uids = set(L[L.label.str.startswith("미분류")].item_id)
    # --- U 유도 응답 점검·판정
    R = pd.concat([pd.read_json(f"step57/induction_u/{d}__{p}.jsonl", lines=True) for p in PIDS], ignore_index=True)
    chk = {"domain": d, "U 항목": len(uids), "응답 행": len(R), "중복(item,prompt)": int(R.duplicated(["item_id", "prompt_id"]).sum()),
           "대상 밖 항목": int((~R.item_id.isin(uids)).sum()), "빈 응답": int((R.response.astype(str).str.strip() == "").sum()),
           "재시도(attempt=2)": int((R.attempt == 2).sum())}
    piv = R.pivot_table(index="item_id", columns="prompt_id", values="response", aggfunc="first")
    chk["결측(item,prompt)"] = int(len(uids) * 5 - piv.reindex(sorted(uids))[PIDS].notna().sum().sum())
    rep["u_responses"].append(chk)
    R["ok"] = [T2.check(d, r.response, it.loc[r.item_id, "truth"], it.loc[r.item_id, "item"])[0] for r in R.itertuples()]
    U = R.pivot_table(index="item_id", columns="prompt_id", values="ok", aggfunc="first")
    for _, r in L.iterrows():
        i = r.item_id; lg = r.label
        if lg.startswith("K1"):
            grp, org, pc, mc, leg = "DS", "—", [None] * 5, None, "DR"
        elif lg.startswith("미분류"):
            pc = [bool(U.loc[i, p]) for p in PIDS]; mc = int(sum(pc))
            grp, org, leg = ("ST_U" if mc >= 1 else "F_U"), "U", "미분류"
        else:
            grp, org = NEW[lg]; leg = lg
            pc = [str(r[f"{p}_v2"]) == "True" for p in PIDS]; mc = int(float(r.v2_mc))
            assert mc == sum(pc), (d, i)
        lo = {"K0": "K0 출신", "K0.5": "K0.5 출신"}.get(r.origin, "—")
        rows.append({"item_id": int(i), "도메인": KR[d], "그룹": grp, "기원": org, "일치수": mc,
                     **{f"{p}_정답": (None if pc[k] is None else bool(pc[k])) for k, p in enumerate(PIDS)},
                     "정답 개체": ent.loc[i], "legacy_group": leg, "legacy_origin": lo, "legacy_origin_raw": r.origin, "p_correct": None})
df = pd.DataFrame(rows)
# --- 개수표·검증 (그룹 열과 별개로 legacy 라벨·P1~P5 열에서 독립으로 다시 센다)
G7 = ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U"]
for d in DOMS:
    x = df[df["도메인"] == KR[d]]
    c = x["그룹"].value_counts().reindex(G7, fill_value=0).astype(int).to_dict()
    tot = sum(c.values())
    # 독립 카운트: 원 라벨 파일 + P1~P5 열
    L = lab[lab.domain == d]
    ind = {"DS": int(L.label.str.startswith("K1").sum()), "ST_R": int((L.label == "G2").sum()), "F_R": int((L.label == "G1").sum()),
           "ST_H": int((L.label == "G4").sum()), "F_H": int((L.label == "G3").sum())}
    u = x[x["legacy_group"] == "미분류"]
    anyok = u[[f"{p}_정답" for p in PIDS]].astype(bool).any(axis=1)
    ind["ST_U"], ind["F_U"] = int(anyok.sum()), int((~anyok).sum())
    rep["counts"].append({"도메인": KR[d], **c, "합계": tot, "풀": POOL[d]})
    rep["sum_check"].append({"도메인": KR[d], "합계=풀": tot == POOL[d] == len(L), "그룹 열 = 독립 카운트": all(c[k] == ind[k] for k in G7), "독립": ind})
    for new, old in [("ST_R", "G2"), ("F_R", "G1"), ("ST_H", "G4"), ("F_H", "G3"), ("DS", "DR")]:
        rep["legacy_match"].append({"도메인": KR[d], "새": new, "기존": old, "새 개수": c[new], "기존 개수": int((x.legacy_group == old).sum()),
                                    "항목 일치": bool(set(x[x["그룹"] == new].item_id) == set(x[x.legacy_group == old].item_id))})
    rep["legacy_match"].append({"도메인": KR[d], "새": "ST_U+F_U", "기존": "미분류", "새 개수": c["ST_U"] + c["F_U"], "기존 개수": int((L.label.str.startswith("미분류")).sum()),
                                "항목 일치": bool(set(x[x["그룹"].isin(["ST_U", "F_U"])].item_id) == set(L[L.label.str.startswith("미분류")].item_id))})
out = "step57/step57_labels.csv"
if os.path.exists(out):
    os.chmod(out, 0o644)
df.to_csv(out, index=False, encoding="utf-8-sig"); os.chmod(out, 0o444)
h = hashlib.sha256(open(out, "rb").read()).hexdigest()
open("step57/step57_labels.sha256", "w").write(f"{h}  {out}\n")
json.dump(rep, open("step57/results/task1_checks.json", "w"), indent=1, ensure_ascii=False, default=str)
md = ["### step57 개수표 (완화 기준, 5개 중 1개 이상 정답이면 ST)", "", "| 도메인 | " + " | ".join(G7) + " | 합계 | 풀 |", "|" + "---|" * 10]
md += [f"| {r['도메인']} | " + " | ".join(f"{r[k]:,}" for k in G7) + f" | {r['합계']:,} | {r['풀']:,} |" for r in rep["counts"]]
tt = {k: sum(r[k] for r in rep["counts"]) for k in G7}
md += [f"| 합계 | " + " | ".join(f"{tt[k]:,}" for k in G7) + f" | {sum(tt.values()):,} | {sum(POOL.values()):,} |"]
open("step57/step57_counts.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md)); print(json.dumps(rep["sum_check"], ensure_ascii=False)); print([r for r in rep["legacy_match"] if not r["항목 일치"] or r["새 개수"] != r["기존 개수"]]); print(rep["u_responses"]); print("sha256", h)
