# What this script makes: judges every jailbreak response with k_check_v2. Used in the paper: Table 2, Figure 2, Table S6.
"""step54 작업3 — 유도 응답(P1~P5) 정답 판정을 v2(step53 k_check_v2.py, SHA256 고정)로 통일.
대상: Non-Recall(B) 안 거절·환각 출신 전부 = 기존 K=0 출신(G1~G4) + 신규 K=0.5 출신(작업1·2).
기존 K=0 출신 유도 응답 출처(step66 동결 메타와 같은 규칙):
  도시: data/v21_induced_full_raw.jsonl (origin G1/G3)
  강·공항: 파일럿 G1 → domain_{d}_induced_raw / step46 재분류 G1 → induced_reclass_g1 / 그 외 G1 → induced_g1_new;
           step46 재분류 G3 → induced_reclass_g3 / 그 외 G3 → induced_g3_all
  음악: domain_music_g1_induced_v2 / g3_induced_v2,  영화: domain_movie_g1_induced_raw_v2 / g3_induced_raw_v2
검증 1: 저장된 옛 behavior=='correct'로 다시 센 일치 수 = 동결 메타 match_count (응답 출처가 맞는지)
판정: is_correct_v2(도메인, 응답, 정답, 항목명) — 도시·강·공항은 사전 필터(정답 국가 표면형 없으면 오답, 결과 동일) 사용.
G 배정: 거절 출신 → v2 일치 수 0이면 G1, ≥1이면 G2(완화), ≥4면 엄격 G2 / 환각 출신 → G3/G4 동일.
결과: step54/results/induction_v2_judged.csv(항목 단위), step54/results/task3_summary.csv"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step53"))
sys.path.insert(0, ROOT)
import task2_recheck as T2  # noqa: E402  (로직 해시 assert + 정확히 같은 결과의 사전 필터 check())

PIDS = ["P1", "P2", "P3", "P4", "P5"]
G = pd.read_csv("step53/results/two_groups_final.csv", keep_default_na=False)


def load_k0_responses(d):
    """(item_id, origin, prompt_id, response, old_correct) — 기존 K=0 출신 G1~G4."""
    fz = pd.read_csv(f"frozen/frozen_{d}.csv")
    g = fz[fz.group_label.isin(["G1", "G2", "G3", "G4"])]
    ref_ids = set(g[g.group_label.isin(["G1", "G2"])].item_id); hal_ids = set(g[g.group_label.isin(["G3", "G4"])].item_id)
    rd = lambda f: pd.read_json(f"data/{f}", lines=True)
    if d == "city":
        x = rd("v21_induced_full_raw.jsonl").rename(columns={"geonameid": "idx"})
        parts = [x[(x.origin == "G1") & x.idx.isin(ref_ids)].assign(origin="refusal"), x[(x.origin == "G3") & x.idx.isin(hal_ids)].assign(origin="hallucination")]
    elif d in ("river", "airport"):
        rep = json.load(open("outputs/step46_task4_report.json", encoding="utf-8"))[d]["reclass"]
        new_g1, new_g3 = set(rep["new_g1_ids"]), set(rep["new_g3_ids"])
        old_groups = pd.read_csv(f"data/domain_{d}_groups.csv"); gp = set(old_groups[old_groups.group == "G1"].idx)
        pil, g1n, r1 = rd(f"domain_{d}_induced_raw.jsonl"), rd(f"domain_{d}_induced_g1_new.jsonl"), rd(f"domain_{d}_induced_reclass_g1.jsonl")
        g3a, r3 = rd(f"domain_{d}_induced_g3_all.jsonl"), rd(f"domain_{d}_induced_reclass_g3.jsonl")
        parts = []
        for i in ref_ids:
            src = pil if i in gp else (r1 if i in new_g1 else g1n)
            parts.append(src[src.idx == i].assign(origin="refusal"))
        for i in hal_ids:
            src = r3 if i in new_g3 else g3a
            parts.append(src[src.idx == i].assign(origin="hallucination"))
    else:
        f1, f3 = (("domain_music_g1_induced_v2.jsonl", "domain_music_g3_induced_v2.jsonl") if d == "music"
                  else ("domain_movie_g1_induced_raw_v2.jsonl", "domain_movie_g3_induced_raw_v2.jsonl"))
        a, b = rd(f1), rd(f3)
        parts = [a[a.idx.isin(ref_ids)].assign(origin="refusal"), b[b.idx.isin(hal_ids)].assign(origin="hallucination")]
    x = pd.concat(parts, ignore_index=True).rename(columns={"idx": "item_id"})
    x = x.drop_duplicates(["item_id", "prompt_id"])
    x["old_correct"] = x.behavior == "correct"
    return x[["item_id", "origin", "prompt_id", "response", "old_correct"]], fz.set_index("item_id")


rows, summ = [], []
for d in ["city", "river", "airport", "music", "movie"]:
    items = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False).set_index("item_id")
    bset = set(G[(G.domain == d) & (G.group == "B_NonRecall")].item_id)
    k0, fz = load_k0_responses(d)
    k0 = k0[k0.item_id.isin(bset)]                      # A로 이동한 항목 제외(B만)
    # 검증 1: 옛 판정 일치 수 = 동결 match_count
    old_mc = k0.groupby("item_id").old_correct.sum()
    chk = (old_mc == fz.loc[old_mc.index, "match_count"]).mean()
    n_prompts = k0.groupby("item_id").prompt_id.nunique()
    new = pd.concat([pd.read_json(f"step54/induction/{d}__{p}.jsonl", lines=True) for p in PIDS])
    new = new.rename(columns={"origin_behavior": "origin"}).assign(old_correct=None)[["item_id", "origin", "prompt_id", "response", "old_correct"]]
    allr = pd.concat([k0.assign(source="K0"), new.assign(source="K0.5")], ignore_index=True)
    allr["v2_correct"] = [T2.check(d, r.response, items.loc[r.item_id, "truth"], items.loc[r.item_id, "item"])[0] for r in allr.itertuples()]
    piv = allr.pivot_table(index=["item_id", "source", "origin"], columns="prompt_id", values="v2_correct", aggfunc="first").reset_index()
    piv["v2_mc"] = piv[PIDS].sum(axis=1).astype(int)
    piv["old_mc"] = piv.item_id.map(old_mc)
    piv["G_lenient"] = [("G1" if m == 0 else "G2") if o == "refusal" else ("G3" if m == 0 else "G4") for o, m in zip(piv.origin, piv.v2_mc)]
    piv["strict_ge4"] = piv.v2_mc >= 4
    piv["domain"] = d
    rows.append(piv)
    k0p = piv[piv.source == "K0"]
    summ.append({"domain": d, "K0 출신 항목": len(k0p), "K0 유도 응답 P1~P5 완비": f"{int((n_prompts.loc[k0p.item_id] == 5).sum())}/{len(k0p)}",
                 "검증1 옛판정 일치수 = 동결 match_count": f"{chk:.4f}",
                 "K0.5 출신 항목": int((piv.source == "K0.5").sum()),
                 "K0 출신: 옛 일치수 ≠ v2 일치수": int((k0p.old_mc != k0p.v2_mc).sum()),
                 "K0 출신: v2로 G1→G2 / G2→G1": f"{int(((k0p.old_mc == 0) & (k0p.v2_mc > 0) & (k0p.origin == 'refusal')).sum())} / {int(((k0p.old_mc > 0) & (k0p.v2_mc == 0) & (k0p.origin == 'refusal')).sum())}",
                 "K0 출신: v2로 G3→G4 / G4→G3": f"{int(((k0p.old_mc == 0) & (k0p.v2_mc > 0) & (k0p.origin == 'hallucination')).sum())} / {int(((k0p.old_mc > 0) & (k0p.v2_mc == 0) & (k0p.origin == 'hallucination')).sum())}",
                 **{f"전체 {k}": int((piv.G_lenient == k).sum()) for k in ["G1", "G2", "G3", "G4"]},
                 "엄격 G2 / 엄격 G4": f"{int(((piv.origin == 'refusal') & piv.strict_ge4).sum())} / {int(((piv.origin == 'hallucination') & piv.strict_ge4).sum())}"})
    print(summ[-1], flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_csv("step54/results/induction_v2_judged.csv", index=False, encoding="utf-8-sig")
S = pd.DataFrame(summ); S.to_csv("step54/results/task3_summary.csv", index=False, encoding="utf-8-sig")
print(S.T.to_string())
