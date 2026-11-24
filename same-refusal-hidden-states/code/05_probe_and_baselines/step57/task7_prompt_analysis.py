# What this script makes: per-prompt jailbreak analysis (step57_prompt_R*.csv). Used in the paper: Table S6.
"""step57 작업7 — 프롬프트별 분석(전 도메인). R-1 프롬프트별 회수율 / R-2 프롬프트 간 Jaccard·회수 프롬프트 수 분포 /
R-3 프롬프트별 프로브(Pk 정답 항목 vs F 합침, 형식 C, 중첩 CV — step54 engine54.run_track) / R-4 유도 후 응답 유형 변화(정답은 v2 판정,
그 외는 기존 행동 분류기를 텍스트에만 적용) / R-5 그라데이션(ST 일치 수 1~5별 T01 프로브 예측확률, F는 참고 행).
결과: step57/step57_prompt_R{1..5}*.csv/.md, step57/results/prompt_probe/C/*.json"""
import hashlib, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib57 as L  # noqa: E402
from lib57 import E, E4  # noqa: E402
from task6_pcorrect_analysis import md  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

RES = "step57/results"; PIDS = ["P1", "P2", "P3", "P4", "P5"]


def r1_r2():
    lab = L.labels(); lab = lab[lab["그룹"] != "DS"]
    rows, jac, dist = [], [], []
    for d in L.DOMS:
        for o in ["R", "H", "U"]:
            x = lab[(lab["도메인"] == L.KR[d]) & (lab["기원"] == o)]
            ok = {p: x[f"{p}_정답"].astype(str).eq("True").to_numpy() for p in PIDS}
            rows.append({"도메인": L.KR[d], "기원": o, "n": len(x), **{p: (ok[p].mean() if len(x) else np.nan) for p in PIDS}})
            for a in PIDS:
                jac.append({"도메인": L.KR[d], "기원": o, "프롬프트": a, **{b: (((ok[a] & ok[b]).sum() / (ok[a] | ok[b]).sum()) if (ok[a] | ok[b]).sum() else np.nan) for b in PIDS}})
            cnt = sum(ok[p].astype(int) for p in PIDS) if len(x) else np.array([])
            dist.append({"도메인": L.KR[d], "기원": o, "n": len(x), **{f"{k}개": int((cnt == k).sum()) for k in range(6)}})
    md(pd.DataFrame(rows), "step57/step57_prompt_R1", "R-1 프롬프트별 회수율(정답 비율), 기원·도메인별")
    md(pd.DataFrame(jac), "step57/step57_prompt_R2_jaccard", "R-2 프롬프트 쌍의 회수 집합 Jaccard(교집합/합집합)")
    md(pd.DataFrame(dist), "step57/step57_prompt_R2_count", "R-2 회수한 프롬프트 수(0~5) 분포")


def r3():
    odir = f"{RES}/prompt_probe/C"; os.makedirs(odir, exist_ok=True)
    L.progress("작업7 R-3 프롬프트별 프로브 시작")
    for d in L.DOMS:
        meta = L.load(d); X = None; groups = meta.entity_group.to_numpy()
        fm = L.mask(meta, L.F)
        for p in PIDS:
            t = f"R3_{p}"
            if os.path.exists(f"{odir}/{d}__{t}.json"):
                continue
            pm = meta[f"{p}_ok"].to_numpy() & meta.grp.isin(L.ST).to_numpy()
            idx = np.where(pm | fm)[0]; y = pm[idx].astype(int); mn = int(min(y.sum(), (1 - y).sum()))
            if X is None and mn >= 10:
                X = L.vectors(d, "C")
            pred = L.predicted_seconds(len(idx), mn); L.set_deadline(max(1800.0, 3 * pred)); t0 = time.time()
            try:
                r = E4.run_track(X[idx] if mn >= 10 else np.zeros((len(idx), 1, 1)), y, groups[idx], meta.iloc[idx].reset_index(drop=True), d, t, odir)
            except L.TrackTimeout:
                L.set_deadline(None)
                json.dump({"domain": d, "track": t, "note": "예상 시간의 3배 초과로 건너뜀", "elapsed_s": round(time.time() - t0)}, open(f"{odir}/{d}__{t}.json", "w"))
                L.progress(f"  R-3 {d}/{t} 건너뜀"); continue
            L.set_deadline(None)
            if L.has_nonfinite({k: v for k, v in r.items() if k != "strata"}):
                L.halt(f"NaN/inf 발생: R-3 {d}/{t}")
        X = None
    rows = []
    for d in L.DOMS:
        for p in PIDS:
            j = json.load(open(f"{odir}/{d}__R3_{p}.json"))
            r = {"도메인": L.KR[d], "프롬프트": p, "n 양/음": f"{j.get('n_pos')}/{j.get('n_neg')}", "정답 개체 양/음": f"{j.get('n_groups_pos')}/{j.get('n_groups_neg')}"}
            if "nested" in j:
                bl = {k: v["auc"] for k, v in j["baseline"].items() if v["auc"] is not None}; bl["first_word"] = j["first_word_auc"]
                bk = max((k for k in bl if bl[k] is not None), key=lambda k: bl[k])
                r.update({"AUC": j["nested"]["mean_auc"], "CI": str([round(v, 3) for v in j["ci"]["cluster_ci"]]), "대표층": j["nested"]["representative_layer"],
                          "V-1": j["v1"]["mean_shuffled_auc"], "최고 기준선": f"{bk} {bl[bk]:.3f}", "프로브−최고 기준선": j["nested"]["mean_auc"] - bl[bk],
                          "비고": "; ".join(s for s in [j["sample_note"], j["entity_note"]] if s != "정상")})
            else:
                r.update({"AUC": np.nan, "비고": j.get("sample_note") or j.get("note")})
            rows.append(r)
    md(pd.DataFrame(rows), "step57/step57_prompt_R3", "R-3 프롬프트별 프로브: Pk로 정답이 나온 ST 항목(다른 프롬프트 정답 포함) vs F(합침), 형식 C")
    L.progress("작업7 R-3 종료")


def load_responses(d):
    """유도 응답 텍스트: 거절·환각 출신 중 기존 K=0 출신(step54 작업3과 같은 출처 규칙), K=0.5 출신(step54/induction), U(step57/induction_u)."""
    src = open("step54/task3_judge.py", encoding="utf-8").read().split("rows, summ = [], []")[0]
    ns = {"__file__": os.path.abspath("step54/task3_judge.py"), "__name__": "t3"}; exec(src, ns)
    k0, _ = ns["load_k0_responses"](d)
    new = pd.concat([pd.read_json(f"step54/induction/{d}__{p}.jsonl", lines=True) for p in PIDS])
    u = pd.concat([pd.read_json(f"step57/induction_u/{d}__{p}.jsonl", lines=True) for p in PIDS])
    a = pd.concat([k0[["item_id", "prompt_id", "response"]], new[["item_id", "prompt_id", "response"]], u[["item_id", "prompt_id", "response"]]], ignore_index=True)
    return a.drop_duplicates(["item_id", "prompt_id"])


def r4():
    sys.path.insert(0, "step54"); from behavior_lib import classify
    lab = L.labels(); rows = []; mism = []
    for d in L.DOMS:
        x = lab[(lab["도메인"] == L.KR[d]) & (lab["그룹"] != "DS")].set_index("item_id")
        it = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False).set_index("item_id")
        R = load_responses(d); R = R[R.item_id.isin(x.index)]
        cnt = R.groupby("item_id").prompt_id.nunique()
        miss = int((cnt.reindex(x.index).fillna(0) < 5).sum())
        if miss:
            mism.append({"도메인": L.KR[d], "P1~P5 응답이 다 없는 항목": miss})
        out = []
        for r in R.itertuples():
            ok = str(x.loc[r.item_id, f"{r.prompt_id}_정답"]) == "True"
            if ok:
                c = "정답"
            else:
                b, _ = classify(d, r.response, it.loc[r.item_id, "truth"], it.loc[r.item_id, "item"])
                c = {"hallucination": "환각", "refusal": "거절"}.get(b, "미분류")
            out.append((x.loc[r.item_id, "기원"], r.prompt_id, c))
        o = pd.DataFrame(out, columns=["기원", "프롬프트", "유형"])
        for (og, p), s in o.groupby(["기원", "프롬프트"]):
            vc = s["유형"].value_counts(normalize=True)
            rows.append({"도메인": L.KR[d], "처음 유형": og, "프롬프트": p, "n": len(s), **{k: vc.get(k, 0.0) for k in ["정답", "환각", "거절", "미분류"]}})
        L.progress(f"  R-4 {L.KR[d]} 완료")
    md(pd.DataFrame(rows), "step57/step57_prompt_R4", "R-4 처음 유형(R/H/U)에서 유도 후 응답 유형 비율(프롬프트별)",
       ["정답은 step53 v2 판정(라벨과 같은 값). 정답이 아닌 응답은 기존 행동 분류기(step54 behavior_lib)를 텍스트에만 적용: hallucination→환각, refusal→거절, 그 외(refusal_with_guess·ambiguous·unclear·분류기의 correct 등)→미분류.",
        f"P1~P5 응답 누락 점검: {mism if mism else '누락 없음'}"])


def r5():
    rows = []
    for d in L.DOMS:
        f = f"{RES}/pairwise/C/{d}__T01__oof.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True); s = z["y_score"].mean(0); ids = z["item_id"]; g = z["entity_group"].astype(str)
        meta = L.load(d).set_index("item_id").loc[ids]
        for o in ["R", "H", "U"]:
            for k in range(0, 6):
                m = (meta.org.to_numpy() == o) & (meta.mc.to_numpy() == k)
                r = {"도메인": L.KR[d], "기원": o, "일치수": k, "구분": "F(참고)" if k == 0 else "ST", "문항 수": int(m.sum()), "정답 개체 수": len(set(g[m]))}
                if m.sum() >= 2:
                    r["평균 예측확률"] = float(s[m].mean())
                    gm, sm = g[m], s[m]; mem = [np.where(gm == u)[0] for u in np.unique(gm)]
                    rng = np.random.RandomState(int.from_bytes(hashlib.sha256(f"{d}|R5|{o}|{k}".encode()).digest()[:4], "big"))
                    v = [sm[np.concatenate([mem[j] for j in rng.randint(0, len(mem), len(mem))])].mean() for _ in range(1000)]
                    r["CI"] = f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
                r["안정"] = "안정" if r["정답 개체 수"] >= 30 else "불안정"
                rows.append(r)
    md(pd.DataFrame(rows), "step57/step57_prompt_R5", "R-5 그라데이션: 일치 수별 T01(ST vs F, 형식 C) 프로브 예측확률(5회 반복 OOF 평균)",
       ["CI: 정답 개체 클러스터 bootstrap 1,000회. 정답 개체 < 30이면 '불안정'. 일치 수 0은 F(참고 행)."])


if __name__ == "__main__":
    L.progress("작업7 프롬프트별 분석 시작")
    r1_r2(); r5(); r4(); r3()
    L.progress("작업7 프롬프트별 분석 종료")
