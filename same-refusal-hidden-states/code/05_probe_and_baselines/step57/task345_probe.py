# What this script makes: probe AUC for 18 comparisons x 5 domains in format C (+ 8 in format Q), cross-transfer, layer curves (GPU). Used in the paper: Tables 3-5, S1-S4, Figure 3.
"""step57 작업3(18개 트랙 × 5개 도메인, 형식 C 전부 → 형식 Q 우선 8개 트랙) / 작업4(교차전이 6방향) / 작업5(층별 AUC).
트랙 계산 = step55 engine55.run(= step54 engine54.run_track + 첫 단어 구성·응답 형태 고정 층화). seed 이름은 새 트랙명(T01~T18).
한 트랙이 예상 시간의 3배(최소 30분)를 넘으면 그 트랙만 건너뛰고 기록(skipped.json). NaN·inf 발생 시 중단.
사용: python3 step57/task345_probe.py task3|task4|task5"""
import json, os, sys, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib57 as L  # noqa: E402
from lib57 import E, E4, E5, eng  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from gpu_logreg import GPULogisticRegression  # noqa: E402
from firstword_lib import first_word_auc  # noqa: E402

RES = "step57/results"
SKIP = f"{RES}/skipped_tracks.json"


def skipped():
    return json.load(open(SKIP)) if os.path.exists(SKIP) else []


def task3():
    L.check_label_hash()
    plan = [("C", list(L.TRACKS)), ("Q", L.Q_PRIORITY)]
    for fmt, tracks in plan:
        odir = f"{RES}/pairwise/{fmt}"; os.makedirs(odir, exist_ok=True)
        L.progress(f"작업3 형식 {fmt} 시작 ({len(tracks)}개 트랙 × 5개 도메인)")
        for d in L.DOMS:
            meta = L.load(d); X = None; groups = meta.entity_group.to_numpy()
            for t in tracks:
                out = f"{odir}/{d}__{t}.json"
                if os.path.exists(out) or any(s["domain"] == d and s["track"] == t and s["format"] == fmt for s in skipped()):
                    continue
                pos, neg = L.TRACKS[t]
                pm, nm = L.mask(meta, pos), L.mask(meta, neg)
                assert not (pm & nm).any()
                idx = np.where(pm | nm)[0]
                y = pm[idx].astype(int); mn = int(min(y.sum(), (1 - y).sum()))
                if X is None and mn >= 10:
                    X = L.vectors(d, fmt)
                pred = L.predicted_seconds(len(idx), mn); lim = max(1800.0, 3 * pred)
                L.set_deadline(lim); t0 = time.time()
                try:
                    r = E5.run(X[idx] if mn >= 10 else np.zeros((len(idx), 1, 1)), y, groups[idx], meta.iloc[idx].reset_index(drop=True), d, t, odir)
                except L.TrackTimeout:
                    L.set_deadline(None)
                    sk = skipped(); sk.append({"domain": d, "track": t, "format": fmt, "n": int(len(idx)), "minority": mn, "predicted_s": round(pred), "limit_s": round(lim),
                                               "elapsed_s": round(time.time() - t0), "reason": "예상 시간의 3배 초과"})
                    json.dump(sk, open(SKIP, "w"), indent=1, ensure_ascii=False)
                    L.progress(f"  {fmt} {d}/{t} 건너뜀(예상 {pred:.0f}s의 3배 초과)"); continue
                L.set_deadline(None)
                if L.has_nonfinite({k: v for k, v in r.items() if k not in ("strata",)}):
                    L.halt(f"NaN/inf 발생: {fmt} {d}/{t}")
            del X
        L.progress(f"작업3 형식 {fmt} 종료")


def cboot(stat, groups, B, seed):
    mem = [np.where(groups == u)[0] for u in np.unique(groups)]
    rng = np.random.RandomState(seed); v = []
    for _ in range(B):
        idx = np.concatenate([mem[j] for j in rng.randint(0, len(mem), len(mem))])
        s = stat(idx)
        if s is not None:
            v.append(s)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]


def seed(*p):
    return int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:4], "big")


def task4():
    """교차전이: 기원 a의 ST_a vs F_a(작업3 T04/T05/T06 형식 C 대표층)로 전체 학습 → 기원 b의 ST_b vs F_b에 적용(재학습 없음).
    step54 교차전이와 같은 방식(GPULogisticRegression C=1 balanced, 대표층 1개). 그룹 분리 전이: 학습에 등장한 정답 개체의 시험 문항 제외."""
    L.progress("작업4 교차전이 시작")
    ORG = {"R": "T04", "H": "T05", "U": "T06"}
    DIRS = {"X1": ("R", "H"), "X2": ("R", "U"), "X3": ("H", "R"), "X4": ("H", "U"), "X5": ("U", "R"), "X6": ("U", "H")}
    rows = []
    for d in L.DOMS:
        meta = L.load(d); X = None; groups = meta.entity_group.to_numpy()
        for x, (a, b) in DIRS.items():
            r = {"domain": d, "dir": x, "train": f"ST_{a} vs F_{a}", "test": f"ST_{b} vs F_{b}"}
            tj = json.load(open(f"{RES}/pairwise/C/{d}__{ORG[a]}.json"))
            tr = np.where(L.mask(meta, [f"ST_{a}", f"F_{a}"]))[0]; te = np.where(L.mask(meta, [f"ST_{b}", f"F_{b}"]))[0]
            ytr = (meta.grp.to_numpy()[tr] == f"ST_{a}").astype(int); yte = (meta.grp.to_numpy()[te] == f"ST_{b}").astype(int)
            r.update({"n_train": f"{int(ytr.sum())}/{int((1 - ytr).sum())}", "n_test": f"{int(yte.sum())}/{int((1 - yte).sum())}",
                      "ent_test": f"{len(set(groups[te][yte == 1]))}/{len(set(groups[te][yte == 0]))}"})
            if "nested" not in tj or min(yte.sum(), (1 - yte).sum()) < 10:
                r["note"] = "표본부족(학습 트랙 미계산 또는 시험 소수 클래스 n<10)"; rows.append(r); continue
            if X is None:
                X = L.vectors(d, "C")
            Lr = tj["nested"]["representative_layer"] - 1
            m = GPULogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(np.asarray(X[tr][:, Lr, :], np.float32), ytr)
            p = m.predict_proba(np.asarray(X[te][:, Lr, :], np.float32))[:, 1]
            gte = groups[te]
            st = lambda ii: float(roc_auc_score(yte[ii], p[ii])) if 0 < yte[ii].sum() < len(ii) else None
            r.update({"layer": Lr + 1, "indomain_auc": tj["nested"]["mean_auc"], "transfer_auc": float(roc_auc_score(yte, p)),
                      "transfer_ci": cboot(st, gte, 2500, seed(d, x, "transfer_boot"))})
            r["ratio"] = r["transfer_auc"] / r["indomain_auc"]
            seen = set(groups[tr]); keep = np.array([g not in seen for g in gte])
            yk = yte[keep]
            if keep.sum() and 0 < yk.sum() < keep.sum():
                r["group_sep_auc"] = float(roc_auc_score(yk, p[keep])); r["group_sep_n"] = f"{int(yk.sum())}/{int((1 - yk).sum())}"
            else:
                r["group_sep_auc"] = None; r["group_sep_n"] = f"{int(yk.sum())}/{int((1 - yk).sum())}" if keep.sum() else "0/0"
            ms = meta.iloc[te]
            wc = ms.greedy_response_word_count.to_numpy(float)
            r["baseline_test"] = {k: E.baseline_auc(v, yte, gte)[0] for k, v in [("popularity", ms.popularity_proxy.to_numpy(float)),
                                  ("surface", ms[["name_length", "question_token_len"]].to_numpy(float)), ("length", wc)]}
            r["baseline_test"]["first_word"] = first_word_auc(ms.first_word.to_numpy(), yte, gte)
            if L.has_nonfinite(r):
                L.halt(f"NaN/inf 발생: 교차전이 {d}/{x}")
            rows.append(r); E.log(f"[transfer] {d} {x} {r.get('transfer_auc')}")
        X = None
    json.dump(rows, open(f"{RES}/transfer.json", "w"), indent=1, ensure_ascii=False, default=str)
    L.progress("작업4 교차전이 종료")


def task5():
    """층별 AUC: 트랙마다 32개 층 × (바깥 그룹 5-fold × 5회 반복) — step71 curve_run 그대로. 우선순위 T01~T06, T13~T18 → T07~T12. 형식 C 전부 + 형식 Q 우선 8개."""
    order = ["T01", "T02", "T03", "T04", "T05", "T06", "T13", "T14", "T15", "T16", "T17", "T18", "T07", "T08", "T09", "T10", "T11", "T12"]
    for fmt, tracks in [("C", order), ("Q", [t for t in order if t in L.Q_PRIORITY])]:
        odir = f"{RES}/layerwise/{fmt}"; os.makedirs(odir, exist_ok=True)
        L.progress(f"작업5 층별 AUC 형식 {fmt} 시작")
        for t in tracks:
            for d in L.DOMS:
                out = f"{odir}/{d}__{t}.json"
                if os.path.exists(out):
                    continue
                pj = f"{RES}/pairwise/{fmt}/{d}__{t}.json"
                if not os.path.exists(pj):
                    json.dump({"domain": d, "track": t, "note": "작업3 결과 없음(건너뜀)"}, open(out, "w")); continue
                tj = json.load(open(pj))
                if "nested" not in tj:
                    json.dump({"domain": d, "track": t, "note": tj.get("sample_note")}, open(out, "w")); continue
                meta = L.load(d); pos, neg = L.TRACKS[t]
                pm, nm = L.mask(meta, pos), L.mask(meta, neg); idx = np.where(pm | nm)[0]
                y = pm[idx].astype(int); g = meta.entity_group.to_numpy()[idx]
                X = L.vectors(d, fmt)[idx]
                mn = int(min(y.sum(), (1 - y).sum())); pred = 0.33 * L.predicted_seconds(len(idx), mn)
                L.set_deadline(max(1800.0, 3 * pred)); t0 = time.time()
                try:
                    c = eng.curve_run(X, y, g, d, t)
                except L.TrackTimeout:
                    L.set_deadline(None)
                    json.dump({"domain": d, "track": t, "note": "예상 시간의 3배 초과로 건너뜀"}, open(out, "w"))
                    L.progress(f"  층별 {fmt} {d}/{t} 건너뜀"); continue
                L.set_deadline(None)
                c.update({"domain": d, "track": t, "format": fmt, "representative_layer": tj["nested"]["representative_layer"],
                          "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "ent_pos": len(set(g[y == 1])), "ent_neg": len(set(g[y == 0])),
                          "elapsed_seconds": round(time.time() - t0, 1)})
                if any(not np.isfinite(v) for v in c["layer_mean_auc"]):
                    L.halt(f"NaN/inf 발생: 층별 {fmt} {d}/{t}")
                json.dump(c, open(out, "w"), indent=1)
                E.log(f"[layerwise] {fmt} {d}/{t} max {c['legacy_max_auc']:.3f} {c['elapsed_seconds']}s")
                del X
        L.progress(f"작업5 층별 AUC 형식 {fmt} 종료")


if __name__ == "__main__":
    {"task3": task3, "task4": task4, "task5": task5}[sys.argv[1]]()
