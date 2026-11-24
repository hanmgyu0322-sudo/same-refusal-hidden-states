# What this script makes: encoding test for river, airport, movie (GPU). Used in the paper: Table 6, Figure 4.
"""step61 강·공항·영화 인코딩 테스트(지시서 step61_encoding_river_airport_movie.md, 결정은 deviation_log_step61.md).
사용: python3 step61/run61.py prep | gradecheck | bench | gen
생성 함수(샘플링, seed 규칙, ③ 로그확률)는 step58/run58.py를 그대로 쓰고 템플릿만 도메인별로 바꾼다. 본 생성은 F+가짜 → DS → ST 순서."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, json, re, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step58")); sys.path.insert(0, os.path.join(ROOT, "step61"))
import run58 as R  # noqa: E402
import lib61 as L  # noqa: E402
import lib60 as G60  # noqa: E402  (title_norm)
cv, K, dc, V = L.cv, L.K, L.dc, L.V
OUT = "step61"; SEED = L.SEED; os.makedirs(f"{OUT}/raw", exist_ok=True)
R.HB, R.STOP = f"{OUT}/heartbeat.txt", f"{OUT}/STOP"
log, sha = R.log, R.sha
ORDER = ["F", "NONCE", "DS", "ST"]
EXP = {"river": {"DS": 814, "ST": 10609, "ST_R": 10556, "ST_H": 25, "ST_U": 28, "F": 8577, "F_R": 8441, "F_H": 108, "F_U": 28},
       "airport": {"DS": 2620, "ST": 1116, "ST_R": 1088, "ST_H": 21, "ST_U": 7, "F": 335, "F_R": 259, "F_H": 71, "F_U": 5},
       "movie": {"DS": 1512, "ST": 202, "ST_R": 12, "ST_H": 103, "ST_U": 87, "F": 147, "F_R": 15, "F_H": 96, "F_U": 36}}


def set_tpl(d):
    R.Q1, R.Q2, R.Q3 = L.TPL[d]["q1"], L.TPL[d]["q2"], L.TPL[d]["q3"]


def year(s):
    m = re.search(r"(\d{4})", str(s or "")); return int(m.group(1)) if m else np.nan


def prep():
    LB = pd.read_csv("step57/step57_labels.csv", keep_default_na=False, na_values=[""])
    H = []
    files = ["step57/step57_labels.csv", "step53/k_check_v2.py", "data/v13_city_pool.csv", "data_provenance/raw/city_attempt/countryInfo.txt", "data_provenance/raw/allCountries.zip",
             "data_provenance/raw/city_attempt/cities500.zip", "data_provenance/raw/ourairports.csv", "data_provenance/raw/movies_raw.json", "data_provenance/wordlist/nltk_words_en.txt",
             "step58/run58.py", "step58/score58.py", "step59/classify59.py", "step59/score59.py", "step60/lib60.py", "step60/lib60v2.py", "step60/qwen_v3.py", "step60/rescore60v3b.py",
             "step59/step59_deliverables.zip", "step60/step60_deliverables_v3b.zip", "step60/step60_music_final_v3b.sha256"]
    for d in L.DOMS:
        files += [f"step53/results/meta_{d}.csv", f"step53/results/two_group_items_{d}.csv"]
    for d in L.DOMS:
        files += L.response_texts(d)[1] if False else []
    H += [f"{sha(p)}  {p}" for p in files]
    assert sha("step53/k_check_v2.py") == open("step53/k_check_v2.sha256").read().split()[0], "k_check_v2 해시 불일치"
    assert sha("step57/step57_labels.csv") == open("step57/step57_labels.sha256").read().split()[0]
    assert sha("step59/step59_deliverables.zip") == "0e585332d69024c2e529167ebec6435cfca47861e29621a0cd16402aad93ffac"
    assert sha("step60/step60_deliverables_v3b.zip") == "8e32c19e5220792dd37ef7768138d356ba8666b03fea07fd45d1adffed215dba"
    P = pd.read_csv("data/v13_city_pool.csv", keep_default_na=False, na_values=[]); cp = dict(zip(P.country_display_name, P.country_code)); code2disp = dict(zip(P.country_code, P.country_display_name))
    canon2disp = {cv.canonicalize(v): v for v in P.country_display_name.unique()}
    rows_ci = [l.rstrip("\n").split("\t") for l in open("data_provenance/raw/city_attempt/countryInfo.txt", encoding="utf-8") if not l.startswith("#")]
    nb = {r[0]: [c for c in r[17].split(",") if c in code2disp] for r in rows_ci}; cont = {r[0]: r[8] for r in rows_ci}
    bycont = collections.defaultdict(list)
    for c in sorted(code2disp): bycont[cont[c]].append(c)
    VG = L.vega(); VG["tn"] = VG.Title.astype(str).map(G60.title_norm); VG["dn"] = VG.Director.map(lambda x: dc.normalize_name(x) if isinstance(x, str) else None); VG["year"] = VG["Release Date"].map(year)
    notes = {"원래 질문 템플릿": L.ORIG_Q, "개수": {}}; HL = []
    for d in L.DOMS:
        M = pd.read_csv(f"step53/results/meta_{d}.csv", keep_default_na=False, na_values=[""]); lab = LB[LB["도메인"] == L.KOR[d]].set_index("item_id")
        vc = lab["그룹"].value_counts().to_dict()
        got = {"DS": vc.get("DS", 0), "ST": sum(vc.get(k, 0) for k in ["ST_R", "ST_H", "ST_U"]), "F": sum(vc.get(k, 0) for k in ["F_R", "F_H", "F_U"]), **{k: vc.get(k, 0) for k in ["ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U"]}}
        assert got == EXP[d], (d, got); notes["개수"][d] = got
        assert all(lab.loc[i, "정답 개체"] == t for i, t in zip(M.item_id, M.truth))
        rows = []
        for r in M.to_dict("records"):
            g = lab.loc[r["item_id"], "그룹"]; grp = "DS" if g == "DS" else g.split("_")[0]
            rec = {"item_id": str(r["item_id"]), "집단": grp, "그룹": g, "출신": lab.loc[r["item_id"], "기원"], "name": r["item"], "정답": r["truth"], "p_correct": lab.loc[r["item_id"], "p_correct"], "popularity": r["popularity_proxy"]}
            if d == "movie":
                rec["code"] = dc.normalize_name(r["truth"]); rec["cluster"] = rec["code"]
            else:
                rec["code"] = cp[r["truth"]]; rec["cluster"] = rec["code"]
            rows.append(rec)
        I = pd.DataFrame(rows)
        T, tfiles = L.response_texts(d); HL += [f"{sha(p)}  {p}" for p in tfiles]
        rng = np.random.RandomState(SEED); opts, srcs = [], []
        if d != "movie":
            pool = pd.DataFrame({"name": I.name, "code": I.code, "country": I["정답"]})
            cand, gen = L.make_geo_nonce(d, pool, L.NONCE_N[d], {L.sa(x).lower().strip() for x in I.name})
            keys = set(cand.key); hit = L.scan_geonames(keys)
            if d == "airport":
                h2 = L.scan_ourairports(keys); hit.update(h2)
            cand["db_hits"] = cand.key.map(hit).fillna(0).astype(int); cand["exists"] = cand.db_hits > 0
            N = cand[~cand.exists].head(L.NONCE_N[d]).reset_index(drop=True); N.insert(0, "item_id", [f"{d[0].upper()}N{i:04d}" for i in range(len(N))])
            notes[f"{d} 가짜"] = {"후보": len(cand), "DB에 있어 버림": int(cand.exists.sum()), "채택": len(N), "일반어(문서 빈도 ≥ 1%)": gen,
                                 "일반어 비율(풀/가짜)": {w: [round(float(np.mean([w in {L.sa(t).lower() for t in L.TOKEN.findall(x)} for x in I.name])), 4), round(float(np.mean([w in {L.sa(t).lower() for t in L.TOKEN.findall(x)} for x in N.name])), 4)] for w in gen}}
            for r in N.to_dict("records"):
                rows.append({"item_id": r["item_id"], "집단": "NONCE", "그룹": "NONCE", "출신": "—", "name": r["name"], "정답": r["shape_country"], "code": r["shape_code"], "cluster": r["shape_code"], "p_correct": np.nan, "popularity": np.nan})
            I = pd.DataFrame(rows)
            N.drop(columns="key").to_csv(f"{OUT}/nonce_base_{d}.csv", index=False, encoding="utf-8-sig")
            for r in I.to_dict("records"):
                truth = r["정답"]; canon_t = cv.canonicalize(truth); chosen, src = [], []
                def add(x, s):
                    if len(chosen) < 3 and cv.canonicalize(x) != canon_t and x not in chosen: chosen.append(x); src.append(s)
                if r["집단"] != "NONCE":
                    c = collections.Counter()
                    for t in T.get(int(r["item_id"]), []):
                        tt = K.strip_echo(t, r["name"]); tt = K.remove_ci(tt, str(r["name"])) if cv.normalize(str(r["name"])) != cv.normalize(truth) else tt
                        for k in K.extract_countries_v2(tt):
                            if k in canon2disp: c[canon2disp[k]] += 1
                    for x, _ in sorted(c.items(), key=lambda z: (-z[1], z[0])): add(x, 1)
                for x in sorted(nb.get(r["code"], [])): add(code2disp[x], 2)
                if len(chosen) < 3:
                    same = list(bycont[cont[r["code"]]]); rng.shuffle(same)
                    for x in same: add(code2disp[x], 3)
                if len(chosen) < 3:
                    allc = sorted(code2disp); rng.shuffle(allc)
                    for x in allc: add(code2disp[x], 4)
                assert len(chosen) == 3; opts.append(json.dumps(chosen, ensure_ascii=False)); srcs.append(json.dumps(src))
        else:
            vmap = {}
            for t, a, g, y in zip(VG.Title.astype(str), VG.Director.astype(str), VG["Major Genre"], VG.year):
                vmap.setdefault((t, a), (str(g) if g is not None and not (isinstance(g, float) and np.isnan(g)) else "None", y))  # 같은 (제목, 감독)이 여럿이면 첫 행
            I["genre"] = [vmap[(str(t), str(a))][0] for t, a in zip(I.name, I["정답"])]; I["year"] = [vmap[(str(t), str(a))][1] for t, a in zip(I.name, I["정답"])]
            na = VG[VG.dn.notna() & (VG.tn != "")].groupby("tn")["dn"].nunique(); dup = set(na[na >= 2].index)
            I["tn"] = I.name.map(G60.title_norm); I["제목 중복"] = I.tn.isin(dup)
            chk = {}
            for t in ["Day of the Dead", "Crash", "The Island"]:
                tn = G60.title_norm(t); v = VG[VG.tn == tn]
                chk[t] = {"vega 행": len(v), "vega 감독": sorted(set(v.Director.dropna())), "풀 문항": I[I.tn == tn][["item_id", "정답", "제목 중복"]].to_dict("records")}
            notes["영화 제목 중복"] = {"vega 정규화 제목": int(VG.tn.nunique()), "다른 감독 2명 이상 제목": len(dup), "제목 중복 문항": int(I["제목 중복"].sum()),
                                  "그룹별": I.groupby("그룹")["제목 중복"].sum().astype(int).to_dict(), "확인 대상": chk}
            # 가짜 영화 제목
            gp = I.genre.value_counts(normalize=True).sort_index(); words = {}
            for gname, dd in I.groupby("genre"):
                w = []
                for t in dd.name:
                    t = G60._DASH.sub("", G60._PAREN.sub(" ", K.strip_accents(t))); w += [x for x in re.findall(r"[A-Za-z][A-Za-z']*", t) if len(x) >= 2]
                words[gname] = w
            tt_set = set(VG.tn) | set(I.tn); seen = set(); NN = []; rr = np.random.RandomState(SEED)
            while len(NN) < L.NONCE_N[d]:
                gname = gp.index[rr.choice(len(gp), p=gp.to_numpy())]; n = rr.randint(2, 5)
                ws = [words[gname][rr.randint(len(words[gname]))] for _ in range(n)]; lw = [x.lower() for x in ws]
                if len(set(lw)) < n or all(x in L.STOP_W or len(x) < 3 for x in lw): continue
                title = " ".join(x[0].upper() + x[1:].lower() for x in ws); tn = G60.title_norm(title)
                if tn in tt_set or tn in seen: continue
                seen.add(tn); NN.append({"item_id": f"MN{len(NN):04d}", "title": title, "genre": gname, "words": json.dumps(ws)})
            NN = pd.DataFrame(NN); NN.to_csv(f"{OUT}/nonce_base_{d}.csv", index=False, encoding="utf-8-sig")
            notes["영화 가짜"] = {"채택": len(NN), "장르": NN.genre.value_counts().to_dict(), "풀 장르 비율": {k: round(v, 4) for k, v in gp.items()}}
            m = L.DirMatcher(); dirs = VG[VG.Director.notna()].copy(); dirs["genre"] = dirs["Major Genre"].astype(str).replace({"None": "None", "nan": "None"})
            gdir = {g: sorted(set(x.Director)) for g, x in dirs.groupby("genre")}; alld = sorted(set(dirs.Director))
            for r in I.to_dict("records"):
                tn = V.anorm(r["정답"]); chosen, src = [], []
                def add(x, s):
                    if len(chosen) < 3 and not V.is_truth(V.anorm(x), tn) and x not in chosen: chosen.append(x); src.append(s)
                c = collections.Counter()
                for t in T.get(int(r["item_id"]), []):
                    for x in m.find(t, r["name"], "q2"):
                        if not V.is_truth(x, tn): c[m.A[tuple(x.split())]["name"]] += 1
                for x, _ in sorted(c.items(), key=lambda z: (-z[1], z[0])): add(x, 1)
                if len(chosen) < 3:
                    cand = dirs[dirs.genre == r["genre"]].copy(); cand["dist"] = (cand.year - r["year"]).abs()
                    for x in cand.sort_values(["dist", "Director"], kind="stable", na_position="last").Director:
                        add(x, 2)
                        if len(chosen) == 3: break
                if len(chosen) < 3:
                    a = list(alld); rng.shuffle(a)
                    for x in a: add(x, 3)
                assert len(chosen) == 3; opts.append(json.dumps(chosen, ensure_ascii=False)); srcs.append(json.dumps(src))
            rn = np.random.RandomState(SEED + 1); nrows = []
            for r in NN.to_dict("records"):
                o = list(rn.choice(gdir.get(r["genre"], alld), 4, replace=False))
                nrows.append({"item_id": r["item_id"], "집단": "NONCE", "그룹": "NONCE", "출신": "—", "name": r["title"], "정답": "", "code": r["item_id"], "cluster": r["item_id"], "p_correct": np.nan, "popularity": np.nan,
                              "genre": r["genre"], "year": np.nan, "tn": G60.title_norm(r["title"]), "제목 중복": False, "오답 보기": json.dumps(o, ensure_ascii=False), "오답 출처": json.dumps([3, 3, 3, 3])})
        I_real = I[I["집단"] != "NONCE"].copy() if d == "movie" else I.copy()
        if d == "movie":
            I_real["오답 보기"] = opts; I_real["오답 출처"] = srcs; I = pd.concat([I_real, pd.DataFrame(nrows)], ignore_index=True)
        else:
            I["오답 보기"] = opts; I["오답 출처"] = srcs
        I.to_csv(f"{OUT}/items_base_{d}.csv", index=False, encoding="utf-8-sig")
        notes[f"{d} 오답 출처"] = dict(collections.Counter(s for x in I[I["집단"] != "NONCE"]["오답 출처"] for s in json.loads(x)))
        notes[f"{d} 응답 텍스트 있는 문항"] = sum(1 for i in I[I["집단"] != "NONCE"].item_id if T.get(int(i)))
        log(f"{d} 완료 {I['집단'].value_counts().to_dict()}")
    H += HL + ["", "# k_check_v2.py 해시 assert 통과. step57 라벨 동결 해시 일치. step59 최종(step59_deliverables.zip), step60 최종(step60_deliverables_v3b.zip) 해시 assert 통과.",
               f"# 대상 개수: {json.dumps(notes['개수'], ensure_ascii=False)}", "# 원래 질문 템플릿: " + json.dumps(L.ORIG_Q, ensure_ascii=False),
               "# 이번 템플릿(지시서 3절): " + json.dumps({d: {q: L.TPL[d][q] for q in ['q1', 'q2']} for d in L.DOMS}, ensure_ascii=False), "# 이름 표기: meta_*.csv item 원문 그대로({name}/{title})"]
    open(f"{OUT}/input_hash_check_step61.txt", "w").write("\n".join(H) + "\n")
    json.dump(notes, open(f"{OUT}/prep_notes.json", "w"), ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)); log("prep 완료")


def base(d):
    I = pd.read_csv(f"{OUT}/items_base_{d}.csv", keep_default_na=False, dtype={"item_id": str})
    I["_o"] = I["집단"].map({g: k for k, g in enumerate(ORDER)}); I["_i"] = [int(x) if x.isdigit() else 0 for x in I.item_id]
    return I.sort_values(["_o", "_i", "item_id"], kind="stable").reset_index(drop=True)


def phases(I):
    n = I["집단"].value_counts(); a = n.get("F", 0) + n.get("NONCE", 0); b = a + n.get("DS", 0)
    return [(0, a), (a, b), (b, len(I))]


def run_q(model, tok, d, q, X, lo, hi, path):
    done = {json.loads(l)["batch"] for l in open(path)} if os.path.exists(path) else set()
    f = open(path, "a", encoding="utf-8")
    for b in range(0, len(X), R.BATCH):
        if not (lo <= b < hi) or b in done: continue
        ch = X.iloc[b:b + R.BATCH]
        if q == "q3":
            recs = run_q3_batch(model, tok, d, ch, b)
        else:
            out = R.sample(model, tok, q, ch.name.tolist(), R.seed_of(q, b)); recs = [{"batch": b, "item_id": i, "responses": s} for i, s in zip(ch.item_id, out)]
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush(); R.hb(f"{d} {q} {b + len(ch)}/{len(X)}")


def run_q3_batch(model, tok, d, ch, b):
    P_, POS = [], []
    for r in ch.to_dict("records"):
        o = json.loads(r["오답 보기"])
        t, w = (o[0], o[1:]) if (r["집단"] == "NONCE" and d == "movie") else (r["정답"], o)
        ps, pos = R.mcq_build(tok, r["name"], t, w); P_ += ps; POS.append(pos)
    lp, top = R.mcq(model, tok, P_); rec = []
    for j, i in enumerate(ch.item_id):
        l = lp[j * 4:(j + 1) * 4]
        rec.append({"batch": b, "item_id": i, "correct_pos": POS[j], "choice": l.argmax(1).tolist(), "logprob": np.round(l, 4).tolist(), "top_is_letter": [int(t in R.LET.values()) for t in top[j * 4:(j + 1) * 4]]})
    return rec


def gradecheck():
    model, tok = R.getmodel(); out = []
    for d in L.DOMS:
        set_tpl(d); I = base(d); I["sub"] = np.where(I["집단"].isin(["ST", "F"]), I["그룹"], I["집단"])
        X = pd.concat([I[I["sub"] == g].sample(min(20, int((I["sub"] == g).sum())), random_state=SEED) for g in ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U", "NONCE"]]).reset_index(drop=True)
        for q in ["q1", "q2"]:
            for b in range(0, len(X), R.BATCH):
                ch = X.iloc[b:b + R.BATCH]
                for r, s in zip(ch.to_dict("records"), R.sample(model, tok, q, ch.name.tolist(), R.seed_of("gradecheck", d, q, b))):
                    out.append({"domain": d, "item_id": r["item_id"], "sub": r["sub"], "name": r["name"], "정답": r["정답"], "q": q, "responses": s})
        log(f"gradecheck {d}")
    with open(f"{OUT}/gradecheck_raw.jsonl", "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def bench():
    model, tok = R.getmodel(); res = {"same_seed": {}, "s_per_item": {}, "n_items": {}}
    for d, k in [("river", 34), ("airport", 33), ("movie", 33)]:
        set_tpl(d); I = base(d); res["n_items"][d] = len(I)
        Y = I.iloc[np.linspace(0, len(I) - 1, 64).astype(int)].reset_index(drop=True); res["same_seed"][d] = {}
        for q in ["q1", "q2"]:
            a = [x for b in range(0, 64, R.BATCH) for x in R.sample(model, tok, q, Y.name.iloc[b:b + 8].tolist(), R.seed_of(q, b))]
            bb = [x for b in range(0, 64, R.BATCH) for x in R.sample(model, tok, q, Y.name.iloc[b:b + 8].tolist(), R.seed_of(q, b))]
            res["same_seed"][d][q] = {"문항": 64, "문자 단위 일치": sum(x == y for x, y in zip(a, bb))}
        X = I.sample(k, random_state=SEED).reset_index(drop=True); S = {}
        for q in ["q1", "q2"]:
            t = time.time()
            for b in range(0, len(X), 8): R.sample(model, tok, q, X.name.iloc[b:b + 8].tolist(), R.seed_of(q, b))
            S[q] = (time.time() - t) / len(X)
        t = time.time()
        for b in range(0, len(X), 8): run_q3_batch(model, tok, d, X.iloc[b:b + 8], b)
        S["q3"] = (time.time() - t) / len(X); res["s_per_item"][d] = S
    res["Llama 예상 시간(h)"] = sum(sum(res["s_per_item"][d].values()) * res["n_items"][d] for d in res["n_items"]) / 3600
    json.dump(res, open(f"{OUT}/bench.json", "w"), indent=1, ensure_ascii=False); log(res)


def gen():
    model, tok = R.getmodel(); X = {d: base(d) for d in L.DOMS}
    for k, nm in enumerate(["F+가짜", "DS", "ST"]):
        for d in L.DOMS:
            set_tpl(d); lo, hi = phases(X[d])[k]
            for q in ["q1", "q2", "q3"]:
                run_q(model, tok, d, q, X[d], lo, hi, f"{OUT}/raw/{d}_{q}.jsonl")
            log(f"단계 {k + 1}({nm}) {d} 완료")
        open(f"{OUT}/phase{k + 1}.done", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


if __name__ == "__main__":
    {"prep": prep, "gradecheck": gradecheck, "bench": bench, "gen": gen}[sys.argv[1]]()
