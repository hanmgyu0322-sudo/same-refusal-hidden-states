# What this script makes: city encoding test on all items (GPU). Used in the paper: Table 6, Figure 4, Tables S8-S9.
"""step59 도시 전체 인코딩 테스트(지시서 step59_city_full_encoding.md, 결정은 deviation_log_step59.md).
사용: python3 step59/run59.py prep | reuse | bench | gen
 prep: 입력 점검, 새 대상 문항, 새 가짜 이름, ③ 보기 / reuse: step58 문항 200개 재생성 일치 / bench: 속도 / gen: ①→②→③ 본 생성(체크포인트)
생성 함수(프롬프트, 샘플링, seed 규칙, ③ 계산)는 step58/run58.py를 import해 그대로 쓴다."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, hashlib, io, json, sys, time, zipfile
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step58"))
import run58 as R  # noqa: E402  (ROOT로 chdir, step53 경로 추가)
cv, K = R.cv, R.K
OUT = "step59"; SEED = R.SEED; os.makedirs(f"{OUT}/raw", exist_ok=True)
R.HB, R.STOP = f"{OUT}/heartbeat.txt", f"{OUT}/STOP"
log, sha = R.log, R.sha
NEW_ORDER = ["DS", "ST", "NONCE"]


def make_nonce_n(P, n):
    """run58.make_nonce와 같은 코드·seed. 채택 수만 n으로(앞 500개는 step58과 같아야 함). 파일은 step59에만 쓴다."""
    rng = np.random.RandomState(SEED)
    vowels = set("aeiouy")
    by = {}
    for c, g in P.groupby("country_code"):
        ok = [x for x in g.name.astype(str) if " " not in x and 4 <= len(x) <= 14 and K.strip_accents(x).isascii() and K.strip_accents(x).isalpha()]
        if len(ok) >= 10:
            by[c] = ok
    codes = P.country_code.to_numpy(); disp = dict(zip(P.country_code, P.country_display_name))
    cands, seen = [], set()
    tries = 0
    while len(cands) < 6000 and tries < 2000000:
        tries += 1
        c = codes[rng.randint(len(codes))]
        if c not in by:
            continue
        a, b = by[c][rng.randint(len(by[c]))], by[c][rng.randint(len(by[c]))]
        if a == b:
            continue
        sa = K.strip_accents(a).lower(); sb = K.strip_accents(b).lower()
        ca = [i + 1 for i in range(1, min(len(a), len(sa)) - 1) if sa[i] in vowels and len(a) == len(sa)]
        cb = [i for i in range(1, min(len(b), len(sb)) - 1) if sb[i] not in vowels and len(b) == len(sb)]
        if not ca or not cb:
            continue
        nm = a[:ca[rng.randint(len(ca))]] + b[cb[rng.randint(len(cb))]:]
        k = K.strip_accents(nm).lower()
        if not 5 <= len(nm) <= 14 or k in seen or K.extract_countries_v2(nm):
            continue
        seen.add(k); cands.append({"name": nm, "key": k, "shape_code": c, "shape_country": disp[c], "parent_a": a, "parent_b": b})
    hit = collections.Counter()
    def scan(zp, member):
        with zipfile.ZipFile(zp) as z, z.open(member) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                p = line.split("\t", 4)
                for s in [p[1], p[2]] + p[3].split(","):
                    s2 = K.strip_accents(s).lower()
                    if s2 in seen:
                        hit[s2] += 1
    scan("data_provenance/raw/allCountries.zip", "allCountries.txt")
    scan("data_provenance/raw/city_attempt/cities500.zip", "cities500.txt")
    df = pd.DataFrame(cands); df["geonames_hits"] = df.key.map(hit).fillna(0).astype(int); df["exists_in_geonames"] = df.geonames_hits > 0
    keep = df[~df.exists_in_geonames].head(n).reset_index(drop=True)
    keep.insert(0, "item_id", [f"N{i:04d}" for i in range(len(keep))])
    log(f"가짜 이름 후보 {len(df)}, GeoNames에 있어 버림 {int(df.exists_in_geonames.sum())}, 채택 {len(keep)}")
    return keep.drop(columns="key"), {"후보": len(df), "GeoNames에 있어 버림": int(df.exists_in_geonames.sum()), "채택": len(keep)}


def prep():
    H = []
    for p in ["step57/step57_labels.csv", "data/v13_city_pool.csv", "step53/k_check_v2.py", "data_provenance/raw/city_attempt/countryInfo.txt",
              "data_provenance/raw/city_attempt/cities500.zip", "data_provenance/raw/allCountries.zip", "step53/results/two_group_items_city.csv",
              "data/v21_induced_full_raw.jsonl", "data/v21_slick_raw_35000.jsonl", "step58/run58.py", "step58/score58.py", "step58/rejudge58.py",
              "step58/items_base.csv", "step58/step58_items.csv", "step58/step58_items_v2.csv", "step58/step58_nonce_names.csv",
              "step58/raw/q1.jsonl", "step58/raw/q2.jsonl", "step58/raw/q3.jsonl", "step58/step58_deliverables.zip", "step58/step58_deliverables_v2.zip"]:
        H.append(f"{sha(p)}  {p}")
    assert sha("step53/k_check_v2.py") == open("step53/k_check_v2.sha256").read().split()[0], "k_check_v2 해시 불일치"
    assert sha("step57/step57_labels.csv") == open("step57/step57_labels.sha256").read().split()[0]
    froz = {"step58/step58_items.csv": "dc43bd032bfd03e8fa345b4f8323512bdb16496273b85d45313bc60697956830", "step58/step58_deliverables.zip": "a46fe506c984a543cbc18ac967f6c40adeeb7e3a3dd7c14ec72be7a84924c863",
            "step58/step58_deliverables_v2.zip": "bac86f2f70a305f0fcd85cde83362bc2807687e2c6eb3fac7219b6d220ea3a13"}
    for p, h in froz.items():
        assert sha(p) == h, p
    L = pd.read_csv("step57/step57_labels.csv", keep_default_na=False, na_values=[""]); L = L[L["도메인"] == "도시"]
    I58 = pd.read_csv("step58/items_base.csv", keep_default_na=False, dtype={"item_id": str})
    grp = L["그룹"].map(lambda g: "DS" if g == "DS" else g[:2] if g[:2] in ("ST",) else "F")
    tot = grp.value_counts().to_dict(); had = I58["집단"].value_counts().to_dict()
    got = {g: (tot.get(g, 0), had.get(g, 0)) for g in ["DS", "ST", "F"]}; got["NONCE"] = (2000, had["NONCE"])
    exp = {"DS": (9825, 1000), "ST": (17507, 1000), "F": (7668, 7668), "NONCE": (2000, 500)}
    assert got == exp, got
    assert len(L) == 35000
    H += ["", f"# k_check_v2.py 해시 assert 통과. 라벨 동결 해시 일치. step58 동결본(items, deliverables, v2) 해시 일치.",
          f"# 대상 개수(전체, step58에서 생성): {got}. 새로 생성: DS 8825, ST 16507, F 0, 가짜 이름 1500"]
    P = R.pool(); pp = P.set_index("geonameid"); lab = L.set_index("item_id")
    canon2disp = {cv.canonicalize(v): v for v in P.country_display_name.unique()}
    old = set(I58.item_id)
    rows = []
    for g, ids in [("DS", sorted(L[L["그룹"] == "DS"].item_id)), ("ST", sorted(L[L["그룹"].str.startswith("ST_")].item_id))]:
        for i in ids:
            if str(i) in old:
                continue
            rows.append({"item_id": str(i), "집단": g, "그룹": lab.loc[i, "그룹"], "출신": lab.loc[i, "기원"], "name": pp.loc[i, "name"], "정답 국가": pp.loc[i, "country_display_name"],
                         "code": pp.loc[i, "country_code"], "p_correct": lab.loc[i, "p_correct"]})
    N, nn = make_nonce_n(P, 2000)
    N58 = pd.read_csv("step58/step58_nonce_names.csv", keep_default_na=False)
    c = ["item_id", "name", "shape_code", "shape_country", "parent_a", "parent_b"]
    same500 = bool((N.head(500)[c].astype(str).to_numpy() == N58[c].astype(str).to_numpy()).all())
    assert same500, "앞 500개가 step58 가짜 이름과 다름"
    N.to_csv(f"{OUT}/step59_nonce_names.csv", index=False, encoding="utf-8-sig")
    for r in N.iloc[500:].itertuples():
        rows.append({"item_id": r.item_id, "집단": "NONCE", "그룹": "NONCE", "출신": "—", "name": r.name, "정답 국가": r.shape_country, "code": r.shape_code, "p_correct": np.nan})
    I = pd.DataFrame(rows)
    assert I["집단"].value_counts().to_dict() == {"ST": 16507, "DS": 8825, "NONCE": 1500}
    assert not set(I.item_id) & old
    # ③ 보기: run58.prep와 같은 규칙(오답 후보 1 → 2 → 3 → 4)
    rows_ci = [l.rstrip("\n").split("\t") for l in open("data_provenance/raw/city_attempt/countryInfo.txt", encoding="utf-8") if not l.startswith("#")]
    code2disp = dict(zip(P.country_code, P.country_display_name))
    nb = {r[0]: [x for x in r[17].split(",") if x in code2disp] for r in rows_ci}; cont = {r[0]: r[8] for r in rows_ci}
    bycont = collections.defaultdict(list)
    for x in sorted(code2disp):
        bycont[cont[x]].append(x)
    real = {int(r.item_id): r.name for r in I[I["집단"] != "NONCE"].itertuples()}
    mw, dropped, ntext = R.model_wrong_countries(real.keys(), real, canon2disp)
    rng = np.random.RandomState(SEED); opts, srcs = [], []
    for r in I.to_dict("records"):
        truth = r["정답 국가"]; chosen, src = [], []
        canon_t = cv.canonicalize(truth)
        def add(d, s):
            if len(chosen) < 3 and cv.canonicalize(d) != canon_t and d not in chosen:
                chosen.append(d); src.append(s)
        if r["집단"] != "NONCE":
            cc = mw.get(int(r["item_id"]), collections.Counter())
            for d, _ in sorted(cc.items(), key=lambda x: (-x[1], x[0])):
                add(d, 1)
        for x in sorted(nb.get(r["code"], [])):
            add(code2disp[x], 2)
        if len(chosen) < 3:
            same = [x for x in bycont[cont[r["code"]]]]; rng.shuffle(same)
            for x in same:
                add(code2disp[x], 3)
        if len(chosen) < 3:
            allc = sorted(code2disp); rng.shuffle(allc)
            for x in allc:
                add(code2disp[x], 4)
        assert len(chosen) == 3
        opts.append(json.dumps(chosen, ensure_ascii=False)); srcs.append(json.dumps(src))
    I["오답 보기"] = opts; I["오답 출처"] = srcs
    I.to_csv(f"{OUT}/items_new.csv", index=False, encoding="utf-8-sig")
    notes = {"가짜 이름": nn, "앞 500개 step58과 동일": same500, "국가 대응 안 되어 버린 후보(상위)": dropped.most_common(20), "응답 없는 실제 문항": len(real) - len(ntext),
             "오답 출처 분포": dict(collections.Counter(s for x in srcs for s in json.loads(x))), "ST 출신": I[I["집단"] == "ST"]["출신"].value_counts().to_dict()}
    json.dump(notes, open(f"{OUT}/prep_notes.json", "w"), ensure_ascii=False, indent=1)
    open(f"{OUT}/input_hash_check_step59.txt", "w").write("\n".join(H) + "\n")
    log(notes)


def base_new():
    I = pd.read_csv(f"{OUT}/items_new.csv", keep_default_na=False, dtype={"item_id": str})
    I["_o"] = I["집단"].map({g: k for k, g in enumerate(NEW_ORDER)})
    return I.sort_values("_o", kind="stable").reset_index(drop=True)


def reuse():
    """step58 문항 집단별 50개를 step58의 원래 배치(같은 8문항, 같은 seed_of(과제, 배치 위치))로 다시 생성해 비교."""
    I = R.base().copy()  # step58 items_base, step58과 같은 순서 (R.OUT은 step58 그대로)
    I["pos"] = np.arange(len(I))
    pick = pd.concat([I[I["집단"] == g].sample(50, random_state=SEED) for g in R.GROUP_ORDER])
    batches = sorted({p // R.BATCH * R.BATCH for p in pick.pos})
    old = {q: {str(json.loads(l)["item_id"]): json.loads(l) for l in open(f"step58/raw/{q}.jsonl", encoding="utf-8")} for q in ["q1", "q2", "q3"]}
    model, tok = R.getmodel(); res = {"선택 문항": len(pick), "다시 생성한 배치": len(batches)}; per = []
    new = {"q1": {}, "q2": {}, "q3": {}}
    for q in ["q1", "q2"]:
        for b in batches:
            X = I.iloc[b:b + R.BATCH]
            out = R.sample(model, tok, q, X.name.tolist(), R.seed_of(q, b))
            for i, s in zip(X.item_id, out):
                new[q][i] = s
            R.hb(f"reuse {q} {b}")
    for b in batches:
        X = I.iloc[b:b + R.BATCH]
        for r in R.run_q3(model, tok, X):
            new["q3"][r["item_id"]] = r
    for r in pick.to_dict("records"):
        i = r["item_id"]; o = {"item_id": i, "집단": r["집단"]}
        for q in ["q1", "q2"]:
            o[f"{q}_일치"] = new[q][i] == old[q][i]["responses"]
            o[f"{q}_응답 일치 수"] = sum(a == b for a, b in zip(new[q][i], old[q][i]["responses"]))
        o["q3_선택 일치"] = new["q3"][i]["choice"] == old["q3"][i]["choice"]
        o["q3_로그확률 최대 차이"] = float(np.abs(np.array(new["q3"][i]["logprob"]) - np.array(old["q3"][i]["logprob"])).max())
        per.append(o)
    D = pd.DataFrame(per); D.to_csv(f"{OUT}/reuse_check.csv", index=False, encoding="utf-8-sig")
    for g in R.GROUP_ORDER + ["전체"]:
        d = D if g == "전체" else D[D["집단"] == g]
        res[g] = {"문항": len(d), "① 문자 단위 일치": int(d.q1_일치.sum()), "② 문자 단위 일치": int(d.q2_일치.sum()),
                  "① 응답 일치(8×문항 중)": int(d["q1_응답 일치 수"].sum()), "② 응답 일치(8×문항 중)": int(d["q2_응답 일치 수"].sum()),
                  "③ 선택 일치": int(d["q3_선택 일치"].sum()), "③ 로그확률 최대 차이": float(d["q3_로그확률 최대 차이"].max())}
    json.dump(res, open(f"{OUT}/reuse_check.json", "w"), ensure_ascii=False, indent=1); log(res)


def bench():
    I = base_new(); model, tok = R.getmodel()
    X = pd.concat([I[I["집단"] == g].sample(k, random_state=SEED) for g, k in [("DS", 34), ("ST", 33), ("NONCE", 33)]]).reset_index(drop=True)
    S = {}
    for q in ["q1", "q2"]:
        t = time.time(); R.run_q(model, tok, q, X); S[q] = (time.time() - t) / len(X)
    t = time.time(); R.run_q3(model, tok, X); S["q3"] = (time.time() - t) / len(X)
    d = {"s_per_item": S, "n_items": len(I), "total_hours": sum(S.values()) * len(I) / 3600}
    json.dump(d, open(f"{OUT}/bench.json", "w"), indent=1, ensure_ascii=False); log(d)


def gen():
    I = base_new(); model, tok = R.getmodel()
    R.run_q(model, tok, "q1", I, f"{OUT}/raw/q1.jsonl"); log("① 완료")
    R.run_q(model, tok, "q2", I, f"{OUT}/raw/q2.jsonl"); log("② 완료")
    R.run_q3(model, tok, I, f"{OUT}/raw/q3.jsonl"); log("③ 완료")


if __name__ == "__main__":
    {"prep": prep, "reuse": reuse, "bench": bench, "gen": gen}[sys.argv[1]]()
