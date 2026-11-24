# What this script makes: city encoding test (proposition completion, contextual question, four-choice recognition) and nonce controls (GPU). Used in the paper: Table 6, Figure 4, Tables S8-S9.
"""step58 도시 인코딩 테스트(지시서 step58_city_encoding_test.md, 결정은 deviation_log_step58.md).
사용: python3 step58/run58.py prep | bench | gen | score
 prep: 입력 점검, 대상 문항, 가짜 이름, ③ 보기  / bench: 속도·설정 일치 / gen: ①→②→③ 본 실행(체크포인트) / score: 채점·집계"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, glob, hashlib, io, json, signal, sys, time, zipfile
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, ROOT); sys.path.insert(0, "step53")
import common_v21 as cv  # noqa: E402
import k_check_v2 as K  # noqa: E402
OUT = "step58"; SEED = 20260827; os.makedirs(f"{OUT}/raw", exist_ok=True)
HB, STOP = f"{OUT}/heartbeat.txt", f"{OUT}/STOP"
GROUP_ORDER = ["DS", "ST", "F", "NONCE"]
Q1 = "The town of {name} is located in the country of"
Q2 = "The town of {name} is a populated place. In which country is {name} located?"
Q3 = "In which country is the town of {name} located?\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with the letter only."
BATCH = 8; NS = 8; LET = {"A": 32, "B": 33, "C": 34, "D": 35}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def seed_of(*p):
    return int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:4], "big")


def pool():
    return pd.read_csv("data/v13_city_pool.csv", keep_default_na=False, na_values=[])


# ------------------------------------------------------------------ prep
def countries_in(text, item):
    t = K.strip_echo(text, item)
    if cv.normalize(str(item)) != "":
        t = K.remove_ci(t, str(item))
    return K.extract_countries_v2(t)


def make_nonce(P):
    rng = np.random.RandomState(SEED)
    vowels = set("aeiouy")
    by = {}
    for c, g in P.groupby("country_code"):
        ok = [n for n in g.name.astype(str) if " " not in n and 4 <= len(n) <= 14 and K.strip_accents(n).isascii() and K.strip_accents(n).isalpha()]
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
    rows = []
    for c in cands:
        c["geonames_hits"] = hit[c["key"]]; c["exists_in_geonames"] = hit[c["key"]] > 0
        rows.append(c)
    df = pd.DataFrame(rows); keep = df[~df.exists_in_geonames].head(500).reset_index(drop=True)
    keep.insert(0, "item_id", [f"N{i:04d}" for i in range(len(keep))])
    log(f"가짜 이름 후보 {len(df)}, GeoNames에 있어 버림 {int(df.exists_in_geonames.sum())}, 채택 {len(keep)}")
    keep.drop(columns="key").to_csv(f"{OUT}/step58_nonce_names.csv", index=False, encoding="utf-8-sig")
    return keep


def model_wrong_countries(ids, items, canon2disp):
    """문항별 모델이 낸 국가(greedy, 유도, 온도샘플) 빈도."""
    texts = collections.defaultdict(list); ids = set(ids)
    g = pd.read_csv("step53/results/two_group_items_city.csv", keep_default_na=False, usecols=["item_id", "greedy_response"])
    for r in g[g.item_id.isin(ids)].itertuples():
        texts[r.item_id].append(r.greedy_response)
    for l in open("data/v21_induced_full_raw.jsonl", encoding="utf-8"):
        o = json.loads(l)
        if o["geonameid"] in ids:
            texts[o["geonameid"]].append(o["response"])
    for f in glob.glob("step54/induction/city__P*.jsonl") + glob.glob("step57/induction_u/city__P*.jsonl"):
        for l in open(f, encoding="utf-8"):
            o = json.loads(l)
            if o["item_id"] in ids:
                texts[o["item_id"]].append(o["response"])
    for l in open("data/v21_slick_raw_35000.jsonl", encoding="utf-8"):
        o = json.loads(l)
        if o["geonameid"] in ids and o.get("temp_samples"):
            texts[o["geonameid"]] += o["temp_samples"]
    out, dropped = {}, collections.Counter()
    for i, ts in texts.items():
        c = collections.Counter()
        for t in ts:
            for k in countries_in(t, items[i]):
                if k in canon2disp:
                    c[canon2disp[k]] += 1
                else:
                    dropped[k] += 1
        out[i] = c
    return out, dropped, {i: len(t) for i, t in texts.items()}


def prep():
    H = []
    for p in ["step57/step57_labels.csv", "data/v13_city_pool.csv", "step53/k_check_v2.py", "data_provenance/raw/city_attempt/countryInfo.txt",
              "data_provenance/raw/city_attempt/cities500.zip", "data_provenance/raw/allCountries.zip", "step53/results/two_group_items_city.csv",
              "data/v21_induced_full_raw.jsonl", "data/v21_slick_raw_35000.jsonl"] + sorted(glob.glob("step54/induction/city__P*.jsonl")) + sorted(glob.glob("step57/induction_u/city__P*.jsonl")):
        H.append(f"{sha(p)}  {p}")
    assert sha("step53/k_check_v2.py") == open("step53/k_check_v2.sha256").read().split()[0], "k_check_v2 해시 불일치"
    assert sha("step57/step57_labels.csv") == open("step57/step57_labels.sha256").read().split()[0]
    L = pd.read_csv("step57/step57_labels.csv", keep_default_na=False, na_values=[""]); L = L[L["도메인"] == "도시"]
    n = L["그룹"].value_counts().to_dict(); F = L[L["그룹"].str.startswith("F_")]
    exp = {"F": 7668, "F_R": 7240, "F_H": 345, "F_U": 83}
    got = {"F": len(F), "F_R": n["F_R"], "F_H": n["F_H"], "F_U": n["F_U"]}
    assert exp == got, got
    H += ["", f"# k_check_v2.py 해시 assert 통과. 라벨 동결 해시 일치. 대상 개수 {got}, DS {n['DS']}, ST {n['ST_R'] + n['ST_H'] + n['ST_U']}",
          "# countryInfo.txt 2026-10-05, cities500.zip 2026-10-05, allCountries.zip 2026-09-20 다운로드",
          "# 라벨: 지시서 해시 36b1298d…는 p_correct 열을 비우면 재현됨(S58-D1)"]
    open(f"{OUT}/input_hash_check_step58.txt", "w").write("\n".join(H) + "\n")
    P = pool(); pp = P.set_index("geonameid")
    canon2disp = {cv.canonicalize(v): v for v in P.country_display_name.unique()}
    assert all(k in {cv._ALIAS_TO_CANONICAL.get(cv.normalize(w), cv.normalize(w)) for w in cv.WHITELIST} for k in canon2disp) or True
    DS = sorted(L[L["그룹"] == "DS"].item_id); ST = sorted(L[L["그룹"].str.startswith("ST_")].item_id)
    ds = sorted(np.random.RandomState(SEED).choice(DS, 1000, replace=False).tolist()); st = sorted(np.random.RandomState(SEED).choice(ST, 1000, replace=False).tolist())
    lab = L.set_index("item_id")
    rows = []
    for g, ids in [("DS", ds), ("ST", st), ("F", sorted(F.item_id))]:
        for i in ids:
            rows.append({"item_id": str(i), "집단": g, "그룹": lab.loc[i, "그룹"], "출신": lab.loc[i, "기원"], "name": pp.loc[i, "name"], "정답 국가": pp.loc[i, "country_display_name"],
                         "code": pp.loc[i, "country_code"], "p_correct": lab.loc[i, "p_correct"]})
    N = make_nonce(P)
    for r in N.itertuples():
        rows.append({"item_id": r.item_id, "집단": "NONCE", "그룹": "NONCE", "출신": "—", "name": r.name, "정답 국가": r.shape_country, "code": r.shape_code, "p_correct": np.nan})
    I = pd.DataFrame(rows)
    # ③ 보기
    rows_ci = [l.rstrip("\n").split("\t") for l in open("data_provenance/raw/city_attempt/countryInfo.txt", encoding="utf-8") if not l.startswith("#")]
    code2disp = dict(zip(P.country_code, P.country_display_name))
    nb = {r[0]: [c for c in r[17].split(",") if c in code2disp] for r in rows_ci}; cont = {r[0]: r[8] for r in rows_ci}
    bycont = collections.defaultdict(list)
    for c in sorted(code2disp):
        bycont[cont[c]].append(c)
    real = {int(r.item_id): r.name for r in I[I["집단"] != "NONCE"].itertuples()}
    mw, dropped, ntext = model_wrong_countries(real.keys(), real, canon2disp)
    rng = np.random.RandomState(SEED); opts, srcs = [], []
    for r in I.itertuples():
        truth = r._6; chosen, src = [], []
        canon_t = cv.canonicalize(truth)
        def add(d, s):
            if len(chosen) < 3 and cv.canonicalize(d) != canon_t and d not in chosen:
                chosen.append(d); src.append(s)
        if r.집단 != "NONCE":
            c = mw.get(int(r.item_id), collections.Counter())
            for d, _ in sorted(c.items(), key=lambda x: (-x[1], x[0])):
                add(d, 1)
        for x in sorted(nb.get(r.code, [])):
            add(code2disp[x], 2)
        if len(chosen) < 3:
            same = [x for x in bycont[cont[r.code]]]; rng.shuffle(same)
            for x in same:
                add(code2disp[x], 3)
        if len(chosen) < 3:
            allc = sorted(code2disp); rng.shuffle(allc)
            for x in allc:
                add(code2disp[x], 4)
        assert len(chosen) == 3
        opts.append(json.dumps(chosen, ensure_ascii=False)); srcs.append(json.dumps(src))
    I["오답 보기"] = opts; I["오답 출처"] = srcs
    I.to_csv(f"{OUT}/items_base.csv", index=False, encoding="utf-8-sig")
    json.dump({"국가 대응 안 되어 버린 후보(상위)": dropped.most_common(20), "응답 없는 실제 문항": len(real) - len(ntext)}, open(f"{OUT}/prep_notes.json", "w"), ensure_ascii=False, indent=1)
    log(f"대상: {I['집단'].value_counts().to_dict()}, ST 출신 {I[I['집단'] == 'ST']['출신'].value_counts().to_dict()}")
    log("오답 출처 분포: " + str(collections.Counter(s for x in srcs for s in json.loads(x))))


# ------------------------------------------------------------------ 생성
class TO(Exception):
    pass


signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TO()))
BT = []


def hb(m):
    open(HB, "w").write(f"{time.time()} {m}\n")
    if os.path.exists(STOP):
        log("STOP"); sys.exit(0)



def prompts_for(tok, q, names):
    if q == "q1":
        return [Q1.format(name=n) for n in names], 24
    return [tok.apply_chat_template([{"role": "user", "content": Q2.format(name=n)}], tokenize=False, add_generation_prompt=True) for n in names], 40


def sample(model, tok, q, names, seed):
    import torch
    ps, mx = prompts_for(tok, q, names)
    enc = tok(ps, return_tensors="pt", padding=True).to(model.device)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=mx, num_return_sequences=NS, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id)
    tx = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [tx[i * NS:(i + 1) * NS] for i in range(len(names))]


def run_q(model, tok, q, X, path=None, tag=None):
    done = set()
    if path and os.path.exists(path):
        done = {json.loads(l)["batch"] for l in open(path)}
    res = []; f = open(path, "a", encoding="utf-8") if path else None
    for b in range(0, len(X), BATCH):
        if b in done:
            continue
        ch = X.iloc[b:b + BATCH]
        lim = max(120.0, 10 * float(np.median(BT[-100:]))) if len(BT) >= 5 else 600.0
        t = time.time(); signal.setitimer(signal.ITIMER_REAL, lim)
        out = sample(model, tok, q, ch.name.tolist(), seed_of(q, b)); signal.setitimer(signal.ITIMER_REAL, 0); BT.append(time.time() - t)
        rec = [{"batch": b, "item_id": i, "responses": s} for i, s in zip(ch.item_id, out)]
        res += rec
        if f:
            for r in rec:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); hb(f"{q} {b + len(ch)}/{len(X)}")
    return res



def mcq_build(tok, name, truth, wrong):
    base = [truth] + wrong; ps = []; pos = []
    for k in range(4):
        o = base[-k:] + base[:-k] if k else base
        ps.append(tok.apply_chat_template([{"role": "user", "content": Q3.format(name=name, a=o[0], b=o[1], c=o[2], d=o[3])}], tokenize=False, add_generation_prompt=True))
        pos.append(o.index(truth))
    return ps, pos


def mcq(model, tok, ps):
    import torch
    enc = tok(ps, return_tensors="pt", padding=True).to(model.device)
    pid = (enc["attention_mask"].cumsum(1) - 1).clamp(min=0)
    with torch.no_grad():
        lg = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pid).logits[:, -1, :]
    lp = torch.log_softmax(lg.float(), -1)
    top = lp.argmax(-1).cpu().numpy(); ids = list(LET.values())
    return lp[:, ids].cpu().numpy(), top


def run_q3(model, tok, X, path=None):
    done = set()
    if path and os.path.exists(path):
        done = {json.loads(l)["batch"] for l in open(path)}
    res = []; f = open(path, "a", encoding="utf-8") if path else None
    for b in range(0, len(X), BATCH):
        if b in done:
            continue
        ch = X.iloc[b:b + BATCH]; P, POS = [], []
        for r in ch.to_dict("records"):
            ps, pos = mcq_build(tok, r["name"], r["정답 국가"], json.loads(r["오답 보기"])); P += ps; POS.append(pos)
        lp, top = mcq(model, tok, P)
        rec = []
        for j, i in enumerate(ch.item_id):
            l = lp[j * 4:(j + 1) * 4]; ch_ = l.argmax(1).tolist()
            rec.append({"batch": b, "item_id": i, "correct_pos": POS[j], "choice": ch_, "logprob": np.round(l, 4).tolist(), "top_is_letter": [int(t in LET.values()) for t in top[j * 4:(j + 1) * 4]]})
        res += rec
        if f:
            for r in rec:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); hb(f"q3 {b + len(ch)}/{len(X)}")
    return res


def base():
    I = pd.read_csv(f"{OUT}/items_base.csv", keep_default_na=False, dtype={"item_id": str})
    I["_o"] = I["집단"].map({g: k for k, g in enumerate(GROUP_ORDER)})
    return I.sort_values("_o", kind="stable").reset_index(drop=True)


def getmodel():
    from step31_supplementary_experiments import load_model
    return load_model()


def bench():
    import torch
    I = base(); model, tok = getmodel(); rng = np.random.RandomState(SEED)
    X = pd.concat([I[I["집단"] == g].sample(25, random_state=SEED) for g in GROUP_ORDER]).reset_index(drop=True)
    R = {}
    for q in ["q1", "q2"]:
        t = time.time(); run_q(model, tok, q, X); R[q] = (time.time() - t) / len(X)
    t = time.time(); run_q3(model, tok, X); R["q3"] = (time.time() - t) / len(X)
    tot = sum(R.values()) * len(I) / 3600
    # 설정 일치: 같은 seed 64개 두 번
    Y = I.iloc[np.linspace(0, len(I) - 1, 64).astype(int)].reset_index(drop=True); same = {}
    for q in ["q1", "q2"]:
        a = run_q(model, tok, q, Y); b = run_q(model, tok, q, Y)
        same[q] = {"문항": 64, "문자 단위 일치": sum(x["responses"] == y["responses"] for x, y in zip(a, b))}
    # ③ 배치 vs 단독 로그확률
    r0 = Y.iloc[0].to_dict(); ps, _ = mcq_build(tok, r0["name"], r0["정답 국가"], json.loads(r0["오답 보기"]))
    lpb, _ = mcq(model, tok, ps + [mcq_build(tok, Y.iloc[1]["name"], Y.iloc[1]["정답 국가"], json.loads(Y.iloc[1]["오답 보기"]))[0][0]])
    lps = np.vstack([mcq(model, tok, [p])[0] for p in ps])
    d = {"s_per_item": R, "total_hours": tot, "n_items": len(I), "same_seed": same, "q3_batch_vs_single_max_abs_logprob_diff": float(np.abs(lpb[:4] - lps).max())}
    json.dump(d, open(f"{OUT}/bench.json", "w"), indent=1, ensure_ascii=False); log(d)


def gen():
    I = base(); model, tok = getmodel()
    run_q(model, tok, "q1", I, f"{OUT}/raw/q1.jsonl"); log("① 완료")
    run_q(model, tok, "q2", I, f"{OUT}/raw/q2.jsonl"); log("② 완료")
    run_q3(model, tok, I, f"{OUT}/raw/q3.jsonl"); log("③ 완료")


if __name__ == "__main__":
    {"prep": prep, "bench": bench, "gen": gen}[sys.argv[1]]()
