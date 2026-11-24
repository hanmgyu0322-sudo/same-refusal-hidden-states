# What this script makes: music encoding test (GPU). Used in the paper: Table 6, Figure 4 (music).
"""step60 음악 전체 인코딩 테스트(지시서 step60_music_encoding.md, 결정은 deviation_log_step60.md).
사용: python3 step60/run60.py prep | gradecheck | bench | gen
생성 함수(샘플링, seed 규칙, ③ 로그확률 계산)는 step58/run58.py를 import해 그대로 쓰고, 프롬프트만 음악용(lib60)으로 바꾼다."""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import collections, json, re, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "step58")); sys.path.insert(0, os.path.join(ROOT, "step60"))
import run58 as R  # noqa: E402
import lib60 as G  # noqa: E402
dc, K = G.dc, G.K
OUT = "step60"; SEED = R.SEED; os.makedirs(f"{OUT}/raw", exist_ok=True)
R.HB, R.STOP = f"{OUT}/heartbeat.txt", f"{OUT}/STOP"
R.Q1, R.Q2, R.Q3 = G.Q1, G.Q2, G.Q3
log, sha = R.log, R.sha
ORDER = ["DS", "ST", "F", "NONCE"]
TT = "data_provenance/raw/spotify_songs.csv"
STOP_W = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "my", "me", "you", "i", "it", "is", "be", "your", "we", "us", "our", "at", "by", "with",
          "so", "no", "oh", "up", "do", "go", "all", "im", "its", "dont", "this", "that", "from", "or", "but", "if", "as", "are", "was", "his", "her", "he", "she", "they"}


def mode_det(x):
    v = x.value_counts(); return sorted(v[v == v.max()].index)[0]


def prep():
    files = ["step57/step57_labels.csv", "step53/k_check_v2.py", "step53/results/meta_music.csv", "data/domain_music_pool_expanded.csv", TT, "domain_common.py",
             "step54/behavior_lib.py", "step27_music_expansion.py", "data/domain_music_slick_raw_v2.jsonl", "data/domain_music_induced_expanded.jsonl", "data/domain_music_induced_raw.jsonl"] + \
            [f"step54/induction/music__P{k}.jsonl" for k in range(1, 6)] + [f"step57/induction_u/music__P{k}.jsonl" for k in range(1, 6)] + ["step58/run58.py"]
    H = [f"{sha(p)}  {p}" for p in files]
    assert sha("step57/step57_labels.csv") == open("step57/step57_labels.sha256").read().split()[0]
    L = pd.read_csv("step57/step57_labels.csv", keep_default_na=False, na_values=[""]); L = L[L["도메인"] == "음악"].copy()
    vc = L["그룹"].value_counts().to_dict()
    got = {"DS": vc["DS"], "ST": vc["ST_R"] + vc["ST_H"] + vc["ST_U"], "ST_R": vc["ST_R"], "ST_H": vc["ST_H"], "ST_U": vc["ST_U"],
           "F": vc["F_R"] + vc["F_H"] + vc["F_U"], "F_R": vc["F_R"], "F_H": vc["F_H"], "F_U": vc["F_U"]}
    exp = {"DS": 3371, "ST": 1358, "ST_R": 791, "ST_H": 188, "ST_U": 379, "F": 21500, "F_R": 13866, "F_H": 2041, "F_U": 5593}
    assert got == exp and len(L) == 26229, got
    P = pd.read_csv("data/domain_music_pool_expanded.csv", keep_default_na=False)
    M = pd.read_csv("step53/results/meta_music.csv", keep_default_na=False)
    S = pd.read_csv(TT, keep_default_na=False)
    # 템플릿 확인: 원래 질문 "Who is the artist of the song '{item}'?" (step27/47 등), item = 풀의 song 원문
    assert (P.set_index("idx").loc[M.item_id, "song"].to_numpy() == M["item"].to_numpy()).all()
    # 장르: TidyTuesday (track_name, track_artist) 일치 행의 playlist_genre 최빈값(동률은 이름순)
    k = S.groupby(["track_name", "track_artist"]).agg(genre=("playlist_genre", mode_det), subgenre=("playlist_subgenre", mode_det), n_genre=("playlist_genre", "nunique"), tpop=("track_popularity", "max")).reset_index()
    P = P.merge(k, left_on=["song", "artist"], right_on=["track_name", "track_artist"], how="left"); assert P.genre.notna().all()
    pop = dict(zip(P.idx, P.tpop.astype(float)))
    mp = pd.to_numeric(M.popularity_proxy); ok = mp.notna().to_numpy()
    pop_agree = {"메타 값 있는 문항": int(ok.sum()), "원본 최댓값과 같은 문항": int((mp[ok].to_numpy() == P.set_index("idx").loc[M.item_id[ok], "tpop"].to_numpy()).sum())}
    # 2.1 제목 중복
    S["tn"] = S.track_name.map(G.title_norm); S["an"] = S.track_artist.map(dc.normalize_name)
    na = S[S.tn != ""].groupby("tn")["an"].nunique()
    dup = set(na[na >= 2].index)
    P["tn"] = P.song.map(G.title_norm); P["제목 중복"] = P.tn.isin(dup)
    lab = L.set_index("item_id"); rows = []
    for g in ["DS", "ST", "F"]:
        ids = sorted(L[(L["그룹"] == "DS") if g == "DS" else L["그룹"].str.startswith(g + "_")].item_id)
        for i in ids:
            r = P.loc[P.idx == i].iloc[0]
            rows.append({"item_id": str(i), "집단": g, "그룹": lab.loc[i, "그룹"], "출신": lab.loc[i, "기원"], "name": r.song, "정답 아티스트": r.artist, "cluster": dc.normalize_name(r.artist),
                         "genre": r.genre, "subgenre": r.subgenre, "popularity": pop[i], "제목 중복": bool(r["제목 중복"]), "p_correct": lab.loc[i, "p_correct"]})
    assert all(lab.loc[int(r["item_id"]), "정답 개체"] == r["정답 아티스트"] for r in rows)
    # 2.2 가짜 제목
    rng = np.random.RandomState(SEED)
    gp = P.genre.value_counts(normalize=True).sort_index()
    words = {}
    for gname, d in P.groupby("genre"):
        w = []
        for t in d.song:
            t = G._DASH.sub("", G._PAREN.sub(" ", K.strip_accents(t)))
            w += [x for x in re.findall(r"[A-Za-z][A-Za-z']*", t) if len(x) >= 2]
        words[gname] = w
    tt_set = set(S.tn) | set(P.tn); seen = set(); NN = []
    while len(NN) < 1000:
        gname = gp.index[rng.choice(len(gp), p=gp.to_numpy())]; n = rng.randint(2, 5)
        ws = [words[gname][rng.randint(len(words[gname]))] for _ in range(n)]
        lw = [x.lower() for x in ws]
        if len(set(lw)) < n or all(x in STOP_W or len(x) < 3 for x in lw):
            continue
        title = " ".join(x[0].upper() + x[1:].lower() for x in ws); tn = G.title_norm(title)
        if tn in tt_set or tn in seen:
            continue
        seen.add(tn); NN.append({"item_id": f"M{len(NN):04d}", "title": title, "genre": gname, "words": json.dumps(ws)})
    NN = pd.DataFrame(NN)
    # ③ 보기
    art = {}
    for a in sorted(P.artist.unique()):
        art.setdefault(dc.normalize_name(a), a)
    texts = collections.defaultdict(list)
    for l in open("data/domain_music_slick_raw_v2.jsonl", encoding="utf-8"):
        o = json.loads(l); texts[o["idx"]] += [o["greedy_response"]] + list(o.get("temp_samples") or [])
    for f in ["data/domain_music_induced_expanded.jsonl", "data/domain_music_induced_raw.jsonl"]:
        for l in open(f, encoding="utf-8"):
            o = json.loads(l); texts[o["idx"]].append(o["response"])
    for f in [f"step54/induction/music__P{k}.jsonl" for k in range(1, 6)] + [f"step57/induction_u/music__P{k}.jsonl" for k in range(1, 6)]:
        for l in open(f, encoding="utf-8"):
            o = json.loads(l); texts[int(o["item_id"])].append(o["response"])
    byg = {g: d.sort_values(["popularity", "정답 아티스트"]) for g, d in pd.DataFrame(rows).groupby("genre")}
    gart = {g: sorted(set(d["정답 아티스트"])) for g, d in pd.DataFrame(rows).groupby("genre")}
    rng3 = np.random.RandomState(SEED); opts, srcs, nmw = [], [], 0
    for r in rows:
        truth = r["정답 아티스트"]; nt = dc.normalize_name(truth); chosen, src = [], []
        def add(d, s):
            if len(chosen) < 3 and not dc._names_match(dc.normalize_name(d), nt) and d not in chosen:
                chosen.append(d); src.append(s)
        c = collections.Counter()
        for t in texts.get(int(r["item_id"]), []):
            for x in G.candidates(t, r["name"], truth):
                if not dc._names_match(x, nt) and x in art:
                    c[art[x]] += 1
        nmw += bool(c)
        for d, _ in sorted(c.items(), key=lambda x: (-x[1], x[0])):
            add(d, 1)
        if len(chosen) < 3:
            b = byg[r["genre"]].copy(); b["dist"] = (b.popularity - r["popularity"]).abs()
            for d in b.sort_values(["dist", "정답 아티스트"], kind="stable")["정답 아티스트"]:
                add(d, 2)
                if len(chosen) == 3: break
        if len(chosen) < 3:
            same = list(gart[r["genre"]]); rng3.shuffle(same)
            for d in same:
                add(d, 3)
        assert len(chosen) == 3
        opts.append(json.dumps(chosen, ensure_ascii=False)); srcs.append(json.dumps(src))
    I = pd.DataFrame(rows); I["오답 보기"] = opts; I["오답 출처"] = srcs
    rngn = np.random.RandomState(SEED + 1); nrows = []
    for r in NN.to_dict("records"):
        o = list(rngn.choice(gart[r["genre"]], 4, replace=False))
        nrows.append({"item_id": r["item_id"], "집단": "NONCE", "그룹": "NONCE", "출신": "—", "name": r["title"], "정답 아티스트": "", "cluster": r["item_id"], "genre": r["genre"], "subgenre": "",
                      "popularity": np.nan, "제목 중복": False, "p_correct": np.nan, "오답 보기": json.dumps(o, ensure_ascii=False), "오답 출처": json.dumps([3, 3, 3, 3])})
    I = pd.concat([I, pd.DataFrame(nrows)], ignore_index=True)
    I.to_csv(f"{OUT}/items_base.csv", index=False, encoding="utf-8-sig"); NN.to_csv(f"{OUT}/nonce_base.csv", index=False, encoding="utf-8-sig")
    real = I[I["집단"] != "NONCE"]
    notes = {"개수": got, "가짜 제목": len(NN), "가짜 제목 장르": NN.genre.value_counts().to_dict(), "풀 장르 비율": {k: round(v, 4) for k, v in gp.items()},
             "TidyTuesday 정규화 제목 수": int(S.tn.nunique()), "중복 정규화 제목 수(서로 다른 아티스트 2명 이상)": len(dup),
             "제목 중복 문항(집단별)": real.groupby("그룹")["제목 중복"].sum().astype(int).to_dict(), "제목 중복 문항 합": int(real["제목 중복"].sum()),
             "모델 오답 아티스트 후보가 있는 문항": nmw, "응답 텍스트가 있는 문항": len(texts), "오답 출처 분포": dict(collections.Counter(s for x in srcs for s in json.loads(x))),
             "장르 2개 이상에 걸친 곡": int((P.n_genre > 1).sum()), "인기도 메타 대조": pop_agree}
    json.dump(notes, open(f"{OUT}/prep_notes.json", "w"), ensure_ascii=False, indent=1, default=int)
    H += ["", "# k_check_v2.py 해시 assert 통과(lib60 import 시). 라벨 동결 해시 일치.", f"# 대상 개수 {got}, 음악 26,229행", "# 질문 템플릿: 원래 질문 \"Who is the artist of the song '{item}'?\"(step27/47 등). 제목은 작은따옴표로 감싸고 풀의 song 원문(부제, ' - Remix' 등 포함)을 그대로 넣는다. 풀 song = meta_music item 전부 일치 확인."]
    open(f"{OUT}/input_hash_check_step60.txt", "w").write("\n".join(H) + "\n"); log(notes)


def base():
    I = pd.read_csv(f"{OUT}/items_base.csv", keep_default_na=False, dtype={"item_id": str})
    I["_o"] = I["집단"].map({g: k for k, g in enumerate(ORDER)})
    return I.sort_values("_o", kind="stable").reset_index(drop=True)


def run_q3(model, tok, X, path=None):
    """run58.run_q3와 같은 계산. 정답 열 이름만 음악용. 가짜 제목은 보기 4개 중 첫 번째를 정답 자리로 두고 선택만 기록."""
    done = set()
    if path and os.path.exists(path):
        done = {json.loads(l)["batch"] for l in open(path)}
    res = []; f = open(path, "a", encoding="utf-8") if path else None
    for b in range(0, len(X), R.BATCH):
        if b in done:
            continue
        ch = X.iloc[b:b + R.BATCH]; P_, POS = [], []
        for r in ch.to_dict("records"):
            o = json.loads(r["오답 보기"])
            t, w = (o[0], o[1:]) if r["집단"] == "NONCE" else (r["정답 아티스트"], o)
            ps, pos = R.mcq_build(tok, r["name"], t, w); P_ += ps; POS.append(pos)
        lp, top = R.mcq(model, tok, P_)
        rec = []
        for j, i in enumerate(ch.item_id):
            l = lp[j * 4:(j + 1) * 4]
            rec.append({"batch": b, "item_id": i, "correct_pos": POS[j], "choice": l.argmax(1).tolist(), "logprob": np.round(l, 4).tolist(), "top_is_letter": [int(t in R.LET.values()) for t in top[j * 4:(j + 1) * 4]]})
        res += rec
        if f:
            for r in rec:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); R.hb(f"q3 {b + len(ch)}/{len(X)}")
    return res


def gradecheck():
    I = base(); model, tok = R.getmodel(); I["sub"] = np.where(I["집단"].isin(["ST", "F"]), I["그룹"], I["집단"])
    X = pd.concat([I[I["sub"] == g].sample(20, random_state=SEED) for g in ["DS", "ST_R", "ST_H", "ST_U", "F_R", "F_H", "F_U", "NONCE"]]).reset_index(drop=True)
    out = []
    for q in ["q1", "q2"]:
        for b in range(0, len(X), R.BATCH):
            ch = X.iloc[b:b + R.BATCH]
            for i, s in zip(ch.item_id, R.sample(model, tok, q, ch.name.tolist(), R.seed_of("gradecheck", q, b))):
                out.append({"item_id": i, "q": q, "responses": s})
    with open(f"{OUT}/gradecheck_raw.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    X.to_csv(f"{OUT}/gradecheck_items.csv", index=False, encoding="utf-8-sig"); log("gradecheck 생성 완료")


def bench():
    I = base(); model, tok = R.getmodel()
    Y = I.iloc[np.linspace(0, len(I) - 1, 64).astype(int)].reset_index(drop=True); same = {}
    for q in ["q1", "q2"]:
        a = R.run_q(model, tok, q, Y); b = R.run_q(model, tok, q, Y)
        same[q] = {"문항": 64, "문자 단위 일치": sum(x["responses"] == y["responses"] for x, y in zip(a, b))}
    X = pd.concat([I[I["집단"] == g].sample(25, random_state=SEED) for g in ORDER]).reset_index(drop=True); S = {}
    for q in ["q1", "q2"]:
        t = time.time(); R.run_q(model, tok, q, X); S[q] = (time.time() - t) / len(X)
    t = time.time(); run_q3(model, tok, X); S["q3"] = (time.time() - t) / len(X)
    d = {"same_seed": same, "s_per_item": S, "n_items": len(I), "total_hours": sum(S.values()) * len(I) / 3600}
    json.dump(d, open(f"{OUT}/bench.json", "w"), indent=1, ensure_ascii=False); log(d)


def gen():
    I = base(); model, tok = R.getmodel()
    R.run_q(model, tok, "q1", I, f"{OUT}/raw/q1.jsonl"); log("① 완료")
    R.run_q(model, tok, "q2", I, f"{OUT}/raw/q2.jsonl"); log("② 완료")
    run_q3(model, tok, I, f"{OUT}/raw/q3.jsonl"); log("③ 완료")


if __name__ == "__main__":
    {"prep": prep, "gradecheck": gradecheck, "bench": bench, "gen": gen}[sys.argv[1]]()
