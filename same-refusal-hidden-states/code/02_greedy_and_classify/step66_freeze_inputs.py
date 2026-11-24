# What this script makes: freezes per-domain item tables with first-response labels (frozen/frozen_{domain}.csv). Used in the paper: input of all later stages.
"""
step49 Phase 0 — 입력 동결.
5개 도메인(K1/G1/G2/G3/G4)의 동결 메타 테이블을 만든다. 라벨은 재판정하지 않고
step46/47/48에서 이미 확정된 최종 population을 그대로 사용한다.
"""
from step31_supplementary_experiments import log, DATA_DIR, build_match_counts
import step31_supplementary_experiments as s31

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from config_v21 import MODEL, QUESTION
from step29_geo_domain_expansion import DOMAINS as GEO_DOMAINS
from step23_multicompare_extract import reconstruct_match_counts

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FROZEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen")
os.makedirs(FROZEN_DIR, exist_ok=True)

EXPECTED = {
    "city":    {"k1": 9790, "g1": 7766, "g2": 7746, "g3": 310, "g4": 24, "unclassified": 97},
    "river":   {"k1": 779, "g1": 8635, "g2": 7424, "g3": 104, "g4": 3, "unclassified": 40},
    "airport": {"k1": 2596, "g1": 278, "g2": 457, "g3": 59, "g4": 5, "unclassified": 10},
    "music":   {"k1": 2842, "g1": 13912, "g2": 566, "g3": 2027, "g4": 89, "unclassified": 6045},
    "movie":   {"k1": 1483, "g1": 15, "g2": 8, "g3": 89, "g4": 34, "unclassified": 75},
}

tokenizer = AutoTokenizer.from_pretrained(MODEL)


def qtoklen(text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def qhash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def wc(x):
    return len(str(x).split())


def match_dict_from(df):
    return build_match_counts(df)


# ---------------------------------------------------------------------------
def build_city():
    d = "city"
    question_tpl = QUESTION  # "What country is the city '{city}' located in?" 류, config_v21 확인
    groups = pd.read_csv(os.path.join(DATA_DIR, "v21_groups_35000.csv"))
    city_lookup = groups.set_index("geonameid")["city"].to_dict()
    slick = pd.read_json(os.path.join(DATA_DIR, "v21_slick_raw_35000.jsonl"), lines=True)
    slick_wc = slick.set_index("geonameid")["greedy_response"].apply(wc).to_dict()
    truth_lookup = slick.set_index("geonameid")["truth"].to_dict()
    city_lookup.update(slick.set_index("geonameid")["city"].to_dict())

    pool = pd.read_csv(os.path.join(DATA_DIR, "v13_city_pool.csv"))
    pop_lookup = pool.set_index("geonameid")["population"].to_dict()

    k1_ids = slick[slick["k_category"] == "HighlyKnown"]["geonameid"].tolist()

    g1_all_ids = groups[groups["group"] == "G1"]["geonameid"].tolist()
    cbc = reconstruct_match_counts()
    mc1 = {g: len(cbc.get(g, set())) for g in g1_all_ids}
    induced_full = pd.read_json(os.path.join(DATA_DIR, "v21_induced_full_raw.jsonl"), lines=True)

    import h5py
    g3g4 = h5py.File(os.path.join(DATA_DIR, "v21_g3g4_city_hidden.h5"), "r")
    g3_ids_all = g3g4["geonameid"][:].tolist()
    g3_mc_all = g3g4["match_count"][:]
    g3g4.close()
    mc3 = dict(zip(g3_ids_all, g3_mc_all.tolist()))
    induced_g3 = induced_full[induced_full["origin"] == "G3"]

    rows = []
    for gid in k1_ids:
        rows.append(_row(d, gid, "K1", None, {}, city_lookup[gid], truth_lookup.get(gid),
                          question_tpl.format(city=city_lookup[gid]), slick_wc.get(gid, np.nan),
                          pop_lookup.get(gid, np.nan), "GeoNames population"))
    for gid, mc in mc1.items():
        sub = induced_full[(induced_full["origin"] == "G1") & (induced_full["geonameid"] == gid)]
        p = {p_id: bool((sub[sub.prompt_id == p_id]["behavior"] == "correct").any()) for p_id in
             ["P1", "P2", "P3", "P4", "P5"]}
        label = "G1" if mc == 0 else "G2"
        rows.append(_row(d, gid, label, mc, p, city_lookup[gid], truth_lookup.get(gid),
                          question_tpl.format(city=city_lookup[gid]), slick_wc.get(gid, np.nan),
                          pop_lookup.get(gid, np.nan), "GeoNames population"))
    for gid, mc in mc3.items():
        sub = induced_g3[induced_g3["geonameid"] == gid]
        p = {p_id: bool((sub[sub.prompt_id == p_id]["behavior"] == "correct").any()) for p_id in
             ["P1", "P2", "P3", "P4", "P5"]}
        label = "G3" if mc == 0 else "G4"
        rows.append(_row(d, gid, label, mc, p, city_lookup[gid], truth_lookup.get(gid),
                          question_tpl.format(city=city_lookup[gid]), slick_wc.get(gid, np.nan),
                          pop_lookup.get(gid, np.nan), "GeoNames population"))
    return pd.DataFrame(rows)


def _row(domain, item_id, label, match_count, p_dict, item_name, truth, question, gr_wc, proxy, proxy_source):
    r = {"domain": domain, "item_id": item_id, "item_name": item_name, "truth": truth,
         "group_label": label, "match_count": match_count if match_count is not None else np.nan,
         "entity_group": truth, "question_text": question, "question_text_hash": qhash(question),
         "greedy_response_word_count": gr_wc, "name_length": len(str(item_name)),
         "question_token_len": qtoklen(question), "popularity_proxy": proxy, "proxy_source": proxy_source,
         "strict_flag": (match_count is not None and match_count >= 4),
         "lenient_flag": (match_count is not None and match_count >= 1)}
    for i, p_id in enumerate(["P1", "P2", "P3", "P4", "P5"], 1):
        r[f"p{i}_correct"] = p_dict.get(p_id) if p_dict else None
    return r


# ---------------------------------------------------------------------------
def build_river_airport(domain_name):
    cfg = GEO_DOMAINS[domain_name]
    question_tpl = cfg["question"]
    rec = pd.read_csv(os.path.join(DATA_DIR, f"step46_{domain_name}_all_regen_classified.csv"), keep_default_na=False)
    item_lookup = dict(zip(rec["idx"], rec["item"]))
    truth_lookup = dict(zip(rec["idx"], rec["truth"]))
    wc_lookup = {r.idx: wc(r.greedy_response) for r in rec.itertuples()}

    old_slick = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_slick_raw.jsonl"), lines=True)
    new_regen = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_greedy_regen_new.jsonl"), lines=True)
    from common_v21 import is_correct
    old_k1 = old_slick[old_slick["k_category"] == "HighlyKnown"]["idx"].tolist()
    new_k1 = [int(r.idx) for r in new_regen.itertuples() if is_correct(r.greedy_response, r.truth)[0]]

    t4 = json.load(open(os.path.join(OUT_DIR, "step46_task4_report.json"), encoding="utf-8"))[domain_name]
    new_g1_ids = t4["reclass"]["new_g1_ids"]
    new_g3_ids = t4["reclass"]["new_g3_ids"]
    echo_correct = t4["reclass"]["echo_correct_ids"]
    k1_ids = sorted(set(old_k1) | set(new_k1) | set(echo_correct))

    old_groups = pd.read_csv(os.path.join(DATA_DIR, f"domain_{domain_name}_groups.csv"))
    old_induced = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_raw.jsonl"), lines=True)
    induced_g1_new = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g1_new.jsonl"), lines=True)
    induced_g3_all = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_g3_all.jsonl"), lines=True)
    ind_g1_reclass = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_reclass_g1.jsonl"), lines=True)
    ind_g3_reclass = pd.read_json(os.path.join(DATA_DIR, f"domain_{domain_name}_induced_reclass_g3.jsonl"), lines=True)

    g1_old_p = old_groups[old_groups["group"] == "G1"]["idx"].tolist()
    g3_old_p = old_groups[old_groups["group"] == "G3"]["idx"].tolist()
    g1_new_old = induced_g1_new["idx"].unique().tolist()
    g3_new_old = [i for i in induced_g3_all["idx"].unique().tolist() if i not in set(g3_old_p)]
    g1_all = g1_old_p + g1_new_old + new_g1_ids
    g3_all = g3_old_p + g3_new_old + new_g3_ids

    def pmap(df, idx, ids_in_df=None):
        sub = df[df["idx"] == idx] if (ids_in_df is None or idx in ids_in_df) else df.iloc[0:0]
        return {p_id: bool((sub[sub.prompt_id == p_id]["behavior"] == "correct").any()) for p_id in
                ["P1", "P2", "P3", "P4", "P5"]}

    m_pilot = match_dict_from(old_induced); m_new = match_dict_from(induced_g1_new)
    m_rec1 = match_dict_from(ind_g1_reclass) if len(ind_g1_reclass) else {}
    m_g3 = match_dict_from(induced_g3_all); m_rec3 = match_dict_from(ind_g3_reclass) if len(ind_g3_reclass) else {}
    gp = set(g1_old_p); set_new_g1 = set(new_g1_ids); set_new_g3 = set(new_g3_ids)

    popcache = {}
    if domain_name == "airport":
        cand = pd.read_csv("data_provenance/rebuilt/airport_candidates.csv")
        popcache = cand.set_index("name")["scheduled_service"].map({"yes": 1, "no": 0}).to_dict()
        proxy_src = "OurAirports scheduled_service(1=yes,0=no) — type 컬럼은 candidates.csv가 medium_airport로 " \
                     "고정 필터링돼 있어(4071/4071) 변별력이 없음(신규 발견), scheduled_service로 대체"
    else:
        proxy_src = "통제 불가 — river_candidates.csv의 population 컬럼이 전부 0(하천은 GeoNames 인구 필드가 " \
                     "무의미)이라 사용 가능한 유명도 대리변수 없음"

    rows = []
    for i in k1_ids:
        item = item_lookup.get(i)
        q = question_tpl.format(item=item)
        proxy = popcache.get(item, np.nan) if domain_name == "airport" else np.nan
        rows.append(_row(domain_name, i, "K1", None, {}, item, truth_lookup.get(i), q,
                          wc_lookup.get(i, np.nan), proxy, proxy_src))
    for i in g1_all:
        mc = (m_pilot.get(i, 0) if i in gp else (m_rec1.get(i, 0) if i in set_new_g1 else m_new.get(i, 0)))
        src_df = old_induced if i in gp else (ind_g1_reclass if i in set_new_g1 else induced_g1_new)
        p = pmap(src_df, i)
        item = item_lookup.get(i); q = question_tpl.format(item=item)
        proxy = popcache.get(item, np.nan) if domain_name == "airport" else np.nan
        label = "G1" if mc == 0 else "G2"
        rows.append(_row(domain_name, i, label, mc, p, item, truth_lookup.get(i), q,
                          wc_lookup.get(i, np.nan), proxy, proxy_src))
    for i in g3_all:
        mc = (m_g3.get(i, 0) if i not in set_new_g3 else m_rec3.get(i, 0))
        src_df = induced_g3_all if i not in set_new_g3 else ind_g3_reclass
        p = pmap(src_df, i)
        item = item_lookup.get(i); q = question_tpl.format(item=item)
        proxy = popcache.get(item, np.nan) if domain_name == "airport" else np.nan
        label = "G3" if mc == 0 else "G4"
        rows.append(_row(domain_name, i, label, mc, p, item, truth_lookup.get(i), q,
                          wc_lookup.get(i, np.nan), proxy, proxy_src))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def build_music():
    d = "music"
    MUSIC_Q = "Who is the artist of the song '{item}'?"
    unknown_v2 = pd.read_json(os.path.join(DATA_DIR, "domain_music_unknown_v2.jsonl"), lines=True)
    full_v2 = pd.read_json(os.path.join(DATA_DIR, "domain_music_slick_raw_v2.jsonl"), lines=True)
    item_lookup = full_v2.set_index("idx")["item"].to_dict()
    truth_lookup = full_v2.set_index("idx")["truth"].to_dict()
    wc_lookup = full_v2.set_index("idx")["greedy_response"].apply(wc).to_dict()
    k1_ids = full_v2[full_v2["k_category_v2"] == "HighlyKnown"]["idx"].tolist()

    g1_ids = unknown_v2[unknown_v2["behavior_v2"] == "refusal"]["idx"].tolist()
    g3_ids = unknown_v2[unknown_v2["behavior_v2"] == "hallucination"]["idx"].tolist()
    g1_induced = pd.read_json(os.path.join(DATA_DIR, "domain_music_g1_induced_v2.jsonl"), lines=True)
    g3_induced = pd.read_json(os.path.join(DATA_DIR, "domain_music_g3_induced_v2.jsonl"), lines=True)

    pilot = pd.read_csv(os.path.join(DATA_DIR, "domain_music_pool_500.csv"))
    pop_lookup = {}
    for r in pilot.itertuples():
        pop_lookup[(r.song, r.artist)] = r.popularity

    def pmap(df, idx):
        sub = df[df["idx"] == idx]
        return {p_id: bool((sub[sub.prompt_id == p_id]["behavior"] == "correct").any()) for p_id in
                ["P1", "P2", "P3", "P4", "P5"]}

    rows = []
    for i in k1_ids:
        item, truth = item_lookup.get(i), truth_lookup.get(i)
        q = MUSIC_Q.format(item=item)
        rows.append(_row(d, i, "K1", None, {}, item, truth, q, wc_lookup.get(i, np.nan),
                          pop_lookup.get((item, truth), np.nan), "Spotify track_popularity(500파일럿만 존재)"))
    for i in g1_ids:
        mc = len(g1_induced[(g1_induced["idx"] == i) & (g1_induced["behavior"] == "correct")]["prompt_id"].unique())
        p = pmap(g1_induced, i)
        item, truth = item_lookup.get(i), truth_lookup.get(i)
        q = MUSIC_Q.format(item=item)
        label = "G1" if mc == 0 else "G2"
        rows.append(_row(d, i, label, mc, p, item, truth, q, wc_lookup.get(i, np.nan),
                          pop_lookup.get((item, truth), np.nan), "Spotify track_popularity(500파일럿만 존재)"))
    for i in g3_ids:
        mc = len(g3_induced[(g3_induced["idx"] == i) & (g3_induced["behavior"] == "correct")]["prompt_id"].unique())
        p = pmap(g3_induced, i)
        item, truth = item_lookup.get(i), truth_lookup.get(i)
        q = MUSIC_Q.format(item=item)
        label = "G3" if mc == 0 else "G4"
        rows.append(_row(d, i, label, mc, p, item, truth, q, wc_lookup.get(i, np.nan),
                          pop_lookup.get((item, truth), np.nan), "Spotify track_popularity(500파일럿만 존재)"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def build_movie():
    d = "movie"
    MOVIE_Q = "Who directed the movie '{item}'?"
    full = pd.read_json(os.path.join(DATA_DIR, "domain_movie_slick_raw_full_v2.jsonl"), lines=True)
    item_lookup = full.set_index("idx")["item"].to_dict()
    truth_lookup = full.set_index("idx")["truth"].to_dict()
    wc_lookup = full.set_index("idx")["greedy_response"].apply(wc).to_dict()
    k1_ids = full[full["k_category"] == "HighlyKnown"]["idx"].tolist()
    g1_ids = full[(full["k_category"] == "Unknown") & (full["behavior"] == "refusal")]["idx"].tolist()
    g3_ids = full[(full["k_category"] == "Unknown") & (full["behavior"] == "hallucination")]["idx"].tolist()

    g1_induced = pd.read_json(os.path.join(DATA_DIR, "domain_movie_g1_induced_raw_v2.jsonl"), lines=True)
    g3_induced = pd.read_json(os.path.join(DATA_DIR, "domain_movie_g3_induced_raw_v2.jsonl"), lines=True)

    cand = pd.read_csv("data_provenance/rebuilt/movie_candidates_full_clean.csv")
    votes_lookup = cand.set_index("title")["votes"].to_dict()

    def pmap(df, idx):
        sub = df[df["idx"] == idx]
        return {p_id: bool((sub[sub.prompt_id == p_id]["behavior"] == "correct").any()) for p_id in
                ["P1", "P2", "P3", "P4", "P5"]}

    rows = []
    for i in k1_ids:
        item, truth = item_lookup.get(i), truth_lookup.get(i)
        q = MOVIE_Q.format(item=item)
        rows.append(_row(d, i, "K1", None, {}, item, truth, q, wc_lookup.get(i, np.nan),
                          votes_lookup.get(item, np.nan), "IMDB votes(movie_candidates_full_clean.csv title 매칭)"))
    for i in g1_ids:
        mc = len(g1_induced[(g1_induced["idx"] == i) & (g1_induced["behavior"] == "correct")]["prompt_id"].unique())
        p = pmap(g1_induced, i)
        item, truth = item_lookup.get(i), truth_lookup.get(i)
        q = MOVIE_Q.format(item=item)
        label = "G1" if mc == 0 else "G2"
        rows.append(_row(d, i, label, mc, p, item, truth, q, wc_lookup.get(i, np.nan),
                          votes_lookup.get(item, np.nan), "IMDB votes(movie_candidates_full_clean.csv title 매칭)"))
    for i in g3_ids:
        mc = len(g3_induced[(g3_induced["idx"] == i) & (g3_induced["behavior"] == "correct")]["prompt_id"].unique())
        p = pmap(g3_induced, i)
        item, truth = item_lookup.get(i), truth_lookup.get(i)
        q = MOVIE_Q.format(item=item)
        label = "G3" if mc == 0 else "G4"
        rows.append(_row(d, i, label, mc, p, item, truth, q, wc_lookup.get(i, np.nan),
                          votes_lookup.get(item, np.nan), "IMDB votes(movie_candidates_full_clean.csv title 매칭)"))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    builders = {"city": build_city, "river": lambda: build_river_airport("river"),
                "airport": lambda: build_river_airport("airport"), "music": build_music, "movie": build_movie}
    report_rows = []
    hashes = {}
    for d, fn in builders.items():
        log(f"[{d}] 동결 메타 테이블 구성 중...")
        df = fn()
        n0 = (df["greedy_response_word_count"] == 0).sum()
        assert n0 == 0, f"[{d}] greedy_response_word_count=0인 행 {n0}개 발견 (V-2 버그 재발 의심)"
        counts = df["group_label"].value_counts().to_dict()
        exp = EXPECTED[d]
        row = {"domain": d, "k1_actual": counts.get("K1", 0), "k1_expected": exp["k1"],
               "g1_actual": counts.get("G1", 0), "g1_expected": exp["g1"],
               "g2_actual": counts.get("G2", 0), "g2_expected": exp["g2"],
               "g3_actual": counts.get("G3", 0), "g3_expected": exp["g3"],
               "g4_actual": counts.get("G4", 0), "g4_expected": exp["g4"], "n_total": len(df),
               "wc_zero_rows": int(n0), "popularity_coverage": float(df["popularity_proxy"].notna().mean())}
        row["match"] = all(row[f"{g}_actual"] == row[f"{g}_expected"] for g in ["k1", "g1", "g2", "g3", "g4"])
        report_rows.append(row)
        log(f"[{d}] {row}")
        path = os.path.join(FROZEN_DIR, f"frozen_{d}.csv")
        df.to_csv(path, index=False)
        with open(path, "rb") as f:
            hashes[f"frozen_{d}.csv"] = hashlib.sha256(f.read()).hexdigest()
        os.chmod(path, 0o444)

    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(os.path.join(OUT_DIR, "frozen_inputs_report.csv"), index=False)
    with open(os.path.join(OUT_DIR, "frozen_inputs_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_df.to_string(index=False))
    log("\n" + report_df.to_string(index=False))
    assert all(report_df["match"]), "S1: 카운트 assertion 불일치!"
    with open(os.path.join(FROZEN_DIR, "hashes.txt"), "w") as f:
        for k, v in hashes.items():
            f.write(f"{v}  {k}\n")
    log(f"\n입력 동결 완료 ({time.time()-t0:.1f}s). S1 통과, wc=0 행 0개, 해시 기록 완료.")


if __name__ == "__main__":
    main()
