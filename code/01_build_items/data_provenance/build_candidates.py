# What this script makes: rebuilds the candidate pools of river, airport, music and movie items from the raw downloads and checks them against the pools actually used. Used in the paper: Section 2 (datasets), Table 1.
"""데이터 출처 보존: 강·공항·영화·음악 후보풀과 표본 추출, 도시 순열·35,000 추출을 저장된 원본에서 다시 만들고
기존에 실제로 쓴 파일과 같은 집합(가능하면 같은 순서)인지 확인한다. 기존 파일은 읽기만 한다.

원래 명령은 세션 기록에 셸 인라인으로만 남아 있던 것을 파라미터·seed 그대로 옮겼다(출처는 각 함수 docstring).
원본: data_provenance/raw/ (SHA256·다운로드 시점은 data_provenance/SOURCES.md)
출력: data_provenance/rebuilt/*.csv, data_provenance/verify_report.json
사용: python3 data_provenance/build_candidates.py
"""
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
RAW = "data_provenance/raw"
OUT = "data_provenance/rebuilt"
os.makedirs(OUT, exist_ok=True)

SEED_SAMPLE = 20260827  # 강·공항·영화·음악 표본 추출 (random_state)
SEED_CITY = 20260826    # 도시 순열 (config_v21.SEED, np.random.default_rng)
GEONAMES_COLS = ['geonameid', 'name', 'asciiname', 'alternatenames', 'latitude', 'longitude', 'feature_class',
                 'feature_code', 'country_code', 'cc2', 'admin1', 'admin2', 'admin3', 'admin4', 'population',
                 'elevation', 'dem', 'timezone', 'moddate']
REPORT = {}


def final_pool(d):
    return pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False, na_values=[],
                       usecols=["item_id", "item", "truth"]).sort_values("item_id").reset_index(drop=True)


def country_map():
    """국가 코드 -> 표시 이름. 강·공항 모두 도시 풀의 매핑을 그대로 썼다."""
    return pd.read_csv("data/v13_city_pool.csv", keep_default_na=False, na_values=[])[
        ["country_code", "country_display_name"]].drop_duplicates()


def same(a, b):
    # 문자열로 비교: "1941"·"2046" 같은 제목이 csv에서 정수로 읽히는 문제 방지
    return bool(len(a) == len(b) and (np.asarray(a).astype(str) == np.asarray(b).astype(str)).all())


# ---------------------------------------------------------------------------
def river():
    """세션 b708066e 2026-09-14T12:18:26 / 12:19:28 / 12:19:42, 2026-09-20T11:43:42 / 11:44:10, step29_geo_domain_expansion.py"""
    rows = []
    with zipfile.ZipFile(f"{RAW}/allCountries.zip") as z, z.open("allCountries.txt") as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if p[6] == "H" and p[7] == "STM":          # feature class H, feature code STM
                rows.append(p)
    df = pd.DataFrame(rows, columns=GEONAMES_COLS)
    r = {"H_STM": len(df)}
    df = df[df.cc2 == ""]; r["cc2_empty"] = len(df)       # 여러 나라에 걸친 강 제외
    alt = df.alternatenames.apply(lambda x: 0 if x == "" else x.count(",") + 1)
    df = df[(alt >= 3) & (alt <= 15)]; r["alt_3_15"] = len(df)   # 별칭 3~15개
    df = df.merge(country_map(), on="country_code", how="inner"); r["country_mapped"] = len(df)
    df = df.drop_duplicates(subset=["name"]); r["dedup_name"] = len(df)   # 같은 이름은 첫 행만
    df["geonameid"] = df.geonameid.astype(int)
    df.to_csv(f"{OUT}/river_candidates.csv", index=False)

    used = pd.read_csv(f"{RAW}/used_intermediate/river_candidates.csv", low_memory=False)
    r["candidates_equal_used_ordered"] = same(df.geonameid, used.geonameid)

    # 파일럿 500: 2026-09-14 덤프의 후보(125,503개)에서 뽑았다. 그 덤프는 남아 있지 않다.
    pilot = pd.read_csv("data/domain_river_pool_500.csv")
    trial = df.sample(n=500, random_state=SEED_SAMPLE)
    r["pilot500_from_this_dump_equal"] = same(np.sort(trial.geonameid), np.sort(pilot.geonameid))
    r["pilot500_ids_present_in_candidates"] = int(pilot.geonameid.isin(df.geonameid).sum())

    # 확장 19,500: 파일럿을 뺀 나머지에서 random_state=SEED_SAMPLE (step29 prepare_new_pool)
    rem = df[~df.geonameid.isin(set(pilot.geonameid))]
    new = rem.sample(n=20000 - 500, random_state=SEED_SAMPLE).reset_index(drop=True)
    rebuilt = pd.DataFrame({"item_id": range(20000),
                            "item": list(pilot.river) + list(new.name),
                            "truth": list(pilot.truth) + list(new.country_display_name)})
    rebuilt.to_csv(f"{OUT}/river_pool_20000.csv", index=False)
    fp = final_pool("river")
    r["final_pool_equal_ordered"] = same(rebuilt.item, fp.item) and same(rebuilt.truth, fp.truth)
    REPORT["river"] = r


def airport():
    """세션 b708066e 2026-09-14T12:16:38 / 12:19:42, 2026-09-20T11:44:10, step29_geo_domain_expansion.py(target_total=None)"""
    air = pd.read_csv(f"{RAW}/ourairports.csv", keep_default_na=False, na_values=[])
    r = {"rows": len(air)}
    air = air[air.type == "medium_airport"]; r["medium_airport"] = len(air)
    air = air[air.name.str.strip() != ""]; r["name_nonempty"] = len(air)
    air = air.merge(country_map(), left_on="iso_country", right_on="country_code", how="inner"); r["country_mapped"] = len(air)
    air = air.drop_duplicates(subset=["name"]); r["dedup_name"] = len(air)
    air.to_csv(f"{OUT}/airport_candidates.csv", index=False)
    used = pd.read_csv(f"{RAW}/used_intermediate/airport_candidates.csv", keep_default_na=False, na_values=[])
    r["candidates_equal_used_ordered"] = same(air.id, used.id)

    pilot = pd.read_csv("data/domain_airport_pool_500.csv")
    trial = air.sample(n=500, random_state=SEED_SAMPLE)
    r["pilot500_from_this_download_equal_ordered"] = same(trial.id, pilot.id)
    rem = air[~air.id.isin(set(pilot.id))]
    new = rem.sample(n=len(rem), random_state=SEED_SAMPLE).reset_index(drop=True)
    rebuilt = pd.DataFrame({"item_id": range(500 + len(new)),
                            "item": list(pilot.airport) + list(new.name),
                            "truth": list(pilot.truth) + list(new.country_display_name)})
    rebuilt.to_csv(f"{OUT}/airport_pool.csv", index=False)
    fp = final_pool("airport")
    r["final_pool_n"] = len(fp)
    r["final_pool_equal_ordered"] = same(rebuilt.item, fp.item) and same(rebuilt.truth, fp.truth)
    r["final_pool_equal_as_set"] = set(zip(rebuilt.item, rebuilt.truth)) == set(zip(fp.item, fp.truth))
    REPORT["airport"] = r


def movie():
    """파일럿: 세션 b708066e 2026-09-14T11:47:32. 확장: 세션 6734f43a 2026-09-22T07:32:02, step38_movie_expansion.py"""
    d = json.load(open(f"{RAW}/movies_raw.json"))
    r = {"records": len(d)}
    # 파일럿 500: 감독 있음 -> 제목 중복 제거 -> 투표수 있음 -> 투표수 10~90% -> 500개
    m = pd.DataFrame([{"title": x["Title"], "director": x["Director"], "votes": x.get("IMDB Votes")}
                      for x in d if x.get("Director")]).drop_duplicates(subset=["title"]).reset_index(drop=True)
    m = m.dropna(subset=["votes"]).reset_index(drop=True); r["pilot_base_has_votes"] = len(m)
    lo, hi = m.votes.quantile([0.1, 0.9])
    mid = m[(m.votes >= lo) & (m.votes <= hi)].reset_index(drop=True); r["pilot_base_middle80"] = len(mid)
    s = mid.sample(n=500, random_state=SEED_SAMPLE).reset_index(drop=True)
    pilot = pd.read_csv("data/domain_movie_pool_500.csv")
    r["pilot500_equal_ordered"] = same(s.title, pilot.title) and same(s.director, pilot.director)

    # 확장: 감독 유효 -> 같은 제목에 감독이 2명 이상인 제목(동명이의) 전부 제거 -> 제목 중복 제거
    df = pd.DataFrame(d)
    valid = df[df.Director.notna() & (df.Director.str.strip() != "")].copy(); r["director_valid"] = len(valid)
    nd = valid.groupby("Title").Director.nunique()
    homonyms = sorted(nd[nd > 1].index); r["homonym_titles"] = homonyms
    clean = valid[~valid.Title.isin(homonyms)].drop_duplicates(subset="Title").reset_index(drop=True)
    clean = clean.rename(columns={"Title": "title", "Director": "director", "IMDB Votes": "votes"})[["title", "director", "votes"]]
    r["clean_pool"] = len(clean)
    matched = set(pilot.title) & set(clean.title)
    r["pilot_not_in_clean"] = sorted(set(pilot.title) - matched)
    new = clean[~clean.title.isin(matched)].reset_index(drop=True); r["new_pool"] = len(new)
    clean.to_csv(f"{OUT}/movie_candidates_full_clean.csv", index=False)
    new.to_csv(f"{OUT}/movie_candidates_new.csv", index=False)
    uc = pd.read_csv(f"{RAW}/used_intermediate/movie_candidates_full_clean.csv")
    un = pd.read_csv(f"{RAW}/used_intermediate/movie_candidates_new.csv")
    r["clean_equal_used_ordered"] = same(clean.title, uc.title)
    r["new_equal_used_ordered"] = same(new.title, un.title)
    rebuilt = pd.DataFrame({"item_id": range(500 + len(new)), "item": list(pilot.title) + list(new.title),
                            "truth": list(pilot.director) + list(new.director)})
    rebuilt.to_csv(f"{OUT}/movie_pool.csv", index=False)
    fp = final_pool("movie")
    r["final_pool_n"] = len(fp)
    r["final_pool_equal_ordered"] = same(rebuilt.item, fp.item) and same(rebuilt.truth, fp.truth)
    REPORT["movie"] = r


def music():
    """파일럿: 세션 b708066e 2026-09-14T11:47:32. 확장: step27_music_expansion.py prepare_new_pool"""
    sdf = pd.read_csv(f"{RAW}/spotify_songs.csv")
    r = {"rows": len(sdf)}
    sdf = sdf.dropna(subset=["track_name", "track_artist"]).drop_duplicates(
        subset=["track_name", "track_artist"]).reset_index(drop=True); r["unique_pairs"] = len(sdf)
    lo, hi = sdf.track_popularity.quantile([0.1, 0.9])
    mid = sdf[(sdf.track_popularity >= lo) & (sdf.track_popularity <= hi)].reset_index(drop=True); r["pilot_base_middle80"] = len(mid)
    s = mid.sample(n=500, random_state=SEED_SAMPLE)[["track_name", "track_artist"]].reset_index(drop=True)
    pilot = pd.read_csv("data/domain_music_pool_500.csv")
    r["pilot500_equal_ordered"] = same(s.track_name, pilot.song) and same(s.track_artist, pilot.artist)
    mg = sdf.merge(pilot[["song", "artist"]], left_on=["track_name", "track_artist"], right_on=["song", "artist"],
                   how="left", indicator=True)
    new = mg[mg._merge == "left_only"][["track_name", "track_artist"]].reset_index(drop=True); r["new_pool"] = len(new)
    rebuilt = pd.DataFrame({"item_id": range(500 + len(new)), "item": list(pilot.song) + list(new.track_name),
                            "truth": list(pilot.artist) + list(new.track_artist)})
    rebuilt.to_csv(f"{OUT}/music_pool.csv", index=False)
    fp = final_pool("music")
    r["final_pool_n"] = len(fp)
    r["final_pool_equal_ordered"] = same(rebuilt.item.astype(str), fp.item.astype(str)) and same(rebuilt.truth.astype(str), fp.truth.astype(str))
    REPORT["music"] = r


def city():
    """v13_city_pool.csv(112,825개) -> 순열(step02_pilot500.py work_a_sample) -> 앞 35,000개(step09_expand35000.py)"""
    pool = pd.read_csv("data/v13_city_pool.csv", keep_default_na=False, na_values=[])
    rng = np.random.default_rng(SEED_CITY)
    perm = pool.iloc[rng.permutation(len(pool))].reset_index(drop=True)
    used = pd.read_csv("data/v21_city_pool_permutation.csv")
    r = {"v13_pool": len(pool), "permutation_equal_used": same(perm.geonameid, used.geonameid)}
    first = perm.iloc[:35000]
    first[["geonameid", "name", "country_display_name"]].to_csv(f"{OUT}/city_pool_35000.csv", index=False)
    fp = final_pool("city")
    r["final_pool_n"] = len(fp)
    r["first35000_equal_final_as_set"] = set(first.geonameid) == set(fp.item_id)
    tr = dict(zip(first.geonameid, first.country_display_name))
    r["truth_equal"] = bool(all(tr[i] == t for i, t in zip(fp.item_id, fp.truth)))
    REPORT["city"] = r


if __name__ == "__main__":
    for fn in [movie, music, airport, city, river]:
        fn(); print(fn.__name__, json.dumps(REPORT[fn.__name__], ensure_ascii=False), flush=True)
    json.dump(REPORT, open("data_provenance/verify_report.json", "w"), indent=2, ensure_ascii=False)
