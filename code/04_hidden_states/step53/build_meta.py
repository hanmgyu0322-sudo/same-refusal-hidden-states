# What this script makes: per-item metadata for the baselines (popularity, surface features, response length). Used in the paper: baselines POP/SURF/LEN in Tables 3-5, S1-S4.
"""step53 작업5 메타(87,161문항). step49 동결 메타(step66)와 같은 정의:
 entity_group = 정답, greedy_response_word_count = greedy 응답 공백 단어 수, name_length = 항목명 글자 수,
 question_token_len = 질문 문장 토큰 수(특수토큰 제외), popularity_proxy = 도시 GeoNames 인구 / 공항 OurAirports scheduled_service /
 음악 Spotify track_popularity(step50 재조인 규칙: 파일럿 500은 파일럿 값, 나머지는 원본에서 (곡,아티스트) 중복행 값이 하나일 때만) /
 영화 IMDB 투표수(movie_candidates_full_clean.csv 제목 매칭) / 강 없음.
행 순서 = step53/vectors/C/{domain}_item_ids.npy 와 같음(assert). 결과: step53/results/meta_{domain}.csv (읽기 전용)"""
import os
import sys

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "step53"))
from config_v21 import MODEL  # noqa: E402
from extract_common import load_items, DOMAINS  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL)


def music_pop():
    src = pd.read_csv("step50/external/spotify_songs.csv")
    g = src.dropna(subset=["track_name", "track_artist"]).groupby(["track_name", "track_artist"])["track_popularity"]
    nun, first = g.nunique(), g.first()
    pool = pd.read_csv("data/domain_music_pool_expanded.csv")
    pilot = pd.read_csv("data/domain_music_pool_500.csv")["popularity"].to_numpy()
    out = {}
    for r in pool.itertuples():
        if r.idx < 500:
            out[r.idx] = pilot[r.idx]
        else:
            k = (r.song, r.artist)
            out[r.idx] = first[k] if k in nun.index and nun[k] == 1 else np.nan
    return out


def main():
    items = load_items()
    resp = {}
    for d in DOMAINS:
        it = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False, usecols=["item_id", "greedy_response"])
        resp[d] = dict(zip(it.item_id, it.greedy_response))
    pop = {"city": pd.read_csv("data/v13_city_pool.csv", keep_default_na=False, na_values=[]).set_index("geonameid")["population"].to_dict(),
           "airport": pd.read_csv("data_provenance/rebuilt/airport_candidates.csv").set_index("name")["scheduled_service"].map({"yes": 1, "no": 0}).to_dict(),
           "movie": pd.read_csv("data_provenance/rebuilt/movie_candidates_full_clean.csv").set_index("title")["votes"].to_dict(),
           "music": music_pop()}
    for d in DOMAINS:
        x = items[d].copy()
        ids = np.load(f"step53/vectors/C/{d}_item_ids.npy")
        assert np.array_equal(ids, x.item_id.to_numpy()), d
        x["y"] = (x.group == "A_DirectRecall").astype(int)
        x["entity_group"] = x.truth.astype(str)
        x["greedy_response_word_count"] = [len(str(resp[d][i]).split()) for i in x.item_id]
        x["name_length"] = x["item"].astype(str).str.len()
        x["question_token_len"] = [len(tok(q, add_special_tokens=False)["input_ids"]) for q in x.question]
        if d == "river":
            x["popularity_proxy"] = np.nan
        elif d in ("city", "music"):
            x["popularity_proxy"] = x.item_id.map(pop[d]).astype(float)
        else:
            x["popularity_proxy"] = x["item"].map(pop[d]).astype(float)
        # step49 동결 메타와 겹치는 항목에서 정의 일치 확인
        f = pd.read_csv(f"frozen/frozen_{d}.csv").set_index("item_id")
        common = x[x.item_id.isin(f.index)].set_index("item_id")
        chk = {c: int((common[c].fillna(-1).values != f.loc[common.index, c].fillna(-1).values).sum())
               for c in ["greedy_response_word_count", "name_length", "question_token_len", "popularity_proxy"]}
        print(d, len(x), "step49 겹침", len(common), "불일치", chk, "| 유명도 커버리지", round(x.popularity_proxy.notna().mean(), 4),
              "| wc=0 행", int((x.greedy_response_word_count == 0).sum()), flush=True)
        out = f"step53/results/meta_{d}.csv"
        x.drop(columns=["question"]).to_csv(out, index=False)
        os.chmod(out, 0o444)


if __name__ == "__main__":
    main()
