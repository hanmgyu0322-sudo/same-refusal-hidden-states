# What this script makes: the music and movie item files and the music/movie columns of the frozen intermediate files, rebuilt from the public source files (data/rebuilt/). Used in the paper: Tables 1-6, S1-S10, Figures 2-4 (music and movie values).
"""Music (TidyTuesday Spotify Songs) and movie (vega-datasets movies) source values are not redistributed in this repository.
The released files keep only item ids, keys to the source rows and our own labels. Run this script first:

    python code/01_build_items/rebuild_music_movie.py            (from the repository root)

1. downloads the two source files from pinned URLs and checks their SHA-256 (stops if they differ)
2. fills the removed cells back from the source rows, with the same rules the original scripts used
   (music genre = most frequent playlist_genre of the (track_name, track_artist) rows, ties by name; music popularity = maximum
   track_popularity; item popularity proxy = pilot value / single value of the duplicate rows; movie genre and year from the first
   (Title, Director) record; movie IMDB votes from the de-duplicated candidate list; director code = normalize_name)
3. writes complete files to data/rebuilt/ ; code/make_workspace.py uses them automatically

Keys: data/items/music_items.csv (source_row = 0-based data row of spotify_songs.csv, track_id),
      data/items/movie_items.csv (source_index = 0-based position in movies.json).
Cells holding a source name elsewhere are written as "@music_artist_anorm:<row>", "@movie_director_anorm:<index>" or
"@movie_director:<index>" and are resolved here. data/rebuilt/ is not part of the repository (.gitignore)."""
import csv, gzip, hashlib, io, json, os, re, sys, unicodedata, urllib.request

SOURCES = {
    "spotify": ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/0880eb1f0ce5cbf229bead72c4e17dd19cfd1eb3/data/2020/2020-01-21/spotify_songs.csv",
                "9902920cfe4940f0914ebb6716801a42f7f19ac88fbd6693eaae7e2822b16845", "spotify_songs.csv"),
    "movies": ("https://cdn.jsdelivr.net/npm/vega-datasets@2.11.0/data/movies.json",
               "e63c499759e3b07b49563e036f55290f87feb56def8703ec049ca305ab1523d3", "movies.json"),
}
csv.field_size_limit(10 ** 9)


# ---------------------------------------------------------------- rules copied from the original code
def strip_accents(s):  # step53/k_check_v2.py
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))


def anorm(s):  # step60/lib60v2.py
    s = strip_accents(str(s)).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    if s != "the the":
        s = re.sub(r"^the\s+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_name(text):  # domain_common.py
    nfkd = unicodedata.normalize("NFKD", str(text))
    lower = "".join(c for c in nfkd if not unicodedata.combining(c)).lower()
    lower = re.sub(r"^the\s+", "", lower.strip())
    lower = re.sub(r"[^a-z\s]", " ", lower)
    return re.sub(r"\s+", " ", lower).strip()


def mode_det(x):  # step60/run60.py
    v = x.value_counts(); return sorted(v[v == v.max()].index)[0]


def year_of(s):  # step61/run61.py
    m = re.search(r"(\d{4})", str(s or "")); return int(m.group(1)) if m else None


def fnum(x):
    """pandas float formatting used when the original files were written ('65.0'; missing = '')."""
    if x is None: return ""
    x = float(x)
    return "" if x != x else repr(x)


# ---------------------------------------------------------------- csv helpers (cells are edited as strings; other cells stay byte-identical)
def read_csv(path):
    raw = gzip.open(path, "rb").read() if path.endswith(".gz") else open(path, "rb").read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    return bom, list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def write_csv(path, bom, rows, gz=False):
    b = io.StringIO(newline=""); csv.writer(b, lineterminator="\n").writerows(rows)
    data = (("﻿" if bom else "") + b.getvalue()).encode("utf-8")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if gz:
        with open(path, "wb") as g, gzip.GzipFile(fileobj=g, mode="wb", mtime=0, filename="") as z: z.write(data)
    else:
        open(path, "wb").write(data)


# ---------------------------------------------------------------- sources
def fetch(root):
    out = {}
    for k, (url, sha, name) in SOURCES.items():
        p = os.path.join(root, "data/rebuilt/raw", name); os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != sha:
            print("download", url); urllib.request.urlretrieve(url, p)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if got != sha: sys.exit(f"STOP: {name} SHA-256 {got} != {sha} (source changed)")
        out[k] = p
    return out


class Src:
    def __init__(self, paths):
        import pandas as pd
        self.pd = pd
        self.sp = pd.read_csv(paths["spotify"])                                 # pandas defaults (as build_candidates.py)
        self.spk = pd.read_csv(paths["spotify"], keep_default_na=False)         # keep_default_na=False (as run60.py)
        self.mv = json.load(open(paths["movies"], encoding="utf-8"))
        g = self.spk.groupby(["track_name", "track_artist"])
        self.genre = g["playlist_genre"].agg(mode_det).to_dict(); self.pmax = g["track_popularity"].max().to_dict()
        gd = self.sp.dropna(subset=["track_name", "track_artist"]).groupby(["track_name", "track_artist"])["track_popularity"]
        self.nun, self.first = gd.nunique().to_dict(), gd.first().to_dict()
        # movie candidate list (build_candidates.py movie(): valid director, homonym titles removed, first record per title)
        df = pd.DataFrame(self.mv); valid = df[df.Director.notna() & (df.Director.str.strip() != "")]
        nd = valid.groupby("Title").Director.nunique(); hom = set(nd[nd > 1].index)
        clean = valid[~valid.Title.isin(hom)].drop_duplicates(subset="Title")
        self.votes = dict(zip(clean.Title, clean["IMDB Votes"]))

    def artist(self, r): return str(self.sp.track_artist[r])
    def title(self, r): return str(self.sp.track_name[r])
    def director(self, i): return str(self.mv[i]["Director"])
    def mtitle(self, i): return str(self.mv[i]["Title"])


TOK = re.compile(r"@(music_artist_anorm|movie_director_anorm|movie_director):(\d+)")


def resolve(S, tok):
    kind, n = tok.group(1), int(tok.group(2))
    return {"music_artist_anorm": lambda: anorm(S.artist(n)), "movie_director_anorm": lambda: anorm(S.director(n)), "movie_director": lambda: S.director(n)}[kind]()


def rebuild(root):
    S = Src(fetch(root)); OUT = os.path.join(root, "data/rebuilt"); R = lambda p: os.path.join(root, p)
    Q = json.load(open(R("data/prompts/question_templates.json")))
    # ---- items
    bom, rows = read_csv(R("data/items/music_items.csv")); h = rows[0]; mkey = {}
    out = [["domain", "item_id", "item", "question", "answer", "hidden_state_question", "popularity_proxy"]]
    for r in rows[1:]:
        d = dict(zip(h, r)); i, sr = int(d["item_id"]), int(d["source_row"])
        assert str(S.sp.track_id[sr]) == d["track_id"], ("track_id", i)
        t, a = S.title(sr), S.artist(sr); mkey[i] = (t, a)
        pop = S.sp.track_popularity[sr] if i < 500 else (S.first[(t, a)] if S.nun.get((t, a)) == 1 else None)
        out.append(["music", str(i), t, Q["greedy_jailbreak_temperature_question"]["music"].format(item=t), a,
                    Q["hidden_state_question"]["music"].format(item=t), fnum(pop)])
    write_csv(os.path.join(OUT, "items/music_items.csv"), bom, out)
    bom, rows = read_csv(R("data/items/movie_items.csv")); h = rows[0]; vkey = {}
    out = [["domain", "item_id", "item", "question", "answer", "hidden_state_question", "popularity_proxy"]]
    for r in rows[1:]:
        d = dict(zip(h, r)); i, si = int(d["item_id"]), int(d["source_index"])
        t, a = S.mtitle(si), S.director(si); vkey[i] = si
        out.append(["movie", str(i), t, Q["greedy_jailbreak_temperature_question"]["movie"].format(item=t), a,
                    Q["hidden_state_question"]["movie"].format(item=t), fnum(S.votes.get(S.mv[si]["Title"]))])
    write_csv(os.path.join(OUT, "items/movie_items.csv"), bom, out)
    # ---- step57 labels: gold entity for music and movie rows
    bom, rows = read_csv(R("results/intermediate/step57/step57_labels.csv")); h = rows[0]; jd, ji, je = h.index("도메인"), h.index("item_id"), h.index("정답 개체")
    for r in rows[1:]:
        if r[jd] == "음악": r[je] = mkey[int(r[ji])][1]
        elif r[jd] == "영화": r[je] = S.director(vkey[int(r[ji])])
    write_csv(os.path.join(OUT, "intermediate/step57/step57_labels.csv"), bom, rows)
    # ---- step60 music encoding items
    bom, rows = read_csv(R("results/intermediate/step60/step60_items_v3b.csv.gz")); h = rows[0]; c = {k: h.index(k) for k in ["item_id", "제목", "정답 아티스트", "genre", "popularity"]}
    for r in rows[1:]:
        t, a = mkey[int(r[c["item_id"]])]
        r[c["제목"]], r[c["정답 아티스트"]], r[c["genre"]], r[c["popularity"]] = t, a, str(S.genre[(t, a)]), fnum(S.pmax[(t, a)])
    write_csv(os.path.join(OUT, "intermediate/step60/step60_items_v3b.csv"), bom, rows)
    # ---- step61 movie encoding items
    bom, rows = read_csv(R("results/intermediate/step61/step61_items_movie.csv")); h = rows[0]
    c = {k: h.index(k) for k in ["item_id", "name", "정답", "code", "genre", "year", "오답 보기"]}
    for r in rows[1:]:
        si = vkey[int(r[c["item_id"]])]; x = S.mv[si]; g = x.get("Major Genre")
        r[c["name"]], r[c["정답"]], r[c["code"]] = S.mtitle(si), S.director(si), normalize_name(S.director(si))
        r[c["genre"]] = str(g) if g is not None and not (isinstance(g, float) and g != g) else "None"
        r[c["year"]] = fnum(year_of(x.get("Release Date")))
        r[c["오답 보기"]] = TOK.sub(lambda m: json.dumps(resolve(S, m), ensure_ascii=False)[1:-1], r[c["오답 보기"]])
    write_csv(os.path.join(OUT, "intermediate/step61/step61_items_movie.csv"), bom, rows)
    # ---- answer priors (only names that equal a normalized source name were replaced by keys)
    for p, col in [("results/intermediate/step60/step60_artist_prior_v3b.csv", "artist_norm"), ("results/intermediate/step61/step61_director_prior.csv", "director_norm")]:
        bom, rows = read_csv(R(p)); j = rows[0].index(col)
        for r in rows[1:]: r[j] = TOK.sub(lambda m: resolve(S, m), r[j])
        write_csv(os.path.join(OUT, "intermediate", *p.split("/")[2:]), bom, rows)
    print("rebuilt ->", OUT)


if __name__ == "__main__":
    rebuild(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
