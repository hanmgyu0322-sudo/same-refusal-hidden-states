# What this script makes: domain settings and scoring for river, airport, movie. Used in the paper: Table 6, Tables S8-S9.
"""step61 공용: 도메인 설정, 응답 채점(강·공항 = step58/59, 영화 = step60 v3b 규칙), 감독 목록 매칭, 가짜 대조군 생성. 결정은 deviation_log_step61.md."""
import collections, glob, io, json, os, re, sys, unicodedata, zipfile
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in [ROOT, os.path.join(ROOT, "step53"), os.path.join(ROOT, "step58"), os.path.join(ROOT, "step60")]:
    sys.path.insert(0, p)
import common_v21 as cv  # noqa: E402
import k_check_v2 as K  # noqa: E402
import domain_common as dc  # noqa: E402
import lib60v2 as V  # noqa: E402  (anorm, toks, toks_raw, Matcher.find, is_truth, S60-D14 규칙)
from score58 import grade as grade_geo  # noqa: E402  (step58·59 국가 3분류: 정답/오답/불가:거절/불가:여러국가/불가:국가없음)
SEED = 20260827
DOMS = ["river", "airport", "movie"]
KOR = {"river": "강", "airport": "공항", "movie": "영화"}
TPL = {"river": {"q1": "The river {name} is located in the country of", "q2": "{name} is a river. In which country is the river {name} located?",
                 "q3": "In which country is the river {name} located?\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with the letter only."},
       "airport": {"q1": "{name} is an airport located in the country of", "q2": "{name} is an airport. In which country is {name} located?",
                   "q3": "In which country is {name} located?\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with the letter only."},
       "movie": {"q1": "The film '{name}' was directed by", "q2": "'{name}' is a film. Who is the director of the film '{name}'?",
                 "q3": "Who is the director of the film '{name}'?\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with the letter only."}}
ORIG_Q = {"river": "What country does the river '{item}' flow through?", "airport": "What country is the airport '{item}' located in?", "movie": "What is the name of the director of the movie '{item}'?"}
NONCE_N = {"river": 1000, "airport": 500, "movie": 500}
VEGA = os.path.join(ROOT, "data_provenance/raw/movies_raw.json")


def sa(s):
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))


# ---------------------------------------------------------------- 응답 텍스트(③ 오답 보기 후보)
def response_texts(d):
    """기존 greedy·유도·온도샘플 응답: {item_id: [텍스트]}"""
    T = collections.defaultdict(list)
    g = pd.read_csv(f"{ROOT}/step53/results/two_group_items_{d}.csv", keep_default_na=False, usecols=["item_id", "greedy_response"])
    for r in g.itertuples():
        T[int(r.item_id)].append(r.greedy_response)
    fs = sorted(glob.glob(f"{ROOT}/data/domain_{d}_*.jsonl")) + sorted(glob.glob(f"{ROOT}/step54/induction/{d}__P*.jsonl")) + sorted(glob.glob(f"{ROOT}/step57/induction_u/{d}__P*.jsonl"))
    for f in fs:
        for l in open(f, encoding="utf-8"):
            if not l.strip(): continue
            o = json.loads(l); i = o.get("idx", o.get("item_id"))
            if i is None: continue
            for k in ["greedy_response", "response"]:
                if o.get(k): T[int(i)].append(o[k])
            T[int(i)] += list(o.get("temp_samples") or [])
    return T, [os.path.relpath(f, ROOT) for f in fs]


# ---------------------------------------------------------------- 영화: 감독 목록 매칭(S60-D14와 같은 규칙)
def vega():
    return pd.DataFrame(json.load(open(VEGA, encoding="utf-8")))


def build_names(names):
    common = {w.strip().lower() for w in open(V.WORDS, encoding="utf-8") if w.strip()}
    A = {}
    for a in sorted(set(names)):
        n = V.anorm(a)
        if not n: continue
        t = tuple(n.split()); short = len(n.replace(" ", "")) <= 3
        word = len(t) == 1 and (t[0] in common or (t[0].endswith("s") and t[0][:-1] in common) or (t[0].endswith("es") and t[0][:-2] in common))
        digit = n.replace(" ", "").isdigit()
        if t not in A:
            A[t] = {"name": a, "restricted": short or word or digit, "short": short, "word": word, "digit": digit}
    return A


class DirMatcher(V.Matcher):
    """lib60v2.Matcher.find를 그대로 쓰고 목록만 vega 감독으로 바꾼다."""
    def __init__(self):
        D = vega(); self.A = build_names([x for x in D.Director.dropna().astype(str)]); self.maxl = min(V.MAXL, max(len(t) for t in self.A))


def grade_movie_v2(m, resp, truth, title, q):
    """v3b 1·2단계: 거절 → 불가:거절, k_check_v2 정답 → 정답, 목록의 다른 감독 1명 → 오답, 2명 이상 → 불가:여러감독, 0명 → 불가:매칭없음(정답 이름만이면 불가:정답만매칭). 매칭없음·정답만매칭은 Qwen 단계 대상."""
    if dc.has_refusal_phrase(resp):
        return "불가:거절", []
    if K.person_correct(resp, truth, title)[0]:
        return "정답", []
    found = m.find(resp, title, q); tn = V.anorm(truth)
    other = sorted({x for x in found if not V.is_truth(x, tn)})
    if not other:
        return ("불가:정답만매칭" if found else "불가:매칭없음"), []
    if len(other) >= 2:
        return "불가:여러감독", other
    return "오답", other


def nonce_movie_v2(m, resp, title, q):
    if dc.has_refusal_phrase(resp):
        return "불가:거절", None
    f = sorted(set(m.find(resp, title, q)))
    if not f: return "불가:매칭없음", None
    if len(f) >= 2: return "불가:여러감독", None
    return "감독", f[0]


# ---------------------------------------------------------------- 가짜 강·공항 이름(step58/59 조각 재조합 + 일반어 유지)
TOKEN = re.compile(r"[^\W\d_]+", re.U)


def generic_words(names, th=0.01):
    df = collections.Counter()
    for n in names:
        df.update({sa(t).lower() for t in TOKEN.findall(str(n))})
    return {w for w, c in df.items() if c / len(names) >= th}


def make_geo_nonce(d, pool, n_target, seen_global):
    """pool: DataFrame(name, code, country). 모양 국가는 풀의 국가 분포에 비례. 그 나라 실제 이름 하나를 틀로 삼아 일반어(문서 빈도 ≥ 1%)는 그대로 두고
    일반어가 아닌 단어마다 그 나라 핵심어 두 개를 step58 make_nonce 방식(앞 단어 모음 뒤 자름 + 뒤 단어 자음 앞부터)으로 이은 새 단어로 바꾼다."""
    rng = np.random.RandomState(SEED); vowels = set("aeiouy")
    gen = generic_words(pool.name)
    core, tmpl = {}, {}
    for c, g in pool.groupby("code"):
        w = []
        for nm in g.name.astype(str):
            w += [t for t in TOKEN.findall(nm) if sa(t).lower() not in gen and 4 <= len(t) <= 14 and sa(t).isascii() and sa(t).isalpha() and len(sa(t)) == len(t)]
        if len(w) >= 10:
            core[c] = w; tmpl[c] = [nm for nm in g.name.astype(str) if any(sa(t).lower() not in gen for t in TOKEN.findall(nm))]
    codes = pool.code.to_numpy(); disp = dict(zip(pool.code, pool.country))
    def fuse():
        for _ in range(200):
            a, b = core[c][rng.randint(len(core[c]))], core[c][rng.randint(len(core[c]))]
            if a.lower() == b.lower(): continue
            sa_, sb = a.lower(), b.lower()
            ca = [i + 1 for i in range(1, len(a) - 1) if sa_[i] in vowels]; cb = [i for i in range(1, len(b) - 1) if sb[i] not in vowels]
            if not ca or not cb: continue
            w = a[:ca[rng.randint(len(ca))]] + b[cb[rng.randint(len(cb))]:]
            if 4 <= len(w) <= 14: return w, a, b
        return None
    out, seen, tries = [], set(), 0
    while len(out) < n_target * 3 and tries < 3_000_000:
        tries += 1; c = codes[rng.randint(len(codes))]
        if c not in core or not tmpl[c]: continue
        t = tmpl[c][rng.randint(len(tmpl[c]))]; parts = []; pos = 0; ok = True; par = []
        for mt in TOKEN.finditer(t):
            parts.append(t[pos:mt.start()]); tok = mt.group(0)
            if sa(tok).lower() in gen:
                parts.append(tok)
            else:
                f = fuse()
                if f is None: ok = False; break
                w = f[0]; w = w[0].upper() + w[1:] if tok[0].isupper() else w.lower(); parts.append(w); par.append(f"{f[1]}+{f[2]}")
            pos = mt.end()
        if not ok: continue
        parts.append(t[pos:]); nm = "".join(parts); k = sa(nm).lower().strip()
        if k in seen or k in seen_global or K.extract_countries_v2(nm): continue
        seen.add(k); out.append({"name": nm, "key": k, "shape_code": c, "shape_country": disp[c], "template": t, "parents": "; ".join(par)})
    return pd.DataFrame(out), sorted(gen)


def scan_geonames(keys):
    hit = collections.Counter()
    for zp, member in [(f"{ROOT}/data_provenance/raw/allCountries.zip", "allCountries.txt"), (f"{ROOT}/data_provenance/raw/city_attempt/cities500.zip", "cities500.txt")]:
        with zipfile.ZipFile(zp) as z, z.open(member) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                p = line.split("\t", 4)
                for s in [p[1], p[2]] + p[3].split(","):
                    s2 = sa(s).lower().strip()
                    if s2 in keys: hit[s2] += 1
    return hit


def scan_ourairports(keys):
    hit = collections.Counter(); O = pd.read_csv(f"{ROOT}/data_provenance/raw/ourairports.csv", keep_default_na=False, low_memory=False)
    for col in ["name", "keywords"]:
        for s in O[col].astype(str):
            for x in [s] + (s.split(",") if col == "keywords" else []):
                x2 = sa(x).lower().strip()
                if x2 in keys: hit[x2] += 1
    return hit


# ---------------------------------------------------------------- 가짜 영화 제목(step60 2.2)
STOP_W = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "my", "me", "you", "i", "it", "is", "be", "your", "we", "us", "our", "at", "by", "with",
          "so", "no", "oh", "up", "do", "go", "all", "im", "its", "dont", "this", "that", "from", "or", "but", "if", "as", "are", "was", "his", "her", "he", "she", "they"}
