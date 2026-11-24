# What this script makes: music re-scoring with the artist list (v2). Used in the paper: Table 6 (music).
"""step60 v2 재채점(S60-D13~, 결과 확인 후): 오답 판정을 TidyTuesday 아티스트 목록 매칭으로 바꾼다. 정답 판정(k_check_v2, lib60.grade의 '정답')은 그대로."""
import os, re, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "step60"))
import lib60 as G  # noqa: E402
dc, K = G.dc, G.K
TT = os.path.join(ROOT, "data_provenance/raw/spotify_songs.csv")
WORDS = os.path.join(ROOT, "data_provenance/wordlist/nltk_words_en.txt")
MAXL = 10
EXCLUDE = {"various artists"}  # 아티스트가 아닌 모음 표기(S60-D14)


def anorm(s):
    """악센트 제거, 소문자, '&' → and, 구두점 → 공백, 앞의 'the ' 제거."""
    s = K.strip_accents(str(s)).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    if s != "the the":  # 'The The'는 'the'만 남지 않게 그대로 둔다(k_check_v2 v2.1과 같은 원칙)
        s = re.sub(r"^the\s+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def toks(s):
    """응답 쪽 토큰(anorm과 같은 정규화, 'the' 제거는 하지 않음)."""
    s = K.strip_accents(str(s)).lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", s).split()


def toks_raw(s):
    """toks와 같은 위치의 원문 토큰(대소문자 확인용)."""
    s = K.strip_accents(str(s)).replace("&", " and ")
    return re.sub(r"[^A-Za-z0-9]+", " ", s).split()


def load_artists():
    S = pd.read_csv(TT, keep_default_na=False)
    common = {w.strip().lower() for w in open(WORDS, encoding="utf-8") if w.strip()}  # 목록 표제어 전체(대소문자 무시, S60-D14)
    A = {}
    for a in sorted(set(S.track_artist)):
        n = anorm(a)
        if not n or n in EXCLUDE:
            continue
        t = tuple(n.split())
        short = len(n.replace(" ", "")) <= 3
        word = len(t) == 1 and (t[0] in common or (t[0].endswith("s") and t[0][:-1] in common) or (t[0].endswith("es") and t[0][:-2] in common))  # 복수형 -s/-es
        digit = n.replace(" ", "").isdigit()
        if t not in A:
            A[t] = {"name": a, "restricted": short or word or digit, "short": short, "word": word, "digit": digit}
    return A


class Matcher:
    def __init__(self):
        self.A = load_artists()
        self.maxl = min(MAXL, max(len(t) for t in self.A))

    def find(self, resp, title, q):
        """에코 제거 후 응답에서 목록 아티스트를 왼쪽부터 가장 긴 일치로 찾는다. 제한 아티스트는 바로 앞 토큰이 'by'이거나
        (① 문장 완성은 프롬프트가 'performed by'로 끝나므로) 응답 첫 위치일 때만 인정. 제목 안에 나오는 아티스트(피처링·리믹서)는 에코로 뺀다."""
        text = K.strip_echo(resp, title)
        text = K.remove_ci(text, str(title))
        t = toks(text); raw = toks_raw(text); tt = " " + " ".join(toks(title)) + " "
        assert len(t) == len(raw)
        out, i = [], 0
        while i < len(t):
            hit = None
            for L in range(min(self.maxl, len(t) - i), 0, -1):
                key = tuple(t[i:i + L])
                if key[0] == "the" and len(key) > 1:
                    key2 = key[1:]
                else:
                    key2 = None
                for k in (key, key2):
                    if k is None or k not in self.A:
                        continue
                    a = self.A[k]
                    if a["restricted"]:
                        c0 = i + (L - len(k))  # 이름 본체의 첫 토큰 위치('the' 생략형이면 한 칸 뒤)
                        if not ((i > 0 and t[i - 1] == "by") or (q == "q1" and i == 0)):
                            continue
                        if not (raw[c0][0].isupper() or raw[c0][0].isdigit()):
                            continue
                    if f" {' '.join(k)} " in tt:
                        continue
                    hit = (k, L); break
                if hit:
                    break
            if hit:
                out.append(" ".join(hit[0])); i += hit[1]
            else:
                i += 1
        return out


def is_truth(n, truth_n):
    return dc._names_match(n, truth_n)


def grade_v2(m, resp, truth, title, old, q):
    """반환: 정답 / 오답 / 불가:거절 / 불가:매칭없음 / 불가:정답만매칭 / 불가:여러아티스트."""
    if old == "정답":
        return "정답", []
    if dc.has_refusal_phrase(resp):
        return "불가:거절", []
    found = m.find(resp, title, q); tn = anorm(truth)
    other = sorted({x for x in found if not is_truth(x, tn)})
    if not other:
        return ("불가:정답만매칭" if found else "불가:매칭없음"), []
    if len(other) >= 2:
        return "불가:여러아티스트", other
    return "오답", other


def nonce_v2(m, resp, title, q):
    if dc.has_refusal_phrase(resp):
        return "불가:거절", None
    f = sorted(set(m.find(resp, title, q)))
    if not f:
        return "불가:매칭없음", None
    if len(f) >= 2:
        return "불가:여러아티스트", None
    return "아티스트", f[0]
