"""
step53 작업1 — K판정(정답 체크) 로직 v2. 기존 common_v21 / domain_common은 수정하지 않는다(step49·50 동결 결과의 근거).
행동 라벨링(거절/환각/미분류) 규칙은 건드리지 않고, "greedy 응답이 정답을 말했는가"만 판정한다.

반영한 수정(지시서 §작업1 번호):
 7. 항목명 에코: 판정 전에 응답에서 질문 항목명 전체를 지운다. 음악·영화는 응답 안에서 따옴표로 인용된 문자열 중
    질문 제목의 일부인 것도 지운다(제목을 줄여 인용한 경우). [검증 후 수정: 처음엔 제목 조각을 응답 전체에서 지웠으나
    'with Sigala' 조각 때문에 'is by Sigala' 같은 정답까지 지워져 기존 K=1 33건이 탈락 → 인용 범위로 축소]
 1~4. 음악·영화: 대문자 어구 후보 추출 대신, NFKD 악센트 제거·소문자·기호→공백으로 정규화한 응답 안에서 정답 이름의
    토큰열을 단어 경계로 찾는다(악센트, 이름 중간 소문자 단어 de/del/van/of/the, 'ABBA. It' 문장 경계, AC/DC·will.i.am·10cc
    같은 기호·소문자 표기를 모두 처리). 일반어와 겹치는 이름(Heart, Pilot 등)의 오탐을 막기 위해, 원문에서 일치한 각 단어는
    대문자·숫자로 시작해야 한다. 단, 정답 표기 자체가 소문자인 단어(FKA twigs의 twigs, will.i.am)와 이름 안 연결어
    (de, del, van, of, the, and, in, for, to 등)는 소문자를 허용한다. 2단어 이름은 성·이름 순서가 바뀐 것도 허용한다(기존 분류기와 동일).
 5. 도시·강·공항: 추출된 국가 후보 안에 정답 국가가 있으면 정답(후보 수 무관).
 6. 국가 추출은 긴 이름부터, **모든 등장 위치**를 지운다(기존 함수는 첫 등장만 지워 'Northern Ireland'가 두 번 나오면
    두 번째에서 'Ireland'가 따로 잡혔음).
 검증 후 추가(hedge_rule, 1차 검증에서 Charlo 오탐이 확인돼 추가, verify 로그에 규칙 없는 결과도 함께 남김). 처음엔 나열형 전체를 제외했으나
    기존 K=1 594건(모두 같은 나라 안의 여러 장소 나열)이 탈락 → '나열형이면서 서로 다른 국가 2개 이상'으로 축소: 도시·강·공항에서 "같은 이름의 장소가 여러 곳 있다"는 나열형 응답은 특정 국가를
    답한 것이 아니므로 정답으로 보지 않는다(step52 검수의 '오탐' Charlo 사례).

v2.1 (작업2 항목 점검에서 발견, 그룹 확정·분석 전 수정): ① 도시·강·공항은 항목명≠정답이면 항목명을 응답 전체에서 지움
  (Christmas Island 공항 누수) ② 정답이 연결어만으로 된 이름('The The')이면 'the'를 떼지 않고 전부 대문자 일치 요구.
  이전 판은 step53/k_check_v2_0_superseded.py로 보존.
v2.2: 항목명 삭제에 단어 경계 추가(도시 'Indi' 삭제가 'India'를 'a'로 만들던 버그, 온도샘플 점검에서 발견). v2.1은 k_check_v2_1_superseded.py.
"""
import os
import re
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import common_v21 as cv  # noqa: E402  (화이트리스트·별칭·정규화는 그대로 재사용)

PARTICLES = {"de", "del", "della", "da", "di", "do", "dos", "das", "van", "von", "der", "den", "la", "le", "les", "du",
             "y", "e", "of", "the", "and", "n", "et", "al", "bin", "ibn", "el", "st",
             "a", "an", "as", "at", "by", "for", "from", "in", "into", "on", "or", "to", "with"}
HEDGE_GEO = re.compile(r"\b(several|multiple|a few|many|various|two|three)\s+(different\s+)?"
                       r"(places|cities|towns|villages|locations|rivers|creeks|streams|airports|airfields|municipalities)"
                       r"\s+(named|called|with the (same )?name|titled|by the name)", re.I)


# ---------------------------------------------------------------- 공통
def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))


def remove_ci(text, piece):
    """악센트를 제거한 text에서 piece(악센트 제거, 대소문자 무시, 공백 유연)를 공백으로 지운다.
    이후 판정은 모두 악센트 제거 텍스트 기준이므로 반환값도 악센트 제거본이다."""
    text = strip_accents(text)
    if not piece or not str(piece).strip():
        return text
    pat = r"(?<![A-Za-z0-9])" + re.escape(strip_accents(piece).strip()).replace(r"\ ", r"\s+") + r"(?![A-Za-z0-9])"
    return re.sub(pat, lambda m: " " * len(m.group(0)), text, flags=re.I)  # v2.2: 단어 경계(도시 'Indi'가 'India'를 지우던 버그)


# ---------------------------------------------------------------- 음악·영화
SPLIT = re.compile(r"\s+-\s+|[()\[\]]|\b(?:feat\.?|ft\.?|featuring|vs\.?|with|x)\s", re.I)


def pnorm_tokens(s):
    s = strip_accents(s).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).split()


QUOTED = re.compile(r"'([^'\n]{2,200})'|\"([^\"\n]{2,200})\"|‘([^’\n]{2,200})’|“([^”\n]{2,200})”")


ECHO_CUE = r"(?:song|track|single|tune|movie|film|title|titled|called|named|city|town|river|airport|place)\s+(?:of\s+)?(?:the\s+)?"  # 항목명 앞 신호어


def strip_echo(response, item):
    """질문 항목명 에코를 지운다. (1) 따옴표로 감싼 항목명 전체, (2) 따옴표 인용 중 항목명의 일부인 것, (3) 'song/movie/city/river/airport/
    called/named …' 바로 뒤에 따옴표 없이 오는 항목명. 항목명과 정답이 같은 경우(자기 이름을 제목으로 쓴 곡, 국가명과 같은
    도시)에 본문에서 정답을 말한 부분은 지우지 않기 위해 범위를 이렇게 한정한다. 반환값은 악센트 제거본."""
    out = strip_accents(str(response))
    it = strip_accents(str(item)).strip()
    if it:
        # 1) 따옴표 안에 항목명 전체가 인용된 경우를 먼저 지운다(항목명 안에 아포스트로피가 있어도 처리)
        qpat = r"""['"\u2018\u201c]\s*""" + re.escape(it).replace(r"\ ", r"\s+") + r"""\s*['"\u2019\u201d]"""
        out = re.sub(qpat, lambda m: " " * len(m.group(0)), out, flags=re.I)
    # 2) 따옴표 인용 중 항목명의 일부인 것
    item_norm = " " + " ".join(pnorm_tokens(item)) + " "
    for m in list(QUOTED.finditer(out)):
        q = next(g for g in m.groups() if g)
        qn = " ".join(pnorm_tokens(q))
        if qn and f" {qn} " in item_norm:
            out = out[:m.start()] + " " * (m.end() - m.start()) + out[m.end():]
    # 3) 'song/movie/city/called/named …' 바로 뒤에 따옴표 없이 오는 항목명
    if it:
        pat = r"(\b" + ECHO_CUE + r")(" + re.escape(it).replace(r"\ ", r"\s+") + r")(?![A-Za-z0-9])"
        out = re.sub(pat, lambda m: m.group(1) + " " * len(m.group(2)), out, flags=re.I)
    return out


def strip_echo_person(response, item, truth):
    return strip_echo(response, item)


def _contains_tokens(hay, needle):
    n = len(needle)
    return n > 0 and any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


def person_correct(response, truth, item):
    """정답 이름이 (에코 제거한) 응답에 이름 형태로 등장하면 True. 반환: (bool, 근거 문자열)"""
    text = strip_echo_person(str(response), item, truth)
    t_tokens = pnorm_tokens(truth)
    if not t_tokens:
        return False, "정답 비어 있음"
    if t_tokens[0] == "the" and len(t_tokens) > 1 and not all(t in PARTICLES for t in t_tokens[1:]):
        t_tokens = t_tokens[1:]  # 'The Beatles' → 'beatles'. 단 'The The'처럼 연결어만 남으면 떼지 않는다(v2.1)
    if all(t in PARTICLES for t in t_tokens):
        lower_ok = set()  # 연결어만으로 된 이름은 모든 단어가 원문에서 대문자여야 함(v2.1)
        words = [(m.group(0), m.start()) for m in re.finditer(r"[A-Za-z0-9]+", strip_accents(text))]
        hit = _scan_strict(words, t_tokens)
        return (True, f"정답 '{truth}'가 응답의 '{hit}'와 일치") if hit else (False, "정답 이름 형태 일치 없음")
    # 정답 원표기에서 각 토큰이 소문자로 시작하는지(소문자 허용 여부)
    raw_words = [w for w in re.split(r"[^A-Za-z0-9À-ɏ]+", strip_accents(str(truth))) if w]
    lower_ok = {pnorm_tokens(w)[0] for w in raw_words if pnorm_tokens(w) and not w[0].isupper()}
    # 원문 단어 목록(악센트 제거) + 정규화 토큰 매핑
    words = [(m.group(0), m.start()) for m in re.finditer(r"[A-Za-z0-9]+", strip_accents(text))]
    toks = [w.lower() for w, _ in words]
    n = len(t_tokens)
    variants = [t_tokens] + ([t_tokens[::-1]] if n == 2 else [])
    for tv in variants:
        hit = _scan(words, toks, tv, lower_ok)
        if hit:
            return True, f"정답 '{truth}'가 응답의 '{hit}'와 일치" + (" (성·이름 순서 바뀜)" if tv is not t_tokens else "")
    return False, "정답 이름 형태 일치 없음"


def _scan_strict(words, t_tokens):
    toks = [w.lower() for w, _ in words]
    n = len(t_tokens)
    for i in range(len(toks) - n + 1):
        if toks[i:i + n] == t_tokens and all(words[i + k][0][0].isupper() for k in range(n)):
            return " ".join(w for w, _ in words[i:i + n])
    return None


def _scan(words, toks, t_tokens, lower_ok):
    n = len(t_tokens)
    for i in range(len(toks) - n + 1):
        if toks[i:i + n] != t_tokens:
            continue
        ok = True
        for k in range(n):
            w = words[i + k][0]
            if w[0].isupper() or w[0].isdigit():
                continue
            if toks[i + k] in PARTICLES and 0 < k < n:
                continue
            if toks[i + k] in lower_ok:
                continue
            ok = False
            break
        if ok:
            return " ".join(w for w, _ in words[i:i + n])
    return None


# ---------------------------------------------------------------- 도시·강·공항
def extract_countries_v2(text):
    """common_v21.extract_countries와 같되, 각 표면형의 **모든** 등장 위치를 매칭·소거한다."""
    remaining = cv.normalize(text)
    excluded = cv._new_prefix_excluded_spans(text, remaining)
    found = {}
    for surface in cv.WHITELIST:
        ns = cv.normalize(surface)
        if not ns:
            continue
        for m in list(re.finditer(r"\b" + re.escape(ns) + r"\b", remaining)):
            if not any(s <= m.start() and m.end() <= e for s, e in excluded):
                canon = cv._ALIAS_TO_CANONICAL.get(ns, ns)
                found.setdefault(canon, m.start())
        remaining = re.sub(r"\b" + re.escape(ns) + r"\b", lambda m: " " * len(m.group(0)), remaining)
    return [c for c, _ in sorted(found.items(), key=lambda x: x[1])]


def geo_correct(response, truth, item, hedge_rule=True):
    text = strip_echo(response, item)
    # v2.1: 항목명이 정답 국가명과 다르면 항목명을 응답 전체에서 지운다(기존 echo_fix와 같은 방식). 따옴표 없이 주어 자리에
    # 반복된 항목명('Christmas Island International Airport is located in Australia.')의 국가명이 잡히는 누수 방지.
    # 항목명이 정답과 같은 경우(도시 'Kazakhstan')만 따옴표·신호어 범위로 한정한 위 처리를 그대로 쓴다.
    if cv.normalize(str(item)) != cv.normalize(str(truth)):
        text = remove_ci(text, str(item))
    countries = extract_countries_v2(text)
    canon = cv.canonicalize(str(truth))
    if hedge_rule and HEDGE_GEO.search(text) and len(countries) >= 2:
        return False, f"나열형 응답(같은 이름 장소 여러 곳)이면서 서로 다른 국가 {len(countries)}개 — 후보 {countries}"
    if canon in countries:
        return True, f"국가 후보 {countries}에 정답 '{canon}' 포함"
    return False, f"국가 후보 {countries}에 정답 없음"


def is_correct_v2(domain, response, truth, item, hedge_rule=True):
    if domain in ("music", "movie"):
        return person_correct(response, truth, item)
    return geo_correct(response, truth, item, hedge_rule)
