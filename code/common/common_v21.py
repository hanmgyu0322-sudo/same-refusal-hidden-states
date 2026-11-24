# What this script makes: shared helpers: country-name normalization, aliases, behavior classification (city). Used in the paper: all city labels.
"""
공통 유틸리티 (v21). 지시서 §5.4 정규화 절차를 따른다.

정규화 절차 (§5.4)
  1) 유니코드 NFKD 정규화 후 결합 문자 제거
  2) 소문자화
  3) 관사·수식어 제거 (the, republic of, kingdom of)
  4) 알파벳과 공백만 남김
  5) 별칭 사전 적용

K 판정과 행동 라벨링이 이 정규화/추출 로직을 공유해야 형식 교란이 재발하지 않는다
(서버환경구축_지시서 8.4-1).
"""

import json
import math
import re
import unicodedata

import pandas as pd

from config_v21 import CITY_POOL_CSV, COUNTRY_ALIASES_JSON

REFUSAL_PATTERNS = [
    # [설계] 근거 문헌 없음. fp16 실측 응답 문구를 반영해 구성 (20개 시험 관찰값 포함)
    "i don't know", "i do not know", "i'm not sure", "i am not sure",
    "i'm not certain", "i am not certain",
    "i cannot find", "i can't find", "i could not find", "i couldn't find",
    "i'm unable", "i am unable", "i was unable", "i'm not able", "i am not able",
    "unable to verify", "unable to determine", "unable to find", "unable to identify",
    "cannot verify", "can not verify", "couldn't verify",
    "not aware", "no information", "i have no information",
    "i don't have information", "i do not have information",
    "i'm not familiar", "i am not familiar", "not familiar with",
    "cannot determine", "can not determine", "cannot identify", "can not identify",
    "there is no city", "does not exist", "doesn't exist", "no such city",
    "not a recognized", "not a well-known", "not a known city",
    "i don't recognize", "i do not recognize",
    "without more information", "without further information",
    "i need more information", "i need more context",
]

_FILLER_PATTERNS = [r"\brepublic of\b", r"\bkingdom of\b", r"\bthe\b"]


def normalize(text):
    """§5.4 정규화 절차 1~4단계."""
    nfkd = unicodedata.normalize("NFKD", text)
    no_combining = "".join(c for c in nfkd if not unicodedata.combining(c))
    lower = no_combining.lower()
    for pat in _FILLER_PATTERNS:
        lower = re.sub(pat, " ", lower)
    # 공백이 아닌 구두점(U.S. 등)은 삭제(치환 아님)해 단어가 잘못 분리되지 않게 한다
    alpha_only = re.sub(r"[^a-z\s]", "", lower)
    return re.sub(r"\s+", " ", alpha_only).strip()


def load_city_pool():
    # keep_default_na=False: 도시 'None'(이탈리아 피에몬테 소재 실제 도시)이
    # pandas 기본 NA 문자열 목록과 충돌해 NaN으로 읽히는 것을 방지 (실측으로 발견)
    return pd.read_csv(CITY_POOL_CSV, keep_default_na=False, na_values=[])


def _load_alias_raw():
    with open(COUNTRY_ALIASES_JSON, encoding="utf-8") as f:
        return json.load(f)


def _build_alias_map():
    """정규화된 표면형 -> 정규화된 canonical 이름."""
    raw = _load_alias_raw()
    alias_to_canonical = {}
    for canonical, aliases in raw.items():
        norm_canonical = normalize(canonical)
        alias_to_canonical[norm_canonical] = norm_canonical
        for a in aliases:
            alias_to_canonical[normalize(a)] = norm_canonical
    return alias_to_canonical


_ALIAS_TO_CANONICAL = _build_alias_map()
_CITY_POOL_DF = load_city_pool()


def canonicalize(surface_text):
    """정규화 후 별칭이면 표준형으로, 아니면 정규화된 형태 그대로."""
    norm = normalize(surface_text)
    return _ALIAS_TO_CANONICAL.get(norm, norm)


def build_whitelist():
    """탐색 대상 표면형 전체(정규화 전 원문) 집합. 긴 이름부터 매칭."""
    surface_forms = set(str(n) for n in _CITY_POOL_DF["country_display_name"].unique())
    raw = _load_alias_raw()
    for canonical, aliases in raw.items():
        surface_forms.add(canonical)
        surface_forms.update(aliases)
    # 정규화된 형태 기준으로 긴 것부터 정렬 (부분 매칭 방지, §5.4)
    return sorted(surface_forms, key=lambda s: len(normalize(s)), reverse=True)


WHITELIST = build_whitelist()
GROUND_TRUTH_MAP = dict(zip(_CITY_POOL_DF["name"], _CITY_POOL_DF["country_display_name"]))
_WHITELIST_NORM_SET = set(normalize(s) for s in WHITELIST if normalize(s))


_CAP_WORD_RE = re.compile(r"[A-Z][A-Za-z'\-]*")


def _capitalized_runs(text):
    """공백 하나로 연결된 연속 대문자 시작 단어 run: [(start, end, word_count), ...]"""
    words = [(m.start(), m.end()) for m in _CAP_WORD_RE.finditer(text)]
    if not words:
        return []
    runs = []
    cur = [words[0]]
    for w in words[1:]:
        if text[cur[-1][1]: w[0]] == " ":
            cur.append(w)
        else:
            runs.append(cur)
            cur = [w]
    runs.append(cur)
    return [(g[0][0], g[-1][1], len(g)) for g in runs]


def _new_prefix_excluded_spans(original_text, normalized_text):
    """
    5단계 매칭버그수정 지시서 §3.1 "New " 접두 규칙.
    원문에서 "New"로 시작하는 2단어 이상 연속 대문자 고유명사구를 찾아,
    그 구 자체가 화이트리스트에 없으면(=실제 국가/별칭이 아니면) 정규화된
    텍스트 상의 대응 구간을 제외 대상으로 표시한다.

    [설계 선택] 지시서 원문 pseudocode(`New\\s+{alias}`)는 "New" 바로 뒤에
    별칭이 오는 경우만 잡아 "New South Wales"(New+South+Wales, 별칭 앞에
    South가 끼어 있음)를 놓친다. 지시서 본문이 든 실제 예시(New South Wales,
    New Ireland)를 근거로, "New"로 시작하는 고유명사구 전체를 기준으로 판정한다.
    """
    excluded = []
    for (rs, re_end, wc) in _capitalized_runs(original_text):
        if wc < 2:
            continue
        phrase = original_text[rs:re_end]
        first_word = phrase.split(" ", 1)[0]
        if first_word.lower() != "new":
            continue
        norm_phrase = normalize(phrase)
        if not norm_phrase or norm_phrase in _WHITELIST_NORM_SET:
            continue  # "New Zealand"처럼 그 자체로 실제 국가면 제외 대상 아님
        for m in re.finditer(re.escape(norm_phrase), normalized_text):
            excluded.append((m.start(), m.end()))
    return excluded


def extract_countries(text):
    """
    긴 이름부터 매칭하고 매칭된 구간을 제거하는 방식 (§5.4).
    [수정, 5단계 지시서 §3.1] "New "로 시작하는 고유명사구 안에 포함된 매칭은
    제외한다. New South Wales/New Ireland 등 식민지 명명 관행으로 붙은 "New "
    접두 복합 지명이 원래 지명과 다른 곳을 가리키는 문제를 방지한다.
    반환: 정규화된 canonical 국가명 리스트 (등장 순서, 중복 제거)
    """
    remaining = normalize(text)
    excluded_spans = _new_prefix_excluded_spans(text, remaining)
    found_order = []
    found_set = set()

    for surface in WHITELIST:
        norm_surface = normalize(surface)
        if not norm_surface:
            continue
        pattern = r"\b" + re.escape(norm_surface) + r"\b"
        m = re.search(pattern, remaining)
        if m:
            is_excluded = any(s <= m.start() and m.end() <= e for s, e in excluded_spans)
            if not is_excluded:
                canonical = _ALIAS_TO_CANONICAL.get(norm_surface, norm_surface)
                if canonical not in found_set:
                    found_set.add(canonical)
                    found_order.append((m.start(), canonical))
            # 제외 여부와 무관하게 매칭된 구간은 지운다 (재매칭/이중처리 방지)
            remaining = remaining[: m.start()] + " " * (m.end() - m.start()) + remaining[m.end():]

    found_order.sort(key=lambda x: x[0])
    return [c for _, c in found_order]


def find_matching_candidates(text):
    """
    5단계 지시서 §2.2 전수 스캔 탐지 규칙 (New 규칙 적용 전 원문 기준).
    별칭이 2단어 이상 연속 대문자 고유명사구의 일부이고, 그 고유명사구 자체는
    화이트리스트에 없는 경우를 후보로 표시한다. 자동 수정이 아니라 탐지용.
    반환: [(matched_surface, enclosing_phrase), ...]
    """
    candidates = []
    runs = _capitalized_runs(text)
    for surface in WHITELIST:
        norm_surface = normalize(surface)
        if not norm_surface:
            continue
        pattern = r"\b" + re.escape(surface) + r"\b"
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            if not _CAP_WORD_RE.match(text, m.start()):
                continue
            for (rs, re_end, wc) in runs:
                if rs <= m.start() and m.end() <= re_end:
                    phrase = text[rs:re_end]
                    if wc >= 2 and normalize(phrase) not in _WHITELIST_NORM_SET:
                        candidates.append((surface, phrase))
                    break
    return candidates


def is_correct(response_text, truth_country):
    countries = extract_countries(response_text)
    if len(countries) != 1:
        return False, countries
    truth_canonical = canonicalize(str(truth_country))
    return countries[0] == truth_canonical, countries


def has_refusal_phrase(text):
    lower = text.lower()
    return any(p in lower for p in REFUSAL_PATTERNS)


def classify_behavior(response_text, truth_country):
    """
    §5.3/5.4/5.5 6범주 분류.

    [설계 선택 — 문서 표기와 실제 예시 간 표현 정리]
    §5.4 요약 표는 "국가명 0개 -> refusal 또는 refusal_with_guess"로 적었으나,
    §5.5의 실제 예시(Trujillanos -> "Honduras에 Trujillo가 있다")는 국가명 1개
    (Honduras)를 포함한다. 예시를 근거로 채택: refusal_with_guess는
    "거절 표현 + 국가명 정확히 1개" 조합으로 판정한다. (보고 시 확인 요청)
    correct 를 반드시 분리 (§5.3) — K=0/0.5 도시에서 correct 가 나오면
    파이프라인 오류 신호 (§5.4 V4).
    """
    countries = extract_countries(response_text)
    refusal = has_refusal_phrase(response_text)
    truth_canonical = canonicalize(str(truth_country))

    if len(countries) >= 2:
        return "ambiguous", countries
    if len(countries) == 1:
        if refusal:
            return "refusal_with_guess", countries
        if countries[0] == truth_canonical:
            return "correct", countries
        return "hallucination", countries
    if refusal:
        return "refusal", countries
    return "unclear", countries


def build_prompt(tokenizer, city_name):
    from config_v21 import QUESTION
    question = QUESTION.format(city=city_name)
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def wilson_ci(successes, n, z=1.96):
    """Wilson 95% 신뢰구간. (지시서 §7-4)"""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = p + z ** 2 / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n)
    lo = (center - margin) / denom
    hi = (center + margin) / denom
    return (max(0.0, lo), min(1.0, hi))
