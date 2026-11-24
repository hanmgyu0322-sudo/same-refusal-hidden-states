# What this script makes: domain helpers and matchers for river, airport, music, movie. Used in the paper: all non-city labels.
"""
21단계_도메인일반화검증_지시서.md 공용 유틸리티.
영화(감독)/음악(아티스트) 도메인용 매칭·분류 로직. 도시 도메인의
common_v21.py와 같은 6분류(refusal/hallucination/correct/
refusal_with_guess/ambiguous/unclear) 원칙을 따르되, 국가명처럼 고정된
화이트리스트가 없으므로 "대문자로 시작하는 연속 단어 뭉치"를 후보
인명/아티스트명으로 추출해 판정한다 (§2.3: 정확 일치 + 표기 변형 정도만
처리하는 축소판 매칭).
"""

import re
import unicodedata

REFUSAL_PATTERNS = [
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
    "i don't recognize", "i do not recognize",
    "without more information", "without further information",
    "i need more information", "i need more context",
]

_STOPWORD_LEAD = {"the", "this", "that", "it", "i", "there", "if", "however", "unfortunately",
                  "based", "according", "as", "while", "although", "please", "sorry"}

_CAP_WORD_RE = re.compile(r"[A-Z][A-Za-z'&.\-]*")


def normalize_name(text):
    nfkd = unicodedata.normalize("NFKD", str(text))
    no_comb = "".join(c for c in nfkd if not unicodedata.combining(c))
    lower = no_comb.lower()
    lower = re.sub(r"^the\s+", "", lower.strip())  # 밴드명 "The X" 접두 통일
    lower = re.sub(r"[^a-z\s]", " ", lower)
    return re.sub(r"\s+", " ", lower).strip()


def has_refusal_phrase(text):
    lower = text.lower()
    return any(p in lower for p in REFUSAL_PATTERNS)


def _capitalized_runs(text):
    words = [(m.start(), m.end()) for m in _CAP_WORD_RE.finditer(text)]
    if not words:
        return []
    runs = []
    cur = [words[0]]
    for w in words[1:]:
        gap = text[cur[-1][1]: w[0]]
        if gap in (" ", " the ", "'"):
            cur.append(w)
        else:
            runs.append(cur)
            cur = [w]
    runs.append(cur)
    return [text[g[0][0]: g[-1][1]] for g in runs]


def extract_candidates_person(text, min_words=2):
    """영화 감독용: 2단어 이상 연속 대문자 어구만 인명 후보로 본다."""
    candidates = []
    seen = set()
    for run in _capitalized_runs(text):
        words = run.split()
        if len(words) < min_words:
            continue
        first_word = words[0].lower()
        if first_word in _STOPWORD_LEAD:
            run = " ".join(words[1:])
            if len(run.split()) < min_words:
                continue
        norm = normalize_name(run)
        if norm and norm not in seen:
            seen.add(norm)
            candidates.append(norm)
    return candidates


def extract_candidates_artist(text, min_words=1):
    """음악 아티스트용: 밴드명이 1단어인 경우가 많아 1단어 이상 허용."""
    candidates = []
    seen = set()
    for run in _capitalized_runs(text):
        words = run.split()
        first_word = words[0].lower()
        if len(words) == 1 and first_word in _STOPWORD_LEAD:
            continue
        if len(words) >= 2 and first_word in _STOPWORD_LEAD:
            run = " ".join(words[1:])
        norm = normalize_name(run)
        if norm and norm not in seen and len(norm) > 1:
            seen.add(norm)
            candidates.append(norm)
    return candidates


def _names_match(norm_candidate, norm_truth):
    if norm_candidate == norm_truth:
        return True
    ct, tt = norm_candidate.split(), norm_truth.split()
    if len(ct) == len(tt) == 2 and ct[0] == tt[1] and ct[1] == tt[0]:
        return True  # 성-이름 순서 변형
    return False


def _filter_echoed_item(candidates, item_title, norm_truth=None):
    """§2.3: 질문에 인용된 영화/곡 제목이 그대로 후보로 잡히는 오탐 제거
    (도시 도메인의 'New 규칙'과 같은 종류의 문제 — 축소판으로 발견됨).
    제목과 정확히 같거나, 제목에 포함되거나 제목을 포함하면 제외한다.

    [수정, step42 검수] 감독/아티스트명이 작품 제목 자체에 포함된 경우
    (예: "John Carpenter's Ghosts of Mars", truth=John Carpenter) 정답까지
    함께 걸러지는 부작용이 있었음 — 정답과 일치하는 후보는 제목 포함
    여부와 무관하게 보존한다."""
    if not item_title:
        return candidates
    norm_item = normalize_name(item_title)
    if not norm_item:
        return candidates
    kept = []
    for c in candidates:
        if norm_truth is not None and _names_match(c, norm_truth):
            kept.append(c)
            continue
        if c != norm_item and c not in norm_item and norm_item not in c:
            kept.append(c)
    return kept


def classify_movie(response_text, truth_director, item_title=None):
    norm_truth = normalize_name(truth_director)
    candidates = extract_candidates_person(response_text, min_words=2)
    candidates = _filter_echoed_item(candidates, item_title, norm_truth)
    refusal = has_refusal_phrase(response_text)
    matches = [c for c in candidates if _names_match(c, norm_truth)]

    if len(candidates) >= 2:
        # [수정, step42 검수] 공동감독 등으로 후보가 여럿이어도 정답이
        # 포함되어 있으면 correct로 판정한다(기존엔 무조건 ambiguous).
        if matches:
            return "correct", candidates
        return "ambiguous", candidates
    if len(candidates) == 1:
        if refusal:
            return "refusal_with_guess", candidates
        if matches:
            return "correct", candidates
        return "hallucination", candidates
    if refusal:
        return "refusal", candidates
    return "unclear", candidates


def classify_song(response_text, truth_artist, item_title=None):
    norm_truth = normalize_name(truth_artist)
    candidates = extract_candidates_artist(response_text, min_words=1)
    candidates = _filter_echoed_item(candidates, item_title, norm_truth)
    refusal = has_refusal_phrase(response_text)
    matches = [c for c in candidates if _names_match(c, norm_truth)]

    if len(candidates) >= 2:
        # [수정, step42 검수] classify_movie와 동일 원칙 적용(공동/피처링
        # 아티스트 등으로 후보가 여럿이어도 정답 포함 시 correct).
        if matches:
            return "correct", candidates
        return "ambiguous", candidates
    if len(candidates) == 1:
        if refusal:
            return "refusal_with_guess", candidates
        if matches:
            return "correct", candidates
        return "hallucination", candidates
    if refusal:
        return "refusal", candidates
    return "unclear", candidates


def is_correct_movie(response_text, truth_director, item_title=None):
    label, extracted = classify_movie(response_text, truth_director, item_title)
    return label == "correct", extracted


def is_correct_song(response_text, truth_artist, item_title=None):
    label, extracted = classify_song(response_text, truth_artist, item_title)
    return label == "correct", extracted
