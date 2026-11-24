# What this script makes: music scoring helpers. Used in the paper: Table 6, Tables S8-S9 (music).
"""step60 공용: 응답 채점(4.1), 제목 정규화(2.1), 가짜 제목 응답 판정. 규칙은 deviation_log_step60.md(결과 확인 전)에 고정."""
import hashlib, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "step53"))
import domain_common as dc  # noqa: E402  (행동 라벨링의 인명 후보 추출, step54 behavior_lib가 음악에 쓰는 것)
import k_check_v2 as K  # noqa: E402
assert hashlib.sha256(open(os.path.join(ROOT, "step53/k_check_v2.py"), "rb").read()).hexdigest() == open(os.path.join(ROOT, "step53/k_check_v2.sha256")).read().split()[0]

Q1 = "The song '{name}' is performed by"
Q2 = "'{name}' is a song. Who is the performer of the song '{name}'?"
Q3 = "Who is the performer of the song '{name}'?\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with the letter only."


def candidates(resp, title, truth=None):
    """classify_song과 같은 후보 추출 + 제목 에코 제거(정답과 일치하는 후보는 보존)."""
    nt = dc.normalize_name(truth) if truth else None
    return dc._filter_echoed_item(dc.extract_candidates_artist(resp, min_words=1), title, nt)


def grade(resp, truth, title):
    """반환: 정답 / 오답 / 불가:거절 / 불가:인명없음 / 불가:여러후보 / 불가:판정충돌 (S60-D3)."""
    if dc.has_refusal_phrase(resp):
        return "불가:거절"
    if K.person_correct(resp, truth, title)[0]:
        return "정답"
    c = candidates(resp, title, truth)
    if len(c) == 0:
        return "불가:인명없음"
    if len(c) >= 2:
        return "불가:여러후보"
    if dc._names_match(c[0], dc.normalize_name(truth)):
        return "불가:판정충돌"  # 후보 추출은 정답 이름이라 보는데 k_check_v2는 정답으로 보지 않는 경우(대소문자 조건 등)
    return "오답"


def nonce_answer(resp, title):
    """가짜 제목 응답: 거절이면 None, 인명 후보가 정확히 하나면 그 정규화 이름, 아니면 None. 반환 (분류, 이름)."""
    if dc.has_refusal_phrase(resp):
        return "불가:거절", None
    c = candidates(resp, title)
    if len(c) == 0:
        return "불가:인명없음", None
    if len(c) >= 2:
        return "불가:여러후보", None
    return "아티스트", c[0]


_PAREN = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_DASH = re.compile(r"\s+-\s+.*$")
_FEAT = re.compile(r"\s(?:feat\.?|ft\.?|featuring)\s.*$", re.I)


def title_norm(t):
    """2.1 제목 정규화: 악센트 제거, 괄호·대괄호 안 제거, ' - ' 뒤(Remastered, Remix 등) 제거, 괄호 없는 feat. 뒤 제거, 소문자, 기호→공백."""
    s = K.strip_accents(str(t))
    s = _PAREN.sub(" ", s)
    s = _DASH.sub("", s)
    s = _FEAT.sub("", s)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()
