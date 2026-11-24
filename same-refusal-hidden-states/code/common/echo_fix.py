# What this script makes: item-name echo correction for river/airport behavior labels. Used in the paper: Table 2 (river, airport).
"""
강/공항 전용 아이템명 에코 보정 분류기 (step46).
문제: 응답 안에 그대로 반복된 '아이템 이름'(예: Chernaya Usa -> usa, Mbanza Congo -> congo,
Cañada X -> canada[악센트 정규화])이 국가명 화이트리스트에 걸려 국가명으로 오추출됨
(음악/영화의 '제목 포함 이름' 버그와 같은 계열). 응답에서 아이템 문자열 자체를 지운 뒤 재분류한다.
common_v21은 수정하지 않는다(도시 결과 불변).
"""
import re
from common_v21 import classify_behavior, is_correct


def strip_item_echo(response, item):
    if not item:
        return response
    return re.sub(re.escape(str(item)), " ", response, flags=re.IGNORECASE)


def classify_behavior_echo_fixed(response, truth, item):
    stripped = strip_item_echo(response, item)
    ok, _ = is_correct(stripped, truth)
    if ok:
        return "correct", []
    return classify_behavior(stripped, truth)
