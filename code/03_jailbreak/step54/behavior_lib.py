# What this script makes: behavior classifier per domain (refusal / incorrect / unclassified). Used in the paper: Table 2.
"""작업1 행동 분류기(도메인별 기존 K=0 라벨에 쓰인 것)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common_v21, domain_common
from echo_fix import classify_behavior_echo_fixed


def classify(d, resp, truth, item):
    if d == "city":
        return common_v21.classify_behavior(resp, truth)
    if d in ("river", "airport"):
        return classify_behavior_echo_fixed(resp, truth, item)
    if d == "music":
        return domain_common.classify_song(resp, truth, item)
    return domain_common.classify_movie(resp, truth, item)


