# What this script makes: reads a table from a markdown summary by section title. Used in the paper: Table 6, Tables S8-S9.
"""markdown 요약 파일에서 섹션 제목으로 표를 찾아 DataFrame으로 읽는다(값은 원문 문자열 그대로)."""
import re
import pandas as pd


def md_table(path, heading, nth=0, stop_heading_level=None):
    s = open(path, encoding="utf-8").read().splitlines()
    i = next(k for k, l in enumerate(s) if l.startswith("#") and heading in l)
    tabs, cur = [], []
    for l in s[i + 1:]:
        if l.startswith("#") and (stop_heading_level is None or len(l) - len(l.lstrip("#")) <= stop_heading_level):
            break
        if l.startswith("|"):
            cur.append(l)
        elif cur:
            tabs.append(cur); cur = []
    if cur: tabs.append(cur)
    t = tabs[nth]
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in t if not re.match(r"^\|\s*-", l)]
    return pd.DataFrame(rows[1:], columns=rows[0])
