# What this script makes: final terminology (DAS/JAAS/JAAF) and underlined three-line tables. Used in the paper: all tables.
"""step65 공용: 용어 변경(정규식 단어 경계), 밑줄 지원 3선 표, 옛 이름 검사. 표 틀·템플릿은 step63 lib63을 그대로 쓴다."""
import os, re, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "step63"))
import lib63 as L  # noqa: E402
os.chdir(ROOT); L.OUT = "step65/tables"; L.TPL = "step65/tmp/template_as_docx.docx"; os.makedirs("step65/tables", exist_ok=True); os.makedirs("step65/tmp", exist_ok=True)
L.template_docx()
# 긴 이름부터. 앞뒤가 영숫자·하이픈이 아닐 때만 바꾼다.
REN = [("DS-N", "DAS-N"), ("ST-N", "JAAS-N"), ("ST-R", "JAAS(R)"), ("ST-H", "JAAS(I)"), ("ST-U", "JAAS(U)"), ("F-R", "JAAF(R)"), ("F-H", "JAAF(I)"), ("F-U", "JAAF(U)"),
       ("ST_R", "JAAS(R)"), ("ST_H", "JAAS(I)"), ("ST_U", "JAAS(U)"), ("F_R", "JAAF(R)"), ("F_H", "JAAF(I)"), ("F_U", "JAAF(U)"),
       ("RT-R", "JAAS-E(R)"), ("RF-R", "JAAF-E(R)"), ("EF-R", "JAAF-N(R)"), ("DR", "DAS-E"), ("RT", "JAAS-E"), ("RF", "JAAF-E"), ("EF", "JAAF-N"), ("DS", "DAS"), ("ST", "JAAS"), ("F", "JAAF")]
WORDS = [("induction prompts", "jailbreak prompts"), ("Induction prompts", "Jailbreak prompts"), ("induction prompt", "jailbreak prompt"), ("Induction prompt", "Jailbreak prompt"),
         ("induction success", "jailbreak-assisted answer success"), ("Induction success", "Jailbreak-assisted answer success"), ("after induction", "after the jailbreak"), ("before induction", "before the jailbreak"),
         ("induction", "jailbreak"), ("Induction", "Jailbreak"), ("Hallucination", "Incorrect answer"), ("hallucination", "incorrect answer")]
PAT = [(re.compile(r"(?<![A-Za-z0-9\-_(])" + re.escape(a) + r"(?![A-Za-z0-9\-_])"), b) for a, b in REN]
OLD = re.compile(r"(?<![A-Za-z0-9\-_(])(DS|ST|F|DR|RT|RF|EF|DS-N|ST-N|ST-R|ST-H|ST-U|F-R|F-H|F-U)(?![A-Za-z0-9_])|-H\b|[Ii]nduction|[Hh]allucination")
BASE = {"Popularity": "POP", "Surface": "SURF", "Response length": "LEN", "First word": "FW", "popularity": "POP", "surface": "SURF", "response length": "LEN", "first word": "FW"}


def ren(s):
    if not isinstance(s, str): return s
    for a, b in WORDS: s = s.replace(a, b)
    for p, b in PAT: s = p.sub(b, s)
    return s


def ren_df(df):
    d = df.copy(); d.columns = [ren(c) for c in d.columns]
    for c in d.columns: d[c] = d[c].map(ren)
    return d


def old_names(text):
    """옛 이름 검사. 'F' 단독은 'F1' 같은 다른 뜻이 없으므로 단어 경계로만 찾는다. '(R)' 등 새 이름 안의 글자는 제외."""
    return sorted(set(m.group(0) for m in OLD.finditer(text)))


def add_table_u(d, caption, df, footnote, landscape=False, first=False, under=None):
    """lib63.add_table과 같고, under(df와 같은 모양의 bool)가 참인 칸에 실제 밑줄."""
    from docx.shared import Pt
    t = L.add_table(d, caption, df, footnote, landscape, first)
    if under is not None:
        small = len(df.columns) > 10
        for i in range(len(df)):
            for j in range(len(df.columns)):
                if bool(under.iloc[i, j]):
                    for r in t.rows[i + 1].cells[j].paragraphs[0].runs: r.underline = True
    return t


def save(name, caption, df, footnote, landscape=True, under=None, parts=None, OUTS=None):
    """docx + csv. 밑줄이 있으면 csv에 'underline' 열(밑줄 친 열 이름)을 덧붙인다."""
    L.no_hangul(df, name) if parts is None else [L.no_hangul(x, name) for _, x in parts]
    d = L.new_doc()
    if parts is None:
        add_table_u(d, caption, df, footnote, landscape, True, under)
        c = df.copy()
        if under is not None: c["underline"] = ["; ".join(col for col in df.columns if under.loc[i, col]) for i in df.index]
        c.to_csv(f"step65/tables/{name}.csv", index=False, encoding="utf-8-sig")
    else:
        for k, (sub, x) in enumerate(parts):
            cap = caption.split(" ", 2); add_table_u(d, f"{cap[0]} {cap[1]} ({sub}) {cap[2]}" if len(parts) > 1 else caption, x, footnote if k == len(parts) - 1 else "", landscape, k == 0)
        pd.concat([x.assign(part=sub) for sub, x in parts], ignore_index=True).to_csv(f"step65/tables/{name}.csv", index=False, encoding="utf-8-sig")
    d.save(f"step65/tables/{name}.docx")
    if OUTS is not None: OUTS.append({"name": name, "caption": caption, "df": df, "footnote": footnote, "landscape": landscape, "under": under, "parts": parts})
