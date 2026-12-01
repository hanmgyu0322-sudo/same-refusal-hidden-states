# What this script makes: final docx tables (step69 tables + footnote fixes and keep-with-next on table captions); values unchanged. Used in the paper: Tables 1-6, S1-S10 (typeset .docx, not distributed).
"""step69b 표: step69/build69.py를 그대로 불러 쓰고(출력 경로만 step69b로), 각주 세 곳과 캡션 단락 keepNext만 더한다. 수치·셀 텍스트는 step69와 같다.
 1. S1·S2·S4·S5 각주: 기준선별 ΔAUC 셀 셋째 줄 설명 문장 추가(셋째 줄 자체는 그대로)
 2. S9 각주 (a)(b, c): 인코딩 테스트의 두 과제를 'task'로 부르는 문장으로 교체
 3. Table 4 각주 n 문장: 'n (pos / neg), number of questions in JAAS(R) / JAAF(R).'
 4. 두 docx의 모든 표 캡션 단락(과 캡션·표 사이 빈 단락)에 w:keepNext → 캡션이 표와 다른 페이지로 떨어지지 않게
출력: step69b/out/tables_mdpi.docx, supplementary_tables.docx, step69b/tmp/keepnext.json. 사용: python3 step69b/build69b.py"""
import os, re, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
os.makedirs("step69b/out", exist_ok=True); os.makedirs("step69b/tmp", exist_ok=True)
SRC = open("step69/build69.py", encoding="utf-8").read().replace("step69/out", "step69b/out").replace("step69/tmp", "step69b/tmp")
THIRD = "Third line of each ΔAUC vs. baseline cell: verdict against that baseline (above / no difference / below)."
ADD = '''
# ---- step69b 각주
edit(FNA, "A9", "(a) An item passes if a question score is at least 0.75. (b, c) A question score counts only with at least 3 scorable responses; (c) shows City under the original rule and this rule.",
     "(a) A question passes if at least one encoding task has a task score of at least 0.75. (b, c) A task score counts only with at least 3 scorable responses; (c) shows City under the original rule and this rule.")
edit(FN, "table4", NSENT, "n (pos / neg), number of questions in JAAS(R) / JAAF(R).")
for _k in ["A1", "A2", "A4", "A5"]: edit(FNA, _k, USENT, USENT + " " + THIRD)
'''
anchor = 'for d, tag in [(FN, "FN"), (FNA, "FNA"), (CAP, "CAP"), (CAPA, "CAPA")]:'
assert SRC.count(anchor) == 1
SRC = SRC.replace(anchor, ADD + anchor)
NS = {"__name__": "__main__", "__file__": os.path.abspath("step69/build69.py"), "THIRD": THIRD}
exec(compile(SRC, "build69(step69b)", "exec"), NS)

# ---- keepNext: 표 캡션 단락 + 캡션과 표 사이 빈 단락
import docx  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
LOG = {}
for name in ["tables_mdpi", "supplementary_tables"]:
    p = f"step69b/out/{name}.docx"; d = docx.Document(p); body = d.element.body; rows = []
    for el in list(body):
        if el.tag != qn("w:p"): continue
        para = docx.text.paragraph.Paragraph(el, d._body)
        if not re.match(r"^Table S?\d+\.", para.text): continue
        para.paragraph_format.keep_with_next = True
        nxt = el.getnext(); blanks = 0
        while nxt is not None and nxt.tag == qn("w:p") and not "".join(t.text or "" for t in nxt.iter(qn("w:t"))).strip():
            docx.text.paragraph.Paragraph(nxt, d._body).paragraph_format.keep_with_next = True; blanks += 1; nxt = nxt.getnext()
        rows.append({"caption": para.text[:60], "style": para.style.name, "next_is_table": bool(nxt is not None and nxt.tag == qn("w:tbl")), "blank_paragraphs_between": blanks})
    d.save(p)
    d = docx.Document(p)   # 다시 열어 상태 확인
    LOG[name] = [{**r, "keepNext": bool(q.paragraph_format.keep_with_next)} for r, q in zip(rows, [q for q in d.paragraphs if re.match(r"^Table S?\d+\.", q.text)])]
json.dump(LOG, open("step69b/tmp/keepnext.json", "w"), ensure_ascii=False, indent=1)
for k, v in LOG.items(): print(k, len(v), "captions; keepNext on:", sum(x["keepNext"] for x in v), "; next is table:", sum(x["next_is_table"] for x in v), "; blanks between:", sum(x["blank_paragraphs_between"] for x in v))
