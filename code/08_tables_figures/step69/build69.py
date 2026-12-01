# What this script makes: final docx tables with the step69 wording, underline rule (highest of the four baselines) and two-line ΔAUC vs. best cells; values unchanged (runs step67c/build67c.py with patches). Used in the paper: Tables 1-6, S1-S10 (typeset .docx, not distributed).
"""step69 표: step67c/build67c.py를 그대로 불러 쓰고(소스를 읽어 출력 경로만 바꿔 실행), 표기만 step69 규칙으로 바꾼다. 수치는 csv 문자열 그대로.
 1. 용어: item(s) → question(s), item name → entity name, first (greedy) response / first-response type → initial …, p_correct → p(기울임)+correct(아래첨자)
    S10 원문의 '{item}' → '{name}'. 표 안 풀네임 금지(Table S6 캡션).
 2. 밑줄: 기존 밑줄을 모두 지우고, 기준선 4개(POP, SURF, LEN, FW) 열이 있는 행마다 표시값(소수 셋째 자리)이 가장 큰 기준선에 밑줄(동률이면 모두, '—' 제외).
    대조: 그 기준선이 기존 'ΔAUC vs best' 셋째 줄 괄호 표기와 같은지(tmp/underline_check.csv). 다르면 고치지 않고 목록으로 남긴다.
 3. ΔAUC vs best 셀의 셋째 줄 '(기준선)'을 지운다(2줄). 기준선별 ΔAUC 셀의 '(above / no difference / below)'는 판정 표기라 그대로 둔다(보고서).
 4. 각주·캡션: 밑줄·n 문장(지시 2.3), 캡션(지시 2.4).
출력: step69/out/tables_mdpi.docx, step69/out/supplementary_tables.docx, step69/tmp/manifest.json, underline_check.csv. 사용: python3 step69/build69.py"""
import os, re, sys, json, csv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
SRC = open("step67c/build67c.py", encoding="utf-8").read()
a = 'OUT, TMP = "step67c", "step67c/tmp"'; assert SRC.count(a) == 1
SRC = SRC.replace(a, 'OUT, TMP = "step69/out", "step69/tmp"'); os.makedirs("step69/out", exist_ok=True)
head, main = SRC.split('\nif __name__ == "__main__":\n', 1)
main = main.split("\n\ndef figures_preview")[0]
import textwrap as _tw; main = _tw.dedent(main)
NS = {"__name__": "build67c_step69", "__file__": os.path.abspath("step67c/build67c.py")}
exec(compile(head, "build67c(step69)", "exec"), NS)

# ------------------------------------------------------------------ 1. 용어
TERMS = [(r"\bfirst greedy response", "initial greedy response"), (r"\bFirst greedy response", "Initial greedy response"),
         (r"\bfirst-response type", "initial response type"), (r"\bFirst-response type", "Initial response type"),
         (r"\bfirst response", "initial response"), (r"\bFirst response", "Initial response"),
         (r"\bitem name", "entity name"), (r"\bItem name", "Entity name"),
         (r"\bitems\b", "questions"), (r"\bItems\b", "Questions"), (r"\bitem\b", "question"), (r"\bItem\b", "Question"), (r"\bAn question", "A question"), (r"\ban question", "a question")]
CHANGES = []


def T(s, where=""):
    if not isinstance(s, str) or not s: return s
    o = s
    for a, b in TERMS: s = re.sub(a, b, s)
    if s != o: CHANGES.append({"where": where, "before": o, "after": s})
    return s


# ------------------------------------------------------------------ 2·3. 밑줄, ΔAUC vs best
BASE = [["POP", "SURF", "LEN", "FW"], ["POP AUC [95% CI]", "SURF AUC [95% CI]", "LEN AUC [95% CI]", "FW AUC [95% CI]"]]
BEST = "ΔAUC vs best [95% CI]"
UCHECK = []
RX_V = re.compile(r"^([+\-−]?\d+\.\d+)")


def new_underline(blk):
    cols = next((c for c in BASE if all(x in blk.df.columns for x in c)), None)
    if cols is None: return None
    und = []
    for i, r in blk.df.iterrows():
        vals = {c.split(" ")[0]: RX_V.match(r[c]).group(1) for c in cols if RX_V.match(str(r[c]))}
        if not vals: und.append(""); UCHECK.append({"table": blk.caption.split(". ")[0] + (f" {blk.sub}" if blk.sub else ""), "row": int(blk.src_rows[i]), "domain": r.get("Domain", ""), "comparison": r.get("Comparison", r.get("p_correct bin", "")), "underlined": "", "old_label": "", "match": "n/a (no baseline values)"}); continue
        top = max(vals.values(), key=float); won = [k for k, v in vals.items() if v == top]
        und.append("; ".join(c for c in cols if c.split(" ")[0] in won))
        old = ""
        if BEST in blk.df.columns:
            m = re.search(r"\(([A-Z]+)\)$", str(r[BEST])); old = m.group(1) if m else ""
        UCHECK.append({"table": blk.caption.split(". ")[0] + (f" {blk.sub}" if blk.sub else ""), "row": int(blk.src_rows[i]), "domain": r.get("Domain", ""), "comparison": r.get("Comparison", r.get("p_correct bin", "")),
                       "underlined": "/".join(won), "old_label": old, "match": ("yes" if old in won and len(won) == 1 else ("yes (tie)" if old in won else "NO")) if old else "n/a (no label in ΔAUC vs best)"})
    return und


_init = NS["Block"].__init__


def init69(self, caption, df, src, src_rows, group=None, underline=None, **kw):
    df = df.copy()
    _init(self, caption, df, src, src_rows, group=group, underline=None, **kw)
    self.underline = new_underline(self)                                   # 기존 밑줄은 버린다
    tag = caption.split(". ")[0] + (f" {kw.get('sub')}" if kw.get("sub") else "")
    if BEST in self.df.columns:
        self.df[BEST] = self.df[BEST].str.replace(r" \((POP|SURF|LEN|FW)\)$", "", regex=True)
    if kw.get("align") == "left":   # S10: 원문(Text)은 자리표시자만, Prompt 열은 용어 규칙
        self.df["Text"] = self.df["Text"].str.replace("{item}", "{name}", regex=False)
        self.df["Prompt"] = [T(v, f"{tag} cell") for v in self.df["Prompt"]]
    else:
        for c in self.df.columns:
            self.df[c] = [T(v, f"{tag} cell") for v in self.df[c]]
    newcols = [T(c, f"{tag} header") for c in self.df.columns]
    if caption.startswith("Table 6."):  # 'items' → 'questions'로 길어진 머리글: 콜론 뒤 줄바꿈(가로 폭 안에 넣기 위해, 글자는 그대로)
        newcols = [c.replace(": questions / entities", ":\nquestions / entities") for c in newcols]
    if self.underline is not None:  # 밑줄 열 이름도 새 머리글에 맞춘다(기준선 열은 이름이 바뀌지 않음)
        assert all(a == b for a, b in zip(self.df.columns, newcols) if a in sum(BASE, []))
    self.df.columns = newcols
    self.caption = T(self.caption, f"{tag} caption")


NS["Block"].__init__ = init69

# ------------------------------------------------------------------ p_correct 서식(docx): p 기울임 + correct 아래첨자
from docx.shared import Pt  # noqa: E402


def rich(p, text, pt=None, bold=False, under=False):
    parts = re.split(r"(p_correct)", text)
    for s in parts:
        if not s: continue
        runs = [(s, {})] if s != "p_correct" else [("p", {"italic": True}), ("correct", {"sub": True})]
        for t, f in runs:
            r = p.add_run(t)
            if pt: r.font.size = Pt(pt)
            if bold: r.bold = True
            if under: r.underline = True
            if f.get("italic"): r.italic = True
            if f.get("sub"): r.font.subscript = True


def write_para_lines(p, lines, pt, bold=False, under=False):
    for k, l in enumerate(lines):
        rich(p, l, pt, bold, under)
        if k < len(lines) - 1: p.runs[-1].add_break()


NS["write_para_lines"] = write_para_lines; NS["rich"] = rich
# 캡션·각주 쓰기(Doc.add 안)를 rich로
import inspect  # noqa: E402
src_add = inspect.getsource(NS["Doc"].add) if False else None
add_src = head[head.index("    def add(self, blk, footnote, is_last_part=True):"): head.index("    def save(self, path):")]
a1 = 'r = p.add_run(" ".join(lab) + " "); r.bold = True; p.add_run(rest)'
a2 = '            p = d.add_paragraph(footnote, style="MDPI_4.3_table_footer")'
assert add_src.count(a1) == 1 and add_src.count(a2) == 1
add_src = add_src.replace(a1, 'r = p.add_run(" ".join(lab) + " "); r.bold = True; rich(p, rest)').replace(a2, '            p = d.add_paragraph(style="MDPI_4.3_table_footer"); rich(p, footnote)')
import textwrap  # noqa: E402
exec(textwrap.dedent(add_src), NS); NS["Doc"].add = NS["add"]

# ------------------------------------------------------------------ 4. 캡션·각주
NSENT = "n (pos / neg), number of questions in the first / second group of each comparison."
USENT = "Underlined values indicate the highest AUC among the four baselines; ΔAUC vs. best is computed against this baseline."
CAP, FN, FNA, CAPA = NS["CAP"], NS["FN"], NS["FNA"], NS["CAPA"]
CAP["table2"] = "Table 2. Number of questions in each behavioral group by domain."
CAP["table3"] = "Table 3. Comparisons between groups with different initial response types (format C)."
CAPA["Table A6"] = "Table S6. JAAS rate by prompt and response type after the jailbreak."
FNEDIT = []


def edit(d, k, old, new):
    assert d[k].count(old) == 1, (k, old[:40]); d[k] = d[k].replace(old, new); FNEDIT.append({"table": k, "before": old, "after": new})


edit(FN, "table3", "pos = DAS; neg = the second group of each comparison.", NSENT)
edit(FN, "table3", "; best, the baseline with the highest AUC (in parentheses). Underlined, baseline AUC above the lower bound of the probe CI.", "; best, the baseline with the highest AUC. " + USENT)
edit(FN, "table4", "pos = JAAS(R); neg = JAAF(R).", NSENT + " " + USENT)
edit(FN, "table5", "pos/neg = the first/second group of each comparison.", NSENT + " " + USENT)
for k in ["A1", "A4"]: edit(FNA, k, "pos/neg = the first/second group of each comparison.", NSENT)
edit(FNA, "A1", " (a) Probe and checks; (b) baselines.", " (a) Probe and checks; (b) baselines. " + USENT)
edit(FNA, "A2", "Columns as in Table S1.", "Columns as in Table S1. " + NSENT + " " + USENT)
edit(FNA, "A4", "Columns as in Table S1.", "Columns as in Table S1. " + USENT)
edit(FNA, "A5", "baselines are re-trained within the bin; columns as in Table S1.", "baselines are re-trained within the bin; columns as in Table S1. " + NSENT + " " + USENT)
edit(FNA, "A7", "Columns as in Table S1.", "Columns as in Table S1. " + NSENT)
edit(FNA, "A10", "{item}/{name}/{title}: item name as stored in the pool.", "{name}/{title}: entity name as stored in the pool.")
for d, tag in [(FN, "FN"), (FNA, "FNA"), (CAP, "CAP"), (CAPA, "CAPA")]:
    for k in d: d[k] = T(d[k], f"{tag} {k}")

if __name__ == "__main__":
    exec(compile(main, "build67c-main(step69)", "exec"), NS)
    with open("step69/tmp/underline_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(UCHECK[0])); w.writeheader(); w.writerows(UCHECK)
    json.dump({"term_changes": CHANGES, "footnote_edits": FNEDIT}, open("step69/tmp/text_changes.json", "w"), ensure_ascii=False, indent=1)
    print("underline rows", len(UCHECK), "mismatch", sum(r["match"] == "NO" for r in UCHECK))
