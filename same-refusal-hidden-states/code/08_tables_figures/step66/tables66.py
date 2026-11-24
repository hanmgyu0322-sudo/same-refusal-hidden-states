# What this script makes: final Table 6 and Table S8 (no encoding subtypes). Used in the paper: Table 6, Table S8.
"""step66 표: step65 표 6·A8의 글자만 바꾸고(값 그대로), A8의 재분류 소표 5개를 지운다. main_tables.docx는 표 1~6.
docx는 step65 파일을 복사해 run 서식을 유지한 채 글자만 바꾼다. 사용: python3 step66/tables66.py"""
import os, sys, copy, pickle, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ["step63", "step64", "step65"]: sys.path.insert(0, os.path.join(ROOT, p))
os.chdir(ROOT)
import pandas as pd, docx  # noqa: E402
import lib63 as L  # noqa: E402
import lib65 as X  # noqa: E402  (lib65 import가 L.OUT을 step65/tables로 바꾸므로 아래에서 쓰지 않는다)

OUT = "step66/tables"; os.makedirs(OUT, exist_ok=True)

COL6 = {"Reference for JAAF-E − control": "Control reference", "DAS-E in DAS": "Pass rate: DAS", "JAAS-E in JAAS": "Pass rate: JAAS",
        "JAAF-E in JAAF (all)": "Pass rate: JAAF (all)", "JAAF-E in JAAF(R)": "Pass rate: JAAF(R)", "JAAF-E − control [95% CI]": "JAAF pass rate − control [95% CI]",
        "JAAS-E(R) items / entities": "JAAS(R) passed: items / entities", "JAAF-E(R) items / entities": "JAAF(R) passed: items / entities",
        "JAAF-N(R) items / entities": "JAAF(R) not passed: items / entities"}
CAP6_OLD = "Table 6. Post hoc encoding test: composition of each group in the main-analysis group."
CAP6 = "Table 6. Post hoc encoding test: pass rate of each group in the main-analysis set."
FN6 = [("All values for the main-analysis group", "All values for the main-analysis set"),
       ("undeterminable items excluded from the rates", "undeterminable items excluded from the pass rates"),
       ("an item is encoded if", "an item passes the encoding test if"),
       (" -E, encoded; -N, not encoded.", ""),
       ("Reference for JAAF-E − control", "Control reference"),
       ("JAAF-E − control = JAAF-E rate (all origins, undeterminable included in the denominator)", "JAAF pass rate − control = JAAF pass rate (all origins, undeterminable included in the denominator)"),
       ("(R) items / entities: refusal-origin items", "(R) passed / not passed: refusal-origin items")]
COLA8 = {"Encoded": "Passed", "Not encoded": "Not passed"}
FNA8 = [("Encoded / Not encoded / Undeterminable by the original rule", "Passed / Not passed / Undeterminable by the encoding rule"), (" -E, encoded; -N, not encoded.", "")]


def sub_text(s, reps):
    for a, b in reps:
        assert a in s, a; s = s.replace(a, b)
    return s


def set_par_text(p, new):
    """첫 글자 run에 새 글자를 넣고 나머지 글자 run은 비운다(서식 유지)."""
    runs = [r for r in p.runs if r.text]
    runs[0].text = new
    for r in runs[1:]: r.text = ""


def fix_par(p, reps, exact=None):
    t = p.text
    if exact is not None:
        if t in exact: set_par_text(p, exact[t]); return 1
        return 0
    n = sub_text(t, reps) if reps else t
    if n != t: set_par_text(p, n); return 1
    return 0


# ---------- 표 6 ----------
t6 = pd.read_csv("step65/tables/table6.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
assert set(COL6) <= set(t6.columns); t6n = t6.rename(columns=COL6); t6n.to_csv(f"{OUT}/table6.csv", index=False, encoding="utf-8-sig")
d = docx.Document("step65/tables/table6.docx"); nfix = 0
for p in d.paragraphs:
    if p.text == CAP6_OLD: set_par_text(p, CAP6); nfix += 1
    elif "MDPI_4.3" in p.style.name: set_par_text(p, sub_text(p.text, FN6)); nfix += 1
for c in d.tables[0].rows[0].cells:
    for p in c.paragraphs: nfix += fix_par(p, None, exact=COL6)
assert nfix == 2 + len(COL6), nfix
d.save(f"{OUT}/table6.docx")
FN6_NEW = [p.text for p in d.paragraphs if "MDPI_4.3" in p.style.name][0]

# ---------- 표 A8 ----------
a8 = pd.read_csv("step65/tables/tableA8.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
keep = ~a8["part"].str.contains("reclassified group sizes")
a8n = a8[keep].copy(); a8n = a8n[[c for c in a8n.columns if (a8n[c] != "").any()]].rename(columns=COLA8)
a8n.to_csv(f"{OUT}/tableA8.csv", index=False, encoding="utf-8-sig")
d = docx.Document("step65/tables/tableA8.docx"); body = d.element.body; W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
kids = list(body.iterchildren()); drop = []
for i, el in enumerate(kids):
    if el.tag == W + "p" and "reclassified group sizes" in "".join(x.text or "" for x in el.iter(W + "t")):
        drop.append(el); drop.append(kids[i + 1]); assert kids[i + 1].tag == W + "tbl"
        if i + 2 < len(kids) and kids[i + 2].tag == W + "p" and not "".join(x.text or "" for x in kids[i + 2].iter(W + "t")): drop.append(kids[i + 2])
for el in drop: body.remove(el)
assert len(d.tables) == 5, len(d.tables)
# 마지막 소표 뒤 빈 줄이 남았으면(영화 재분류 소표 앞 빈 줄) 지운다: 표 바로 뒤 빈 문단 + 각주 순서
kids = list(body.iterchildren())
for i, el in enumerate(kids[:-2]):
    if el.tag == W + "tbl" and kids[i + 1].tag == W + "p" and not "".join(x.text or "" for x in kids[i + 1].iter(W + "t")) and kids[i + 2].tag == W + "p" and "MDPI43" in "".join(s.get(W + "val") for s in kids[i + 2].iter(W + "pStyle")):
        body.remove(kids[i + 1])
nh = 0
for t in d.tables:
    for c in t.rows[0].cells:
        for p in c.paragraphs: nh += fix_par(p, None, exact=COLA8)
assert nh == 10, nh
for p in d.paragraphs:
    if "MDPI_4.3" in p.style.name: set_par_text(p, sub_text(p.text, FNA8))
d.save(f"{OUT}/tableA8.docx")

# ---------- main_tables.docx: 표 1~5는 step65 객체 그대로, 표 6은 step66 ----------
O = pickle.load(open("step65/tmp/outs_old.pkl", "rb")); md = L.new_doc(); first = True
for nm in [f"table{i}" for i in range(1, 7)]:
    o = next(x for x in O if x["name"] == nm)
    cap, df, fn = o["caption"], o["df"], o["footnote"]
    if nm == "table6":
        assert cap == CAP6_OLD; cap, df, fn = CAP6, df.rename(columns=COL6), sub_text(fn, FN6); assert fn == FN6_NEW, "표 6 각주가 docx와 다름"
    X.add_table_u(md, cap, df, fn, o["landscape"], first, o["under"]); first = False
md.save(f"{OUT}/main_tables.docx")
print("ok")
