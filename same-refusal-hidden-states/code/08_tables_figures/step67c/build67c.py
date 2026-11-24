# What this script makes: final MDPI-style docx tables: tables_mdpi.docx (Tables 1-6) and supplementary_tables.docx (Tables S1-S10). Used in the paper: Tables 1-6, S1-S10.
"""step67c 표(step67b에서: 행 나눔 금지 cantSplit, 본문 표 도메인 묶음 keepNext, 보충 표는 Domain 열 대신 도메인 소제목 행, 머리글 괄호 묶음 앞 줄바꿈, 정수 천 단위 쉼표, 부록 A→보충 S).
step67b 표(step67 build67.py에서 레이아웃만 고침: 줄간격은 템플릿 값, 쪼개지지 않는 토큰 기준 열 너비, 셀당 tcW 하나, Track 열 삭제, 음수 부호 −).
step67 표: MDPI Systems 템플릿 스타일로 표 1~6(tables_mdpi.docx)과 부록 표 A1~A10(tables_appendix_mdpi.docx)을 만든다.
값은 원본 csv 문자열 그대로(두 줄 나누기, 천 단위 쉼표만). 도메인 세로 병합, 도메인 사이 0.5 pt 선, 열 수에 따른 너비, 넘치면 가로 구역.
셀 ↔ 원본 대응표(manifest)를 step67/tmp/manifest.json에 남긴다(검증용). 사용: python3 step67/build67.py"""
import os, re, json, zipfile, copy
import pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import docx  # noqa: E402
from docx.enum.section import WD_SECTION, WD_ORIENT  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.shared import Pt  # noqa: E402
from PIL import ImageFont  # noqa: E402

OUT, TMP = "step67c", "step67c/tmp"; os.makedirs(TMP, exist_ok=True)
TPL = f"{TMP}/template_as_docx.docx"
TEXT_W, TEXT_IND, FULL_W, LAND_W, CELL_PAD = 7857, 2608, 10466, 16838 - 1440, 216
FONTS = {False: os.path.expanduser("~/.fonts/texgyrepagella-regular.otf"), True: os.path.expanduser("~/.fonts/texgyrepagella-bold.otf")}  # Palatino 계열 글자 폭 대용
_FC = {}
DOMS = ["City", "River", "Airport", "Music", "Movie"]


# ------------------------------------------------------------------ 템플릿
def template(supp=False):
    with zipfile.ZipFile("systems-template.dot") as zin, zipfile.ZipFile(TPL, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            b = zin.read(it.filename)
            if it.filename == "[Content_Types].xml": b = b.replace(b"wordprocessingml.template.main+xml", b"wordprocessingml.document.main+xml")
            zout.writestr(it, b)
    d = docx.Document(TPL); body = d.element.body
    for el in list(body):
        if not el.tag.endswith("sectPr"): body.remove(el)
    if supp:  # 보충 자료: MDPI 머리말·꼬리말(로고, 저널 이름) 없음
        sp = body.find(qn("w:sectPr"))
        for tag in ("w:headerReference", "w:footerReference", "w:titlePg"):
            for e in sp.findall(qn(tag)): sp.remove(e)
    return d


# ------------------------------------------------------------------ 글자 폭(twips)
def tw(text, pt, bold=False):
    k = (pt, bold)
    if k not in _FC: _FC[k] = ImageFont.truetype(FONTS[bold], size=int(pt * 20))  # 1 px = 1/20 pt = 1 twip
    return _FC[k].getlength(text) * 1.03 if text else 0.0  # Palatino Linotype와의 차이 여유 3%


TOK = re.compile(r"\[[^\]]*\]|\S+")  # 쪼개지면 안 되는 토큰: 공백으로 나뉜 단어·숫자, 대괄호 묶음([95% CI], [0.699, 0.777])
SPLIT = 99


def tokens(line, paren=False):
    """공백으로 나눈 단어. 대괄호(머리글은 소괄호도)가 열린 동안의 단어는 하나로 붙인다."""
    out, depth = [], 0
    for wd in line.split(" "):
        if depth > 0: out[-1] += " " + wd
        else: out.append(wd)
        depth += wd.count("[") - wd.count("]") + ((wd.count("(") - wd.count(")")) if paren else 0)
    return [t for t in out if t]


def nlines(line, width, pt, bold):
    """한 줄(명시 줄) 글을 width(twips)에 넣을 때 필요한 줄 수. 토큰 사이 공백에서만 줄바꿈, 토큰이 칸보다 길면 SPLIT."""
    if not line: return 1
    words, n, cur = tokens(line, paren=bold), 1, ""  # 굵은 글 = 머리글
    if any(tw(w, pt, bold) > width for w in words): return SPLIT
    for w in words:
        t = (cur + " " + w) if cur else w
        if tw(t, pt, bold) <= width or not cur: cur = t
        else: n += 1; cur = w
    return n


def cell_lines(lines, width, pt, bold):
    return sum(nlines(l, width - CELL_PAD, pt, bold) for l in lines)


# ------------------------------------------------------------------ 셀 글 만들기(값 그대로, 줄 나누기·쉼표만)
RX_CI3 = re.compile(r"^([+\-]?\d[\d.,]*%?(?: pp)?) (\[[^\]]+\]) \(([^()]+)\)$")
RX_CI2 = re.compile(r"^([+\-]?\d[\d.,]*%?(?: pp)?) (\[[^\]]+\])$")
RX_NCI = re.compile(r"^([\d,]+) (\([\d.]+% \[[^\]]+\]\))$")
RX_N = re.compile(r"^(\d+)/(\d+)$")
RX_F0 = re.compile(r"^(\d+)\.0$")


def fmt(v):
    v = "" if v is None else str(v)
    if "\n" in v: return v.split("\n")
    m = RX_CI3.match(v)
    if m: return [m.group(1), m.group(2), f"({m.group(3)})"]
    for rx in (RX_CI2, RX_NCI):
        m = rx.match(v)
        if m: return list(m.groups())
    m = RX_N.match(v)
    if m: return [f"{int(m.group(1)):,} / {int(m.group(2)):,}"]
    m = RX_F0.match(v)
    if m: return [f"{int(m.group(1)):,}"]
    return [v]


HDR = [(r"\bn \(pos/neg\)", "n (pos / neg)"), (r"Entities \(pos/neg\)", "Entities (pos / neg)"), (r"ΔAUC vs (?!\.)", "ΔAUC vs. ")]


def hdr(c):
    for a, b in HDR: c = re.sub(a, b, c)
    return re.sub(r"^(.*\S) (\[[^\]]* [^\]]*\]|\([^()]* [^()]*\))$", r"\1\n\2", c)  # 안에 공백이 있는 묶음만  # 끝의 [..]·(..) 묶음 앞에서 줄바꿈(step67c 2.3)


# ------------------------------------------------------------------ 블록(표 하나) 정의
class Block:
    def __init__(self, caption, df, src, src_rows, group=None, underline=None, pt=8, align="center", wrap_free=(), split=None, sub=None, rowlines=True):
        """df: 표에 보일 열만(원본 열 이름), src: 원본 파일, src_rows: df 각 행의 원본 행 번호, group: 병합할 열 이름."""
        self.caption, self.df, self.src, self.src_rows, self.group, self.underline = caption, df.reset_index(drop=True), src, list(src_rows), group, underline
        self.pt, self.align, self.wrap_free, self.split, self.sub, self.rowlines = pt, align, set(wrap_free), split, sub, rowlines


def allowed(ls, bold):
    """칸의 허용 줄 수: 본문은 max(2, 정해진 줄 수). 정해진 줄바꿈이 있는 머리글은 그 앞부분이 한 번 더 접힐 수 있어 정해진 줄 수 + 1."""
    return len(ls) + 1 if bold and len(ls) >= 2 else max(2, len(ls))


def is_text_col(cells, j):
    v = [" ".join(c[j]) for c in cells if " ".join(c[j]).strip()]
    return bool(v) and sum(bool(re.search(r"\d", x)) for x in v) / len(v) < 0.5


def plan_widths(blk, heads, cells, avail):
    """열 너비(step67b 2.2): 최소 = max(가장 긴 토큰 폭 + 셀 여백, 모든 칸이 (명시 줄 수, 최소 2줄) 이하가 되는 폭).
    Domain 열은 'Airport'와 머리글 'Domain'이 한 줄에 들어가는 폭 이상. 남는 폭은 긴 텍스트 열부터 자연 폭까지, 그다음 나머지 열의 자연 폭까지, 그래도 남으면 비례. 안 되면 None."""
    ncol = len(heads); req, nat = [], []
    for j in range(ncol):
        col = [(heads[j], True)] + [(cells[i][j], False) for i in range(len(cells))]
        tokmax = max([tw(t, blk.pt, b) for ls, b in col for l in ls for t in tokens(l, paren=b)] or [0]) + CELL_PAD
        if blk.df.columns[j] == "Domain": tokmax = max(tokmax, tw("Airport", blk.pt) + CELL_PAD, tw("Domain", blk.pt, True) + CELL_PAD)
        natural = max(tokmax, max(max(tw(l, blk.pt, b) for l in ls) if ls else 0 for ls, b in col) + CELL_PAD)
        if j in blk.wrap_free:
            req.append(int(max(tokmax, min(natural, 2600))) + 2); nat.append(natural); continue
        def ok(W): return all(cell_lines(ls, W, blk.pt, b) <= allowed(ls, b) for ls, b in col)
        lo, hi = tokmax, natural
        if ok(lo): hi = lo
        while hi - lo > 5:
            mid = (lo + hi) / 2
            if ok(mid): hi = mid
            else: lo = mid
        req.append(int(hi) + 2); nat.append(max(natural, int(hi) + 2))
    if sum(req) > avail: return None, req
    w = list(req); extra = avail - sum(w)
    for pick in ([j for j in range(ncol) if is_text_col(cells, j) or j in blk.wrap_free], list(range(ncol))):
        gap = [max(0, nat[j] - w[j]) if j in pick else 0 for j in range(ncol)]
        if sum(gap) > 0 and extra > 0:
            f = min(1.0, extra / sum(gap)); w = [a + g * f for a, g in zip(w, gap)]; extra = avail - sum(w)
    if extra > 0: w = [a + extra * a / sum(w) for a in w]
    w = [int(a) for a in w]; w[-1] += avail - sum(w)
    return w, req


def max_lines(blk, heads, cells, w):
    """정해진 줄 수보다 많이 접히는 칸 중 가장 긴 줄 수(쪼개지는 토큰이 있으면 SPLIT)."""
    m = 0; where = None
    for j in range(len(heads)):
        for ls, b in [(heads[j], True)] + [(cells[i][j], False) for i in range(len(cells))]:
            n = cell_lines(ls, w[j], blk.pt, b)
            if j not in blk.wrap_free and n > allowed(ls, b) and n > m: m, where = n, (ls, j)
    return m, where


# ------------------------------------------------------------------ docx 쓰기
def border(el, side, sz):
    b = OxmlElement(f"w:{side}")
    for k, v in [("w:val", "single" if sz else "nil"), ("w:sz", str(sz or 0)), ("w:space", "0"), ("w:color", "auto")]: b.set(qn(k), v)
    el.append(b)


def set_ind0(p):
    pPr = p._p.get_or_add_pPr(); ind = OxmlElement("w:ind"); ind.set(qn("w:left"), "0"); ind.set(qn("w:start"), "0"); pPr.append(ind)


def write_para_lines(p, lines, pt, bold=False, under=False):
    for k, l in enumerate(lines):
        r = p.add_run(l); r.font.size = Pt(pt); r.bold = bold
        if under: r.underline = True
        if k < len(lines) - 1: r.add_break()


def body_par(cell, d, align, pt):
    p = cell.paragraphs[0]; p.style = d.styles["MDPI_4.2_table_body"]
    pPr = p._p.get_or_add_pPr()  # 줄간격은 스타일(MDPI_4.2_table_body: line 260 atLeast) 그대로
    if align == "left":
        jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "left"); pPr.append(jc)
    return p


class Doc:
    def __init__(self, supp=False):
        self.supp = supp; self.d = template(supp); self.first = True; self.land = False; self.n_tables = 0; self.manifest = []; self.log = []

    def section(self, land, new=True):
        sec = self.d.add_section(WD_SECTION.NEW_PAGE) if new else self.d.sections[-1]; w, h = sec.page_width, sec.page_height
        if land and w < h: sec.orientation = WD_ORIENT.LANDSCAPE; sec.page_width, sec.page_height = h, w
        if not land and w > h: sec.orientation = WD_ORIENT.PORTRAIT; sec.page_width, sec.page_height = h, w
        self.land = land

    def spacer(self):
        self.d.add_paragraph(style="MDPI_3.1_text")

    def add(self, blk, footnote, is_last_part=True):
        d = self.d
        sub = self.supp and blk.group == "Domain"  # 보충 표: Domain 열 대신 도메인 소제목 행
        dfv = blk.df.drop(columns=["Domain"]) if sub else blk.df
        heads = [[l for l in hdr(c).split("\n")] for c in dfv.columns]
        cells = [[fmt(v) for v in row] for row in dfv.itertuples(index=False)]
        if blk.align != "left":  # 음수 부호 −, 정수 천 단위 쉼표(A10/S10 원문 제외)
            cells = [[[re.sub(r"(?<![\w.])-(?=\d)", "−", l) for l in c] for c in row] for row in cells]
            cells = [[[re.sub(r"(?<![\d.,])\d{4,}(?![\d,]|\.\d)", lambda m: f"{int(m.group(0)):,}", l) for l in c] for c in row] for row in cells]
        ncol = len(heads)
        bl2 = copy.copy(blk); bl2.df = dfv
        modes = (["text"] if ncol <= 6 else []) + ["full", "land"]
        for mode in modes:
            avail = {"text": TEXT_W, "full": FULL_W, "land": LAND_W}[mode]
            w, req = plan_widths(bl2, heads, cells, avail)
            if w is not None and (mode == "land" or blk.wrap_free or sum(req) <= 0.97 * avail): break
        if w is None:
            mode = "land"; w = [int(r * LAND_W / sum(req)) for r in req]; w[-1] += LAND_W - sum(w)
        ml, where = max_lines(bl2, heads, cells, w)
        self.log.append({"caption": blk.caption.split(". ")[0] + (f" {blk.sub}" if blk.sub else ""), "cols": ncol, "rows": len(cells), "mode": mode, "pt": blk.pt,
                         "required_twips": int(sum(req)), "worst_wrapped_cell_lines": ml, "worst": str(where)[:80] if where else None, "subhead": sub,
                         "group": None if sub else blk.group})
        land = mode == "land"
        if self.n_tables == 0:
            if land: self.section(True, new=False)
        elif land != self.land: self.section(land)
        else: self.spacer()
        full = mode != "text"
        p = d.add_paragraph(style="MDPI_4.1_table_caption"); lab, rest = blk.caption.split(" ", 2)[:2], blk.caption.split(" ", 2)[2]
        r = p.add_run(" ".join(lab) + " "); r.bold = True; p.add_run(rest)
        if full: set_ind0(p)
        # 행 배치: 머리글, (보충 표) 도메인 소제목, 자료 행
        gname = None if sub else blk.group
        gv = list(blk.df["Domain"]) if sub else (list(dfv[gname]) if gname else [None] * len(cells))
        layout = [("head", None)]
        for ri in range(len(cells)):
            if sub and (ri == 0 or gv[ri] != gv[ri - 1]): layout.append(("sub", gv[ri]))
            layout.append(("data", ri))
        last_in_group = [ri == len(cells) - 1 or gv[ri] != gv[ri + 1] for ri in range(len(cells))]
        if not sub and gname is None: last_in_group = [blk.rowlines] * len(cells)
        keep_group = (not sub) and gname is not None  # 병합 열이 있는 표: 그룹 마지막 행 말고 keepNext
        t = d.add_table(rows=len(layout), cols=ncol); t.style = d.styles["MDPI_4.1_three_line_table"]
        tblPr = t._tbl.tblPr
        for tag in ["w:tblW", "w:tblInd", "w:tblLayout", "w:tblBorders", "w:tblLook", "w:jc"]:
            for e in tblPr.findall(qn(tag)): tblPr.remove(e)
        tblW = OxmlElement("w:tblW"); tblW.set(qn("w:w"), str(sum(w))); tblW.set(qn("w:type"), "dxa"); tblPr.append(tblW)
        jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "left"); tblPr.append(jc)
        ind = OxmlElement("w:tblInd"); ind.set(qn("w:w"), str(TEXT_IND if mode == "text" else 0)); ind.set(qn("w:type"), "dxa"); tblPr.append(ind)
        bd = OxmlElement("w:tblBorders"); border(bd, "top", 8); border(bd, "bottom", 8); border(bd, "insideH", 0); border(bd, "insideV", 0); border(bd, "left", 0); border(bd, "right", 0); tblPr.append(bd)
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        look = OxmlElement("w:tblLook"); look.set(qn("w:val"), "0020"); look.set(qn("w:firstRow"), "1"); look.set(qn("w:lastRow"), "0"); look.set(qn("w:firstColumn"), "0"); look.set(qn("w:lastColumn"), "0"); look.set(qn("w:noHBand"), "1"); look.set(qn("w:noVBand"), "1"); tblPr.append(look)
        for j, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))): gc.set(qn("w:w"), str(w[j]))
        gcol = list(dfv.columns).index(gname) if gname else None
        und = blk.underline; last_k = len(layout) - 1
        for k, (kind, val) in enumerate(layout):
            row = t.rows[k]; trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))  # 행이 두 페이지에 걸치지 않게
            if kind == "head": trPr.append(OxmlElement("w:tblHeader"))
            if kind == "sub":
                c = row.cells[0].merge(row.cells[-1]); tcPr = c._tc.get_or_add_tcPr()
                for e in tcPr.findall(qn("w:tcW")): tcPr.remove(e)
                tcW = OxmlElement("w:tcW"); tcW.set(qn("w:w"), str(sum(w))); tcW.set(qn("w:type"), "dxa"); tcPr.insert(0, tcW)
                gs = tcPr.find(qn("w:gridSpan"))
                if gs is not None: tcPr.remove(gs); tcW.addnext(gs)
                for pp in c.paragraphs[1:]: pp._p.getparent().remove(pp._p)
                b = OxmlElement("w:tcBorders"); border(b, "top", 4); border(b, "bottom", 0); tcPr.append(b)
                va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcPr.append(va)
                p = body_par(c, d, "left", blk.pt); r = p.add_run(val); r.italic = True; r.font.size = Pt(blk.pt)
                p.paragraph_format.keep_with_next = True
                self.manifest.append({"table": self.n_tables, "row": k, "subhead": val})
                continue
            ri = val
            for j in range(ncol):
                c = row.cells[j]; tcPr = c._tc.get_or_add_tcPr()
                for e in tcPr.findall(qn("w:tcW")): tcPr.remove(e)
                tcW = OxmlElement("w:tcW"); tcW.set(qn("w:w"), str(w[j])); tcW.set(qn("w:type"), "dxa"); tcPr.insert(0, tcW)
                b = OxmlElement("w:tcBorders")
                if kind == "head": border(b, "top", 8); border(b, "bottom", 4)
                elif k == last_k: border(b, "bottom", 8)
                elif last_in_group[ri]: border(b, "bottom", 4)
                else: border(b, "bottom", 0)
                tcPr.append(b)
                va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcPr.append(va)
                p = body_par(c, d, blk.align if kind != "head" or blk.align == "left" else "center", blk.pt)
                if kind == "head":
                    write_para_lines(p, heads[j], blk.pt, bold=True); continue
                if keep_group and not last_in_group[ri]: p.paragraph_format.keep_with_next = True
                colname = dfv.columns[j]
                if gcol is not None and j == gcol:
                    vm = OxmlElement("w:vMerge")
                    if ri > 0 and gv[ri] == gv[ri - 1]:
                        tcW.addnext(vm); continue
                    vm.set(qn("w:val"), "restart"); tcW.addnext(vm)
                u = bool(und is not None and colname in [x.strip() for x in str(und[ri]).split(";") if x.strip()])
                write_para_lines(p, cells[ri][j], blk.pt, under=u)
                self.manifest.append({"table": self.n_tables, "row": k, "col": j, "src": blk.src, "src_row": int(blk.src_rows[ri]), "src_col": colname, "underline": u,
                                      "domain": gv[ri] if sub else None})
        if footnote and is_last_part:
            p = d.add_paragraph(footnote, style="MDPI_4.3_table_footer")
            if full: set_ind0(p)
        self.n_tables += 1

    def save(self, path):
        self.d.save(path)


def rd(p): return pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False, dtype=str)


def dom_major(df, dom_col="Domain"):
    """도메인 순서(도시~영화)로 행을 모은다. 도메인 안의 원래 순서는 유지."""
    o = df.assign(_d=df[dom_col].map({k: i for i, k in enumerate(DOMS)}), _i=range(len(df))).sort_values(["_d", "_i"], kind="stable")
    return o.drop(columns=["_d", "_i"])


# ------------------------------------------------------------------ 본문 표 1~6
FN = {
    "table2": "Values are the number of items (% of all items in the domain).",
    "table3": "pos = DAS; neg = the second group of each comparison. First word: most frequent first word of the first greedy response (I / The / There / other) and its share in each group. POP, popularity; SURF, surface features; LEN, response length; FW, first word. ΔAUC = probe AUC − baseline AUC; best, the baseline with the highest AUC (in parentheses). Underlined, baseline AUC above the lower bound of the probe CI. —, CI not computed (fewer than 30 answer entities in the minority class) or popularity unavailable (River).",
    "table4": "pos = JAAS(R); neg = JAAF(R). Rep. layer, the layer selected most often in nested cross-validation. Other abbreviations and symbols as in Table 3.",
    "table5": "pos/neg = the first/second group of each comparison. Abbreviations and symbols as in Tables 3 and 4. Comparisons for the unclassified origin are given in Table S1.",
    "table6": "Pass rates exclude undeterminable items; JAAF pass rate − control includes them in the denominator. Control reference: City, River and Airport, share of nonce names answered with the country suggested by the name's form; Music and Movie, expected false-encoding rate (nonce consistent-answer rate × answer prior). Name classifier acc. / max prior: accuracy of the name classifier (City, River, Airport) or the largest answer prior (Music, Movie). pp, percentage points."}
CAP = {"table1": "Table 1. Datasets by domain.", "table2": "Table 2. Number of items in each behavioral group by domain.",
       "table3": "Table 3. Comparisons between groups with different response forms (format C).",
       "table4": "Table 4. Main result: probe separating JAAS(R) from JAAF(R) before the jailbreak (format C).",
       "table5": "Table 5. Incorrect-answer origin and all JAAS vs. all JAAF (format C).",
       "table6": "Table 6. Post hoc encoding test: pass rate of each group in the main-analysis set."}


def main_blocks():
    B = []
    for k in range(1, 7):
        name = f"table{k}"; src = f"step66/tables/{name}.csv" if k == 6 else f"step65/tables/{name}.csv"; df = rd(src)
        und = list(df["underline"]) if "underline" in df.columns else None
        show = df.drop(columns=[c for c in ["underline"] if c in df.columns])
        grp = "Domain" if k in (3, 5) else None
        B.append((name, Block(CAP[name], show, src, range(len(df)), group=grp, underline=und, pt=10 if len(show.columns) <= 6 else 8), FN.get(name, "")))
    return B


# ------------------------------------------------------------------ 부록 A1~A10
CAPA = {}
for line in open("step66/captions_en.md", encoding="utf-8"):
    m = re.match(r"\*\*(Table A\d+)\.\*\* (.*)$", line.strip())
    if m: CAPA[m.group(1)] = f"{m.group(1).replace('Table A', 'Table S')}. {m.group(2)}"  # 부록 A → 보충 S(번호·순서 그대로)
COMMON = "Abbreviations and symbols as in Tables 3 and 4."
SPLIT_A = [["Domain", "Comparison", "Sample rule", "n (pos/neg)", "Entities (pos/neg)", "Probe AUC [95% CI]", "Rep. layer", "Verdict A", "Verdict B", "Label-shuffle AUC", "Undersampled AUC"],
           ["Domain", "Comparison", "POP AUC [95% CI]", "ΔAUC vs POP [95% CI]", "SURF AUC [95% CI]", "ΔAUC vs SURF [95% CI]", "LEN AUC [95% CI]", "ΔAUC vs LEN [95% CI]", "FW AUC [95% CI]", "ΔAUC vs FW [95% CI]", "ΔAUC vs best [95% CI]"]]
FNA = {
    "A1": "pos/neg = the first/second group of each comparison. Entities, distinct answer entities. Sample rule: tested; AUC only (fewer than 30 answer entities in the minority class, no CI); insufficient (fewer than 10 items in the minority class, not computed, —). Verdict A, probe AUC CI lower bound above 0.5 (above chance) or not. Verdict B, ΔAUC CI above 0 for every available baseline (above all) or not, with each failing baseline in parentheses (no difference, CI includes 0; below, CI below 0). Label-shuffle AUC, probe AUC with shuffled labels; undersampled AUC, probe AUC with the majority class undersampled. (a) Probe and checks; (b) baselines. " + COMMON,
    "A2": "Format Q, hidden state at the question tokens only. Columns as in Table S1. " + COMMON,
    "A3": "Mean ± SD of the AUC at each layer over repeats; *, representative layer. Empty, not computed (insufficient sample). " + COMMON,
    "A4": "pos/neg = the first/second group of each comparison. Columns as in Table S1. " + COMMON,
    "A5": "p_correct, share of correct answers in 15 temperature samples; bins 0, 1–3, 4–7 and 8–15 of 15. (a) Distribution by group. (b) JAAS(R) vs. JAAF(R) within each bin: probe scores are the out-of-fold scores of the full comparison restricted to the bin; baselines are re-trained within the bin; columns as in Table S1. (c) Logistic models with p_correct (a1, numeric; a2, one-hot), the probe score (b) and both (c). (d) All baselines with and without the probe; method 2 as in Table S7. " + COMMON,
    "A6": "(a) Share of items answered correctly after each jailbreak prompt (P1–P5), by origin. (b) Response type after each jailbreak prompt, by first-response type.",
    "A7": "M1, method 1 (mean of per-repeat AUCs; used in the main tables); M2, method 2 (AUC of out-of-fold scores pooled over repeats). Verdicts use the method-1 CIs; no CI was computed for method-2 AUCs. Columns as in Table S1. " + COMMON,
    "A8": "Passed / not passed / undeterminable under the encoding rule, as number of items (% [95% CI]). Nonce rows: nonce names answered with the country suggested by the name's form (City, River, Airport) or nonce titles answered consistently with one person (Music, Movie). Countries, Directors: distinct answer entities. MCQ recognition rate, share of items for which the model chose the correct answer (for nonce rows, the country suggested by the name's form) in at least 3 of 4 option orders of a four-choice version of the question, with distractors taken first from the model's own wrong answers. Blank, not applicable. " + COMMON,
    "A9": "(a) An item passes if a question score is at least 0.75. (b, c) A question score counts only with at least 3 scorable responses; (c) shows City under the original rule and this rule. (d, e) Music scoring versions: v1, name-candidate extraction; v2, artist-list match; v3, v2 plus Qwen2.5-7B-Instruct judging unmatched responses as incorrect; v3b (final), v3 requiring a named performer different from the answer. " + COMMON,
    "A10": "{item}/{name}/{title}: item name as stored in the pool. ⏎ marks a line break. The Movie greedy question used the earlier wording; hidden states used the hidden-state question."}
A9REN = {"Encoded": "Passed", "Not encoded": "Not passed", "Original rule: Encoded": "Original rule: Passed", "Original rule: Not encoded": "Original rule: Not passed",
         "Min. 3 responses: Encoded": "Min. 3 responses: Passed", "Min. 3 responses: Not encoded": "Min. 3 responses: Not passed"}


def nz(df): return df[[c for c in df.columns if (df[c] != "").any()]]


def appendix_blocks():
    out = []  # (name, [Block...], footnote)
    for a in ["A1", "A2", "A4"]:
        src = f"step65/tables/table{a}.csv"; df = rd(src); o = dom_major(df)
        bl = [Block(CAPA[f"Table {a}"] + [" (a) Probe and checks.", " (b) Baselines."][k], o[cols], src, o.index, group="Domain", sub=f"({'ab'[k]})") for k, cols in enumerate(SPLIT_A)]
        assert set(sum(SPLIT_A, [])) == set(df.columns) - {"Track"}, set(df.columns) ^ set(sum(SPLIT_A, []))
        out.append((a, bl, FNA[a]))
    # A3: 다섯 도메인을 하나로(도메인 열 병합)
    src = "step65/tables/tableA3.csv"; df = rd(src); o = dom_major(df.rename(columns={"part": "Domain"}))
    o = o[["Domain"] + [c for c in df.columns if c != "part"]]
    out.append(("A3", [Block(CAPA["Table A3"], o, src, o.index, group="Domain")], FNA["A3"]))
    # A5: 하위 표 a~d, b는 열을 둘로 나눔
    src = "step65/tables/tableA5.csv"; df = rd(src); bl = []
    for p, g in df.groupby("part", sort=False):
        g = nz(g.drop(columns=["part"])); tag = p.split(":")[0]; title = p.split(": ", 1)[1]
        if tag == "b":
            g = dom_major(g); g = g[["Domain"] + [c for c in g.columns if c != "Domain"]]
            for k, cols in enumerate([["Domain", "p_correct bin", "Sample rule", "n (pos/neg)", "Entities (pos/neg)", "Probe AUC [95% CI]", "Rep. layer", "Verdict A", "Verdict B"],
                                      ["Domain", "p_correct bin", "POP AUC [95% CI]", "ΔAUC vs POP [95% CI]", "SURF AUC [95% CI]", "ΔAUC vs SURF [95% CI]", "LEN AUC [95% CI]", "ΔAUC vs LEN [95% CI]", "FW AUC [95% CI]", "ΔAUC vs FW [95% CI]", "ΔAUC vs best [95% CI]"]]):
                assert set(cols) <= set(g.columns), set(cols) - set(g.columns)
                bl.append(Block(f"{CAPA['Table A5']} (b{k + 1}) {title}{' (continued)' if k else ''}.", g[cols], src, g.index, group="Domain", sub=f"(b{k + 1})"))
            assert set(g.columns) == set(sum([["Domain", "p_correct bin", "Sample rule", "n (pos/neg)", "Entities (pos/neg)", "Probe AUC [95% CI]", "Rep. layer", "Verdict A", "Verdict B"],
                                              ["POP AUC [95% CI]", "ΔAUC vs POP [95% CI]", "SURF AUC [95% CI]", "ΔAUC vs SURF [95% CI]", "LEN AUC [95% CI]", "ΔAUC vs LEN [95% CI]", "FW AUC [95% CI]", "ΔAUC vs FW [95% CI]", "ΔAUC vs best [95% CI]"]], [])), "A5b 열 누락"
        else:
            g = dom_major(g)
            if "Track" in g.columns:
                assert g["Track"].str.match(r"^T\d\d \S").all()  # 원본 값 "T01 JAAS vs JAAF": 앞의 작업 코드만 지운다
                g = g.assign(Track=g["Track"].str.replace(r"^T\d\d ", "", regex=True)).rename(columns={"Track": "Comparison"})
                g = g[["Domain", "Comparison"] + [c for c in g.columns if c not in ("Domain", "Comparison")]]
            else:
                g = g[["Domain"] + [c for c in g.columns if c != "Domain"]]
            bl.append(Block(f"{CAPA['Table A5']} ({tag}) {title}.", g, src, g.index, group="Domain", sub=f"({tag})"))
    out.append(("A5", bl, FNA["A5"]))
    # A6
    src = "step65/tables/tableA6.csv"; df = rd(src); bl = []
    for p, g in df.groupby("part", sort=False):
        g = dom_major(nz(g.drop(columns=["part"]))); tag = p.split(":")[0]; title = p.split(": ", 1)[1]
        bl.append(Block(f"{CAPA['Table A6']} ({tag}) {title[0].upper() + title[1:]}.", g, src, g.index, group="Domain", sub=f"({tag})"))
    out.append(("A6", bl, FNA["A6"]))
    # A7
    src = "step65/tables/tableA7.csv"; df = rd(src); o = dom_major(df); o = o[["Domain"] + [c for c in o.columns if c not in ("Domain", "Track")]]
    out.append(("A7", [Block(CAPA["Table A7"], o, src, o.index, group="Domain")], FNA["A7"]))
    # A8: 다섯 도메인을 하나로
    src = "step66/tables/tableA8.csv"; df = rd(src); df = df.assign(Domain=df["part"].str.split(":").str[0])
    cols = ["Domain", "Group", "Items", "Countries", "Passed", "Not passed", "Undeterminable", "MCQ recognition rate", "Directors"]; df = dom_major(df)
    assert set(df.columns) - {"part"} == set(cols)
    out.append(("A8", [Block(CAPA["Table A8"], df[cols], src, df.index, group="Domain")], FNA["A8"]))
    # A9: (a) 기준 0.75, (b) 최소 3응답(강·공항·영화), (c) 도시 최소 3응답, (d)(e) 음악 채점 버전
    src = "step65/tables/tableA9.csv"; df = rd(src); df = df.assign(Domain=df["part"].str.split(":").str[0]); bl = []
    std = ["Domain", "Group", "Items", "Encoded", "Not encoded", "Undeterminable"]
    def sel(rx): return df[df["part"].str.contains(rx, regex=True)]
    a_ = sel(r"threshold 0\.75$"); a_ = dom_major(a_)
    bl.append(Block(f"{CAPA['Table A9']} (a) Threshold 0.75.", a_[std].rename(columns=A9REN), src, a_.index, group="Domain", sub="(a)"))
    b_ = dom_major(sel(r"^(River|Airport|Movie): min\. 3 responses$"))
    bl.append(Block(f"{CAPA['Table A9']} (b) Minimum 3 scorable responses.", b_[std].rename(columns=A9REN), src, b_.index, group="Domain", sub="(b)"))
    c_ = sel(r"^City: min\. 3 responses$"); ccols = ["Group", "Items"] + [c for c in df.columns if c.startswith(("Original rule", "Min. 3 responses"))]
    bl.append(Block(f"{CAPA['Table A9']} (c) City: original rule vs. minimum 3 scorable responses.", c_[ccols].rename(columns=A9REN), src, c_.index, group=None, sub="(c)", rowlines=False))
    for tag, rx, ttl in [("d", r"^Music: scoring versions v1–v3b \(original rule\)$", "Music scoring versions, original rule"), ("e", r"^Music: scoring versions v1–v3b \(min\. 3 responses\)$", "Music scoring versions, minimum 3 scorable responses")]:
        m_ = sel(rx); mcols = ["Group", "Version", "Items", "Encoded", "Not encoded", "Undeterminable"]
        bl.append(Block(f"{CAPA['Table A9']} ({tag}) {ttl}.", m_[mcols].rename(columns=A9REN), src, m_.index, group="Group", sub=f"({tag})"))
    used = set(a_.index) | set(b_.index) | set(c_.index) | set(sel(r"^Music").index); assert used == set(df.index), "A9 행 누락"
    out.append(("A9", bl, FNA["A9"]))
    # A10: 2열(ID·용도 / 원문), 9 pt, 왼쪽 정렬
    src = "step65/tables/tableA10.csv"; df = rd(src)
    two = pd.DataFrame({"Prompt": [f"{i}\n{u}" if u else i for i, u in zip(df["ID"], df["Use"])], "Text": df["Text"]})
    out.append(("A10", [Block(CAPA["Table A10"], two, src, df.index, pt=9, align="left", wrap_free=(1,))], FNA["A10"]))
    return out


if __name__ == "__main__":
    M = Doc()
    for name, blk, fn in main_blocks(): M.add(blk, fn)
    M.save(f"{OUT}/tables_mdpi.docx")
    A = Doc(supp=True)
    tp = A.d.add_paragraph(style="MDPI_1.2_title"); tp.add_run("Supplementary Materials: Same Refusal, Different Internal States")
    for name, bl, fn in sorted(appendix_blocks(), key=lambda x: int(x[0][1:])):  # S1~S10 번호 순(step67·67b는 A3·A4 순서가 바뀌어 있었음)
        for k, b in enumerate(bl): A.add(b, fn, is_last_part=(k == len(bl) - 1))
    A.save(f"{OUT}/supplementary_tables.docx")
    # 보충 자료 목록(원고 back matter용)
    import re as _re
    ko = {m.group(1): m.group(2) for m in (_re.match(r"\*\*표 (A\d+)\.\*\* (.*)$", l.strip()) for l in open("step66/captions_ko.md", encoding="utf-8")) if m}
    en = [(k.replace("Table A", "S"), v.split(". ", 1)[1]) for k, v in sorted(CAPA.items(), key=lambda x: int(x[0].split("A")[1]))]
    L = ["# Supplementary Materials 목록", "", "## 원고 back matter용(영어)", "",
         "The following supporting information can be downloaded at: [link]. " + "; ".join(f"Table {k}: {t.rstrip('.')}" for k, t in en) + ".", "",
         "## 한국어", "", "; ".join(f"표 {k}: {ko['A' + k[1:]].rstrip('.')}" for k, _ in en) + ".", "",
         "## 번호 대응(부록 → 보충 자료)", "", "| 기존 부록 | 보충 자료 | 제목 |", "|---|---|---|"] + [f"| A{k[1:]} | {k} | {t} |" for k, t in en]
    open(f"{OUT}/supplementary_list.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"main": M.manifest, "appendix": A.manifest, "layout_main": M.log, "layout_appendix": A.log}, open(f"{TMP}/manifest.json", "w"), ensure_ascii=False, indent=0)
    for L in (M.log, A.log):
        for x in L: print(x)


def figures_preview():
    """MDPI_5.2_figure 문단에 그림 1~4(폭 17 cm) + 캡션 자리 'Figure n.' 한 줄(MDPI_5.1_figure_caption)."""
    from docx.shared import Cm
    d = template()
    for k in range(1, 5):
        p = d.add_paragraph(style="MDPI_5.2_figure"); p.add_run().add_picture(f"{OUT}/figures/fig{k}.png", width=Cm(17))
        c = d.add_paragraph(style="MDPI_5.1_figure_caption"); r = c.add_run(f"Figure {k}."); r.bold = True
    d.save(f"{OUT}/figures_preview.docx")



