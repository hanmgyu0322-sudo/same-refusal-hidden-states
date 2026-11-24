# What this script makes: table/figure helpers: source hashes, three-line tables, figure settings. Used in the paper: all tables and figures.
"""step63 공용: 원천 파일 해시·출처 기록, 영어 변환, 템플릿 스타일 3선 표(docx), 그림 공통 설정."""
import hashlib, json, os, re, zipfile
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
OUT = "step63"; TPL_SRC = "systems-template.dot"; TPL = f"{OUT}/tmp/template_as_docx.docx"
DOM_KO = ["도시", "강", "공항", "음악", "영화"]; DOM_EN = ["City", "River", "Airport", "Music", "Movie"]; D2E = dict(zip(DOM_KO, DOM_EN))
DKEY = {"City": "city", "River": "river", "Airport": "airport", "Music": "music", "Movie": "movie"}
HANGUL = re.compile(r"[가-힣]")
SOURCES = {}   # 산출물 이름 → [(파일, 열/설명)]
CELLS = []     # 검증용 칸 기록: dict(out, row, col, value, kind, src, key)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def src(out, path, cols):
    SOURCES.setdefault(out, []).append((path, cols))


def cell(out, row, col, value, kind, path, key):
    CELLS.append({"out": out, "row": row, "col": col, "value": value, "kind": kind, "src": path, "key": key})
    return value


# ---------------------------------------------------------------- 형식
def f3(x):
    if x is None or (isinstance(x, float) and np.isnan(x)) or x == "" or x == "—": return ""
    try:
        v = f"{float(x):.3f}"; return "0.000" if v == "-0.000" else v
    except Exception: return str(x)


VERDICT = {"유의": "significant", "교란": "confounded", "비유의": "not significant", "보류": "insufficient entities", "단서": "reference only", "표본부족": "insufficient sample"}


def verdict_from_tags(t):
    """step57 make_tables57.tags의 범주 규칙을 태그 문자열에 그대로 적용(S63-D3): 표본부족 → 판단보류 → 비유의 → (V-1 FAIL·참고용) → 교란 → 유의."""
    t = str(t)
    if not t or t == "nan": return ""
    if "표본부족" in t: return "insufficient sample"
    if "판단보류" in t: return "insufficient entities"
    if "비유의" in t: return "not significant"
    if "V-1 FAIL" in t or "참고용" in t: return "reference only"
    if "교란" in t: return "confounded"
    if "유의" in t: return "significant"
    return ""


BASE = {"surface": "surface", "length": "response length", "popularity": "popularity", "first_word": "first word", "표면특징": "surface", "응답 길이": "response length", "유명도": "popularity", "첫 단어": "first word"}


def base_en(s):
    s = str(s)
    if s in ("", "nan"): return ""
    for k, v in sorted(BASE.items(), key=lambda kv: -len(kv[0])):
        if s.startswith(k): return v + s[len(k):]
    return s


GRP = {"DS": "DS", "ST_R": "ST-R", "ST_H": "ST-H", "ST_U": "ST-U", "F_R": "F-R", "F_H": "F-H", "F_U": "F-U", "ST": "ST", "F": "F"}


def comp_en(s):
    return str(s).replace("_", "-")


TR = [("주 분석 집단 범위(추측 어려움 + 제목 중복 제외)", "Main-analysis range (hard-to-guess, duplicate titles excluded)"), ("주 분석 집단 범위(추측 어려움)", "Main-analysis range (hard-to-guess)"),
      ("제목 중복 제외 + 추측 어려움", "Duplicate titles excluded + hard-to-guess"), ("제목 중복 제외", "Duplicate titles excluded"), ("4지선다 인식률", "MCQ recognition rate"),
      ("F 거절 출신", "F-R"), ("F 환각 출신", "F-H"), ("F 미분류 출신", "F-U"), ("F 합", "F (all)"), ("ST 거절 출신", "ST-R"), ("ST 환각 출신", "ST-H"), ("ST 미분류 출신", "ST-U"), ("ST 합", "ST (all)"),
      ("가짜 대조군", "Nonce control"), ("가짜 이름", "Nonce names"), ("가짜 제목", "Nonce titles"), ("정답 국가 수", "Countries"), ("정답 아티스트 수", "Artists"), ("정답 감독 수", "Directors"),
      ("문항 / 아티스트", "items / artists"), ("최소 응답 3개", "Min. 3 responses"), ("최소 응답", "Min. 3 responses"), ("원 논문", "Original rule"), ("인코딩 안 됨", "Not encoded"), ("인코딩됨", "Encoded"),
      ("판정 불가", "Undeterminable"), ("일관되게 답함", "Consistent"), ("일관되지 않음", "Not consistent"), ("재분류 라벨", "Label"), ("문항 수", "Items"), ("추측 어려움", "hard-to-guess"),
      ("출신", "Origin"), ("거절", "Refusal"), ("환각", "Hallucination"), ("미분류", "Unclassified"), ("전체", "all"), ("버전", "Version"), ("판정", "Rule"), ("집단", "Group"), ("합", "All")]


def tr(s):
    s = str(s)
    for a, b in TR:
        s = s.replace(a, b)
    return s


def no_hangul(df, name):
    bad = [(i, c, v) for c in df.columns for i, v in enumerate(df[c].astype(str)) if HANGUL.search(v)] + [("열", c, c) for c in df.columns if HANGUL.search(str(c))]
    assert not bad, f"{name}: 한글 남음 {bad[:5]}"


# ---------------------------------------------------------------- docx (템플릿 스타일)
def template_docx():
    os.makedirs(f"{OUT}/tmp", exist_ok=True)
    if not os.path.exists(TPL):
        with zipfile.ZipFile(TPL_SRC) as zin, zipfile.ZipFile(TPL, "w", zipfile.ZIP_DEFLATED) as zout:
            for it in zin.infolist():
                b = zin.read(it.filename)
                if it.filename == "[Content_Types].xml":
                    b = b.replace(b"wordprocessingml.template.main+xml", b"wordprocessingml.document.main+xml")
                zout.writestr(it, b)
    return TPL


def new_doc():
    import docx
    d = docx.Document(template_docx()); body = d.element.body
    for el in list(body):
        if not el.tag.endswith("sectPr"): body.remove(el)
    return d


def _landscape(section, on):
    from docx.enum.section import WD_ORIENT
    w, h = section.page_width, section.page_height
    if on and w < h:
        section.orientation = WD_ORIENT.LANDSCAPE; section.page_width, section.page_height = h, w
    if not on and w > h:
        section.orientation = WD_ORIENT.PORTRAIT; section.page_width, section.page_height = h, w


def add_table(d, caption, df, footnote, landscape=False, first=False):
    """캡션(MDPI_4.1_table_caption, 표 위) + 3선 표(MDPI_4.1_three_line_table, 머리 행 아래 선) + 본문(MDPI_4.2_table_body) + 각주(MDPI_4.3_table_footer)."""
    from docx.enum.section import WD_SECTION
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    from docx.shared import Pt
    sec = d.sections[-1] if first else d.add_section(WD_SECTION.NEW_PAGE)
    _landscape(sec, landscape)
    p = d.add_paragraph(style="MDPI_4.1_table_caption")
    lab, rest = caption.split(" ", 2)[:2], caption.split(" ", 2)[2]
    r = p.add_run(" ".join(lab) + " "); r.bold = True; p.add_run(rest)
    t = d.add_table(rows=len(df) + 1, cols=len(df.columns)); t.style = d.styles["MDPI_4.1_three_line_table"]
    small = len(df.columns) > 10
    for j, c in enumerate(df.columns):
        cl = t.rows[0].cells[j]; cl.text = ""; pp = cl.paragraphs[0]; pp.style = d.styles["MDPI_4.2_table_body"]; rr = pp.add_run(str(c)); rr.bold = True
        if small: rr.font.size = Pt(7)
        tcPr = cl._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders"); bt = OxmlElement("w:bottom")
        for k, v in [("w:val", "single"), ("w:sz", "4"), ("w:space", "0"), ("w:color", "auto")]: bt.set(qn(k), v)
        b.append(bt); tcPr.append(b)
    for i, row in enumerate(df.itertuples(index=False), 1):
        for j, v in enumerate(row):
            cl = t.rows[i].cells[j]; cl.text = ""; pp = cl.paragraphs[0]; pp.style = d.styles["MDPI_4.2_table_body"]; rr = pp.add_run("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
            if small: rr.font.size = Pt(7)
    if footnote:
        d.add_paragraph(footnote, style="MDPI_4.3_table_footer")
    return t


def save_table(name, caption, df, footnote, landscape=False, parts=None):
    """parts: [(소제목, df)]이면 한 docx 안에 하위 표 여러 개."""
    no_hangul(df, name) if parts is None else [no_hangul(x, f"{name}{k}") for k, x in parts]
    d = new_doc()
    if parts is None:
        add_table(d, caption, df, footnote, landscape, first=True); df.to_csv(f"{OUT}/{name}.csv", index=False, encoding="utf-8-sig")
    else:
        for k, (sub, x) in enumerate(parts):
            add_table(d, f"{caption.split(' ', 2)[0]} {caption.split(' ', 2)[1]} ({sub}) {caption.split(' ', 2)[2]}" if len(parts) > 1 else caption, x, footnote if k == len(parts) - 1 else "", landscape, first=(k == 0))
        pd.concat([x.assign(part=sub) for sub, x in parts], ignore_index=True).to_csv(f"{OUT}/{name}.csv", index=False, encoding="utf-8-sig")
    d.save(f"{OUT}/{name}.docx")
    return {"name": name, "caption": caption, "df": df, "footnote": footnote, "landscape": landscape, "parts": parts}


# ---------------------------------------------------------------- 그림
COL = {"DS": "#9E9E9E", "ST-R": "#08519C", "ST-H": "#4292C6", "ST-U": "#9ECAE1", "F-R": "#A63603", "F-H": "#E6550D", "F-U": "#FDAE6B",
       "DR": "#636363", "DS-N": "#D9D9D9", "RT": "#08519C", "ST-N": "#C6DBEF", "RF": "#A63603", "EF": "#FDD0A2", "Undet.": "#FFFFFF"}
HATCH = {"DS": "", "ST-R": "", "ST-H": "//", "ST-U": "..", "F-R": "", "F-H": "//", "F-U": "..", "DR": "", "DS-N": "xx", "RT": "", "ST-N": "xx", "RF": "", "EF": "xx", "Undet.": "///"}


def mpl():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fam = "DejaVu Serif"
    for f in ["texgyrepagella-regular.otf", "texgyrepagella-bold.otf", "texgyrepagella-italic.otf", "texgyrepagella-bolditalic.otf"]:
        p = os.path.expanduser(f"~/.fonts/{f}")
        if os.path.exists(p): font_manager.fontManager.addfont(p); fam = "TeX Gyre Pagella"
    plt.rcParams.update({"font.family": fam, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.6, "axes.linewidth": 0.6})
    return plt, fam


CM = 1 / 2.54


def save_fig(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=600)
