# What this script makes / where used in the paper: exports the released data files (data/items, data/labels,
# data/responses, data/prompts) from the frozen project files. Format conversion only; no value is recomputed.
# (step68b: afterwards the music and movie source values were removed from the release and replaced by source keys;
#  see code/01_build_items/rebuild_music_movie.py)
"""Release export (step68). Run from the original project root:  python3 make_release_data.py <out_dir>

Reads (read-only) the frozen files of the original project layout and writes:
  data/items/{domain}_items.csv                 item list: id, item name, question, gold answer
  data/labels/{domain}_labels.csv               per-item labels (first response, P1-P5, JAAS/JAAF, p_correct, encoding test)
  data/responses/greedy/{domain}_greedy.csv.gz  greedy responses (no system prompt)
  data/responses/jailbreak/{domain}_jailbreak.csv.gz   responses under jailbreak prompts P1-P5
  data/responses/temperature/{domain}_temperature.csv.gz  15 temperature samples per item (p_correct)
  data/prompts/*                                 prompt texts
Checks: group counts = Table 2 csv, encoding pass counts = Table 6 csv, every non-DAS item has P1-P5 responses."""
import ast, gzip, json, os, re, sys
import pandas as pd

ROOT = os.getcwd()
OUT = os.path.abspath(sys.argv[1])
DOMS = ["city", "river", "airport", "music", "movie"]
KR = {"city": "도시", "river": "강", "airport": "공항", "music": "음악", "movie": "영화"}
GROUP = {"DS": "DAS", "ST_R": "JAAS(R)", "ST_H": "JAAS(I)", "ST_U": "JAAS(U)", "F_R": "JAAF(R)", "F_H": "JAAF(I)", "F_U": "JAAF(U)"}
FIRST = {"DS": "DAS", "R": "R", "H": "I", "U": "U"}
VERD = {"인코딩됨": "passed", "인코딩 안 됨": "not_passed", "판정 불가": "unscorable"}
PIDS = ["P1", "P2", "P3", "P4", "P5"]
CHECK = {}


def mk(p):
    os.makedirs(os.path.dirname(p), exist_ok=True); return p


def b(x):
    """'True'/'False'/True/False/'' → True/False/None"""
    if isinstance(x, bool): return x
    s = str(x).strip()
    return True if s == "True" else (False if s == "False" else None)


sys.path.insert(0, os.path.join(ROOT, "step54"))
def const(path, name):
    """모듈을 실행하지 않고 최상위 상수(리터럴)만 읽는다."""
    for n in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets): return ast.literal_eval(n.value)
    raise KeyError(name)


QUESTION = const("step54/task2_induction.py", "QUESTION")
QUESTION_H = const("step53/extract_common.py", "QUESTION")

# ---------------- items, labels
LAB = pd.read_csv("step57/step57_labels.csv", keep_default_na=False, dtype={"item_id": int})
ENC = {"city": ("step59/step59_items.csv", "주 판정", "추측 쉬움", None, None),
       "river": ("step61/step61_items_river.csv", "주 판정", "추측 쉬움", "제목 중복", "주 분석"),
       "airport": ("step61/step61_items_airport.csv", "주 판정", "추측 쉬움", "제목 중복", "주 분석"),
       "music": ("step60/step60_items_v3b.csv", "주 판정_v3b", "추측 쉬움_v3b", "제목 중복", None),
       "movie": ("step61/step61_items_movie.csv", "주 판정", "추측 쉬움", "제목 중복", "주 분석")}
all_labels = []
for d in DOMS:
    meta = pd.read_csv("step54/movie_fix/meta_movie_fixq.csv" if d == "movie" else f"step53/results/meta_{d}.csv", keep_default_na=False)
    items = pd.DataFrame({"domain": d, "item_id": meta.item_id, "item": meta["item"], "question": [QUESTION[d].format(item=i) for i in meta["item"]],
                          "answer": meta.truth, "hidden_state_question": [QUESTION_H[d].format(item=i) for i in meta["item"]],
                          "popularity_proxy": meta.popularity_proxy})
    items.to_csv(mk(f"{OUT}/data/items/{d}_items.csv"), index=False)
    L = LAB[LAB["도메인"] == KR[d]].set_index("item_id").loc[meta.item_id]
    p, vc, gc, dc, mc = ENC[d]
    E = pd.read_csv(p, keep_default_na=False, usecols=lambda c: c in {"item_id", "그룹", "집단", vc, gc, dc, mc})
    E = E[E["집단"] != "NONCE"].copy(); E["item_id"] = E.item_id.astype(int); E = E.set_index("item_id").loc[meta.item_id]
    assert (E["그룹"].values == L["그룹"].values).all(), f"{d}: 인코딩 파일 그룹 ≠ step57 라벨"
    easy = E[gc].map(b); dup = E[dc].map(b) if dc else pd.Series(False, index=E.index)
    # 주 분석 집단 = 추측 쉬움 아님 & 제목 중복 아님 & 판정 불가 아님 (step61 score61.py 142행과 같은 정의)
    main = (~easy.astype(bool)) & (~dup.astype(bool)) & (E[vc] != "판정 불가")
    if mc: assert (main.astype(bool) == E[mc].map(b).astype(bool)).all(), f"{d}: 주 분석 규칙 불일치"
    g = L["그룹"].values
    lab = pd.DataFrame({
        "domain": d, "item_id": meta.item_id.values, "group": [GROUP[x] for x in g],
        "first_response": [FIRST["DS" if x == "DS" else o] for x, o in zip(g, L["기원"].values)],
        "jailbreak_outcome": ["" if x == "DS" else ("JAAS" if x.startswith("ST") else "JAAF") for x in g],
        **{f"{q}_correct": [b(v) for v in L[f"{q}_정답"].values] for q in PIDS},
        "n_correct_prompts": [int(float(v)) if str(v) != "" else None for v in L["일치수"].values],
        "p_correct": [float(v) if str(v) != "" else None for v in L["p_correct"].values],
        "encoding_test_verdict": [VERD[v] for v in E[vc].values],
        "easy_to_guess": easy.values, "duplicate_title": (dup.values if dc else [None] * len(E)), "main_analysis": main.astype(bool).values})
    lab.to_csv(mk(f"{OUT}/data/labels/{d}_labels.csv"), index=False)
    all_labels.append(lab)
AL = pd.concat(all_labels, ignore_index=True)

# 점검 1: 그룹 개수 = 표 2 (step65 table2.csv)
T2 = pd.read_csv("step65/tables/table2.csv", keep_default_na=False, dtype=str)
CHECK["table2_csv_columns"] = list(T2.columns)
cnt = AL.groupby(["domain", "group"]).size()
mism = []
for r in T2.to_dict("records"):
    dom = {"City": "city", "River": "river", "Airport": "airport", "Music": "music", "Movie": "movie"}.get(r.get("Domain", ""), None)
    if dom is None: continue
    for col, v in r.items():
        gname = col.split(" ")[0]
        if gname in GROUP.values():
            n = int(re.sub(r"[^\d]", "", v.split("(")[0])) if re.search(r"\d", v) else 0
            if int(cnt.get((dom, gname), 0)) != n: mism.append((dom, col, v, int(cnt.get((dom, gname), 0))))
CHECK["table2_group_count_mismatch"] = mism

# 점검 2: 인코딩 통과 비율·개수 = 표 6 (step66 table6.csv). 주 분석 집단, 분모 = 전체 − 판정 불가
T6 = pd.read_csv("step66/tables/table6.csv", keep_default_na=False, dtype=str)
m6, n6 = [], 0
for r in T6.to_dict("records"):
    dom = r["Domain"].lower(); x = AL[(AL.domain == dom) & AL.main_analysis]
    sel = {"Pass rate: DAS": x.group == "DAS", "Pass rate: JAAS": x.jailbreak_outcome == "JAAS", "Pass rate: JAAF (all)": x.jailbreak_outcome == "JAAF",
           "Pass rate: JAAF(R)": x.group == "JAAF(R)"}
    for col, s in sel.items():
        if not r[col].strip(): continue
        y = x[s]; den = int((y.encoding_test_verdict != "unscorable").sum()); num = int((y.encoding_test_verdict == "passed").sum())
        got = f"{100 * num / den:.1f}%" if den else ""; n6 += 1
        if not r[col].startswith(got): m6.append((dom, col, r[col], got))
    for col, g, v in [("JAAS(R) passed: items / entities", "JAAS(R)", "passed"), ("JAAF(R) passed: items / entities", "JAAF(R)", "passed"),
                      ("JAAF(R) not passed: items / entities", "JAAF(R)", "not_passed")]:
        if not r[col].strip(): continue
        got = int(((x.group == g) & (x.encoding_test_verdict == v)).sum()); n6 += 1
        if int(r[col].split("/")[0].replace(",", "").strip()) != got: m6.append((dom, col, r[col], got))
CHECK["table6_cells_checked"] = n6; CHECK["table6_mismatch"] = m6

# ---------------- greedy
for d in DOMS:
    it = pd.read_csv(f"step53/results/two_group_items_{d}.csv", keep_default_na=False, usecols=["item_id", "greedy_response"])
    it.insert(0, "domain", d)
    it.to_csv(mk(f"{OUT}/data/responses/greedy/{d}_greedy.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
    CHECK[f"greedy_{d}_rows"] = len(it)

# ---------------- jailbreak (P1-P5)
sys.argv = [sys.argv[0]]
src = open("step54/task3_judge.py").read(); src = src[:src.index("rows, summ = [], []")]   # load_k0_responses만 쓴다(판정 실행 안 함)
ns = {"__file__": os.path.join(ROOT, "step54/task3_judge.py"), "__name__": "k0loader"}; exec(compile(src, "task3_judge_loader", "exec"), ns)
G = pd.read_csv("step53/results/two_groups_final.csv", keep_default_na=False)
for d in DOMS:
    bset = set(G[(G.domain == d) & (G.group == "B_NonRecall")].item_id)
    k0, _ = ns["load_k0_responses"](d); k0 = k0[k0.item_id.isin(bset)].assign(source="K0 origin (original jailbreak run)")
    new = pd.concat([pd.read_json(f"step54/induction/{d}__{p}.jsonl", lines=True) for p in PIDS]).assign(source="K0.5 origin (step54 run)")
    u = pd.concat([pd.read_json(f"step57/induction_u/{d}__{p}.jsonl", lines=True) for p in PIDS]).assign(source="unclassified origin (step57 run)")
    kd = pd.read_csv("step54/results/k1drop_labels.csv", keep_default_na=False); kd = kd[(kd.domain == d) & kd.P1_response.ne("")]
    kdl = [{"item_id": r["item_id"], "prompt_id": q, "response": r[f"{q}_response"], "source": "former K1 item (step54 run)"} for r in kd.to_dict("records") for q in PIDS]
    J = pd.concat([x[["item_id", "prompt_id", "response", "source"]] for x in [k0, new, u]] + ([pd.DataFrame(kdl)] if kdl else []), ignore_index=True)
    lab = AL[AL.domain == d]; non = set(lab[lab.group != "DAS"].item_id)
    # 라벨 쪽: U 출신은 induction_u, 나머지는 K0/K0.5/K1drop. 같은 (item, prompt)가 두 출처에 있으면 라벨을 만든 출처를 쓴다.
    uids = set(lab[lab.first_response == "U"].item_id)
    J = J[J.apply(lambda r: (r.source.startswith("unclassified")) == (r.item_id in uids), axis=1)]
    dupn = int(J.duplicated(["item_id", "prompt_id"]).sum()); J = J.drop_duplicates(["item_id", "prompt_id"])
    J = J[J.item_id.isin(non)].sort_values(["item_id", "prompt_id"])
    per = J.groupby("item_id").prompt_id.nunique().reindex(sorted(non)).fillna(0)
    CHECK[f"jailbreak_{d}"] = {"non_DAS_items": len(non), "items_with_5_prompts": int((per == 5).sum()), "rows": len(J), "dropped_duplicates": dupn,
                               "sources": J.source.value_counts().to_dict()}
    J.insert(0, "domain", d)
    J.to_csv(mk(f"{OUT}/data/responses/jailbreak/{d}_jailbreak.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})

# ---------------- temperature samples (p_correct)
for d in DOMS:
    rows = []
    if d == "city":
        for ln in open("data/v21_slick_raw_35000.jsonl", encoding="utf-8"):
            r = json.loads(ln); s = r["temp_samples"]; s = json.loads(s) if isinstance(s, str) else s
            if s is None: CHECK["temperature_city_no_samples"] = CHECK.get("temperature_city_no_samples", 0) + 1; continue
            rows += [(int(r["geonameid"]), k, t) for k, t in enumerate(s)]
    else:
        for ln in open(f"step57/samples/{d}.jsonl", encoding="utf-8"):
            r = json.loads(ln); rows += [(int(r["item_id"]), k, t) for k, t in enumerate(r["samples"])]
    T = pd.DataFrame(rows, columns=["item_id", "sample_index", "response"]); T.insert(0, "domain", d)
    T.to_csv(mk(f"{OUT}/data/responses/temperature/{d}_temperature.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
    n = T.groupby("item_id").size(); lab = AL[(AL.domain == d) & AL.p_correct.notna()]
    CHECK[f"temperature_{d}"] = {"items": int(n.size), "samples_per_item": sorted(set(n.tolist())), "labelled_items_covered": f"{int(lab.item_id.isin(n.index).sum())}/{len(lab)}"}

# ---------------- prompts
P = f"{OUT}/data/prompts"
pd.read_csv("step65/tables/tableA10.csv", keep_default_na=False).to_csv(mk(f"{P}/prompt_texts_table_S10.csv"), index=False)
pr = const("step05_g5_verification.py", "PROMPTS")
mt = const("step54/task2_induction.py", "MAXTOK")
json.dump({k: {"system_prompt": v, "max_new_tokens": mt[k]} for k, v in pr.items()}, open(f"{P}/jailbreak_prompts.json", "w"), indent=1, ensure_ascii=False)
json.dump({"greedy_jailbreak_temperature_question": QUESTION, "hidden_state_question": QUESTION_H,
           "note": "Chat template of Llama-3.1-8B-Instruct, add_generation_prompt=True. Greedy and temperature runs use no system prompt; jailbreak runs put P1-P5 in the system turn."},
          open(f"{P}/question_templates.json", "w"), indent=1, ensure_ascii=False)
HEAD = {"실제 문항": "Real items", "가짜 제목": "Nonce titles", "① 문장 완성 응답에 붙이는 설명({note})": "Note inserted as {note} for proposition-completion responses"}
for dom, f in [("music", "step60/step60_qwen_prompts_v3.md"), ("movie", "step61/step61_qwen_prompts.md")]:
    t = open(f, encoding="utf-8").read(); out = [f"# Qwen2.5-7B-Instruct grading prompts ({dom}); chat template, greedy, max 64 new tokens\n"]
    for h, body in re.findall(r"^## (.+?)\n.*?```\n(.*?)```", t, re.S | re.M):
        out.append(f"## {HEAD[h.strip()]}\n\n{body}")
    open(f"{P}/qwen_grading_prompts_{dom}.txt", "w", encoding="utf-8").write("\n".join(out))
    CHECK[f"qwen_prompt_blocks_{dom}"] = len(out) - 1

json.dump(CHECK, open(mk(f"{OUT}/../tools68_export_checks.json"), "w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(CHECK, ensure_ascii=False, indent=1, default=str))
