# What this script makes: final Figures 1-4 (step69 figures with updated reference numbers and wording in Figures 1 and 3; Figures 2 and 4 unchanged). Used in the paper: Figures 1-4.
"""step70 그림 1·3: step69/figs69.py를 그대로 실행하고, 저장 직전에 아래 글자만 바꾼다(글자 위치·크기·글꼴·데이터·배치는 그대로).
출력: step70/out/figures/fig1~4.png(600 dpi)·.pdf (그림 2·4는 step69와 같아야 함, 점검용). 사용: python3 step70/figs70.py"""
import os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
REPL = {"fig1": [("Lu et al. [4]", "Lu et al. [5]"), ("Calderon et al. [1]", "Calderon et al. [2]"), ("proposition completion", "sentence completion"),
                 ("Post hoc encoding test", "Post-hoc encoding test"), ("Main comparison", "Primary comparison")],
        "fig3": [("(main)", "(primary)")]}
SRC = open("step69/figs69.py", encoding="utf-8").read().replace('"step69/out/figures"', '"step70/out/figures"').replace('"step69/tmp"', '"step70/tmp"')
a = "def hook(fig, name):\n    from matplotlib.text import Text\n"
assert SRC.count(a) == 1
SRC = SRC.replace(a, a + "    for t in fig.findobj(Text):\n        s = t.get_text()\n        for x, y in REPL.get(name, []):\n            if x in s: s = s.replace(x, y); DONE.append({'fig': name, 'from': x, 'to': y})\n        t.set_text(s)\n")
DONE = []
exec(compile(SRC, "figs69(step70)", "exec"), {"__name__": "__main__", "__file__": os.path.abspath("step69/figs69.py"), "REPL": REPL, "DONE": DONE})
json.dump(DONE, open("step70/tmp/replacements.json", "w"), ensure_ascii=False, indent=1)
need = {(f, x) for f, v in REPL.items() for x, _ in v}; got = {(d["fig"], d["from"]) for d in DONE}
print("replacements:", len(DONE), "missing:", sorted(need - got))
