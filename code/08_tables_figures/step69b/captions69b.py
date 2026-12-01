# What this script makes: results/captions_en.md (step69 wording, supplementary tables numbered S1-S10). Used in the paper: figure and table captions.
"""step69b 캡션: step69/out/captions_en.md(step69 용어)에서 부록 표 번호 A1–A10을 보충 표 S1–S10으로 바꾼다(머리와 본문 교차 참조 모두). 약어 정의 줄은 그대로.
출력: step69b/out/captions_en.md. 사용: python3 step69b/captions69b.py"""
import os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
s = open("step69/out/captions_en.md", encoding="utf-8").read()
s, n = re.subn(r"\bTable(s?) A(\d+)\b", r"Table\1 S\2", s)
s, m = re.subn(r"\b(Tables? S\d+(?:, | and |–))A(\d+)\b", r"\1S\2", s)   # 'Tables A1 and A2' 같은 이어진 번호
os.makedirs("step69b/out", exist_ok=True); open("step69b/out/captions_en.md", "w", encoding="utf-8").write(s)
print("replaced", n + m, "; remaining 'Table A':", len(re.findall(r"Table A", s)))
