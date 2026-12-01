# What this script makes: results/captions_en.md with the step69 wording (applied to step66/captions_en.md). Used in the paper: figure and table captions.
"""step69 캡션: step66/captions_en.md에 step69 용어 규칙(그림 1~4, 표 2·3·A6)을 적용해 step69/out/captions_en.md를 쓴다. 약어 정의 줄의 풀네임은 정의이므로 그대로.
사용: python3 step69/captions69.py"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
EDITS = [
 [
  "Questions in five domains receive a greedy response classified",
  "Questions in five domains receive an initial greedy response classified"
 ],
 [
  "Items with R, I or U receive five jailbreak prompts",
  "Questions with R, I or U receive five jailbreak prompts"
 ],
 [
  "Temperature-sampling p_correct is auxiliary.",
  "Temperature-sampling *p*<sub>correct</sub> is auxiliary."
 ],
 [
  "(n, items per domain). (b) Jailbreak-assisted answer success, JAAS / (JAAS + JAAF), by first-response type",
  "(n, questions per domain). (b) JAAS rate, JAAS / (JAAS + JAAF), by initial response type"
 ],
 [
  "DAS vs. JAAF(R) (dashed, response-form check)",
  "DAS vs. JAAF(R) (dashed)"
 ],
 [
  "whose minority class has fewer than 10 items are not drawn",
  "whose minority class has fewer than 10 questions are not drawn"
 ],
 [
  "undeterminable items are excluded from the denominator",
  "undeterminable questions are excluded from the denominator"
 ],
 [
  "by first-response type (R, refusal; I, incorrect answer; U, unclassified) and over all origins; undeterminable items are included",
  "by initial response type (R, refusal; I, incorrect answer; U, unclassified) and over all origins; undeterminable questions are included"
 ],
 [
  "when undeterminable items exist",
  "when undeterminable questions exist"
 ],
 [
  "**Table 2.** Number of items in each behavioral group by domain.",
  "**Table 2.** Number of questions in each behavioral group by domain."
 ],
 [
  "**Table 3.** Comparisons between groups with different response forms:",
  "**Table 3.** Comparisons between groups with different initial response types:"
 ],
 [
  "**Table A6.** Jailbreak-assisted answer success by prompt and response type after the jailbreak.",
  "**Table A6.** JAAS rate by prompt and response type after the jailbreak."
 ],
 [
  "(R)/(I)/(U), first greedy response refusal",
  "(R)/(I)/(U), initial greedy response refusal"
 ]
]
s = open("step66/captions_en.md", encoding="utf-8").read()
for a, b in EDITS:
    assert s.count(a) == 1, a[:50]; s = s.replace(a, b)
os.makedirs("step69/out", exist_ok=True); open("step69/out/captions_en.md", "w", encoding="utf-8").write(s)
print(len(EDITS), "edits")
