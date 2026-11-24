# What this script makes: final captions. Used in the paper: captions.
"""step66 캡션: step65 captions65.py의 목록에서 그림 1·4, 표 6·A8, 약어 줄만 바꾸고 표 7·A11·그림 5(후보)를 뺀다."""
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open("step65/captions65.py", encoding="utf-8").read(); src = src[:src.index('open("step65/captions_en.md"')]
ns = {"__file__": os.path.abspath("step65/captions65.py")}; exec(src.replace("os.chdir(", "(lambda *a: None)("), ns)
EN, KO = dict(ns["EN"]), dict(ns["KO"])

EN["Figure 1"] = EN["Figure 1"].replace(
    "The dashed box is the post hoc encoding test (Calderon et al. [1]) that splits DAS, JAAS and JAAF by encoding status (-E, encoded; -N, no trace or not encoded); the probe also compares JAAS-E with JAAS-N. ",
    "The dashed box is the post hoc encoding test (Calderon et al. [1]), which gives the encoding-test pass rate of each group (DAS, JAAS and JAAF). ")
KO["그림 1"] = KO["그림 1"].replace(
    "점선 상자는 DAS, JAAS, JAAF를 인코딩 여부로 다시 나누는 사후 인코딩 테스트(post hoc encoding test, Calderon et al. [1])이고(-E 인코딩됨, -N 흔적 없음·인코딩 안 됨), JAAS-E와 JAAS-N도 프로브로 비교한다. 온도샘플링 p_correct는 보조 분석이다.",
    "점선 상자는 DAS, JAAS, JAAF 각 집단의 인코딩 테스트 통과 비율을 확인한 사후 인코딩 테스트(post hoc encoding test, Calderon et al. [1])이다. 온도샘플링 p_correct는 보조 분석이다.")
EN["Figure 4"] = ("Post hoc encoding test. (a) Encoding-test pass rate of DAS, JAAS and JAAF in the main-analysis set with 95% CI; undeterminable items are excluded from the denominator. "
                  "For City, River and Airport the black line on the JAAF bar is the control (nonce shape-country rate); for Music and Movie the expected false-encoding rate is printed above the JAAF bar. "
                  "(b) JAAF pass rate minus control with 95% CI by first-response type (R, refusal; I, incorrect answer; U, unclassified) and over all origins; undeterminable items are included in the denominator "
                  "(open markers, n < 30; points with n < 10 not drawn). Control: nonce shape-country rate for City, River and Airport; expected false-encoding rate for Music and Movie. "
                  "Because the denominators differ, the JAAF rate in (b) is slightly lower than in (a) when undeterminable items exist (City JAAF: 719 / 4,428 = 16.2% in (a); 719 / 4,510 = 15.9% in (b)).")
KO["그림 4"] = ("사후 인코딩 테스트. (a) 주 분석 집단에서 DAS, JAAS, JAAF의 인코딩 테스트 통과 비율(pass rate)과 95% CI. 판정 불가 문항은 분모에서 뺐다. "
                "도시·강·공항은 JAAF 막대의 검은 가로선이 대조군(가짜 이름(nonce name)의 모양 국가 응답률)이고, 음악·영화는 JAAF 막대 위에 기대 오판정률을 적었다. "
                "(b) 최초 응답 유형(R 거절, I 오답 생성, U 미분류)별과 출신 전체의 JAAF 통과 비율 − 대조군과 95% CI. 판정 불가 문항을 분모에 넣었다(속이 빈 표식 n < 30, n < 10은 그리지 않음). "
                "대조군은 도시·강·공항은 모양 국가 응답률, 음악·영화는 기대 오판정률이다. "
                "두 패널은 분모가 달라, 판정 불가 문항이 있으면 (b)의 JAAF 비율이 (a)보다 조금 낮다(도시 JAAF: (a) 719 / 4,428 = 16.2%, (b) 719 / 4,510 = 15.9%).")
EN["Table 6"] = "Post hoc encoding test: pass rate of each group in the main-analysis set."
KO["표 6"] = "사후 인코딩 테스트: 주 분석 집단의 그룹별 통과 비율."
EN["Table A8"] = "Encoding test details by domain: passed / not passed / undeterminable by group."
KO["표 A8"] = "도메인별 인코딩 테스트 상세: 그룹별 통과 / 통과 못 함 / 판정 불가."
for k in ["Table 7", "Table A11", "Figure 5 (candidate)"]: del EN[k]
for k in ["표 7", "표 A11", "그림 5(후보)"]: del KO[k]
ABBR_EN = ns["ABBR_EN"].replace("-E/-N, encoded / not encoded in the post hoc encoding test; ", ""); assert ABBR_EN != ns["ABBR_EN"]
ABBR_KO = ns["ABBR_KO"].replace("-E/-N, 사후 인코딩 테스트에서 인코딩됨/인코딩 안 됨; ", ""); assert ABBR_KO != ns["ABBR_KO"]
for d in (EN, KO):
    for k, v in d.items(): assert not any(x in v for x in ["DAS-E", "DAS-N", "JAAS-E", "JAAS-N", "JAAF-E", "JAAF-N", "encoded;"]), k
os.makedirs("step66", exist_ok=True)
open("step66/captions_en.md", "w", encoding="utf-8").write("# Captions (English)\n\n" + "\n\n".join(f"**{a}.** {b}" for a, b in EN.items()) + "\n\n" + ABBR_EN + "\n")
open("step66/captions_ko.md", "w", encoding="utf-8").write("# 캡션(한국어)\n\n" + "\n\n".join(f"**{a}.** {b}" for a, b in KO.items()) + "\n\n" + ABBR_KO + "\n")
print("ok")
