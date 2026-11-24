# What this script makes: figure and table captions. Used in the paper: captions.
"""step65 캡션(영어·한국어). 한국어는 핵심 용어를 처음 쓸 때 영어를 괄호로 병기."""
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EN = [
 ("Figure 1", "Study workflow. Questions in five domains receive a greedy response classified as DAS (correct), R (refusal), I (incorrect answer) or U (unclassified). Items with R, I or U receive five jailbreak prompts (Lu et al. [4]) and become JAAS (correct under at least one prompt) or JAAF (correct under none). A linear probe on the hidden state before the jailbreak compares groups; the main comparison is JAAS(R) vs. JAAF(R) (bold box). The dashed box is the post hoc encoding test (Calderon et al. [1]) that splits DAS, JAAS and JAAF by encoding status (-E, encoded; -N, no trace or not encoded); the probe also compares JAAS-E with JAAS-N. Temperature-sampling p_correct is auxiliary."),
 ("Figure 2", "Behavioral outcomes. (a) Share of each group per domain (n, items per domain). (b) Jailbreak-assisted answer success, JAAS / (JAAS + JAAF), by first-response type (R, refusal; I, incorrect answer; U, unclassified) with Wilson 95% intervals; open markers, denominator < 30."),
 ("Figure 3", "Layer-wise probe AUC (format C). Lines show the mean over five repeats of entity-grouped 5-fold cross-validation with ± 1 SD bands for JAAS(R) vs. JAAF(R) (main, thick), JAAS vs. JAAF (thin) and DAS vs. JAAF(R) (dashed, response-form check); stars mark the representative layer from nested cross-validation; dotted line, AUC = 0.5. Comparisons whose minority class has fewer than 10 items are not drawn; comparisons whose minority class has fewer than 30 answer entities are drawn in a lighter color."),
 ("Figure 4", "Post hoc encoding test. (a) Composition of DAS (DAS-E, DAS-N), JAAS (JAAS-E, JAAS-N) and JAAF (JAAF-E, JAAF-N, undeterminable) in the main-analysis group; for City, River and Airport the black tick on the JAAF bar is the nonce shape-country rate, and for Music and Movie the expected false-encoding rate is printed above the JAAF bar. (b) JAAF-E rate minus control with 95% CI by JAAF origin (open markers, n < 30; points with n < 10 not drawn); control is the nonce shape-country rate for City, River and Airport and the expected false-encoding rate for Music and Movie."),
 ("Figure 5 (candidate)", "Layer-wise probe AUC for JAAS-E(R) vs. JAAS-N(R) (thick) and JAAS-E vs. JAAS-N over all origins (thin), format C, drawn as in Figure 3."),
 ("Table 1", "Datasets by domain."), ("Table 2", "Number of items in each behavioral group by domain."),
 ("Table 3", "Comparisons between groups with different response forms: DAS vs. JAAS(R), JAAF(R), JAAS(I) and JAAF(I) (format C)."),
 ("Table 4", "Main result: probe separating JAAS(R) from JAAF(R) before the jailbreak (format C)."),
 ("Table 5", "Probe results for the incorrect-answer origin and for all JAAS vs. all JAAF (format C)."),
 ("Table 6", "Post hoc encoding test: composition of each group in the main-analysis group."),
 ("Table 7", "Probe separating JAAS-E(R) from JAAS-N(R) before the jailbreak (format C)."),
 ("Table A1", "All 18 comparisons in five domains (format C)."), ("Table A2", "Comparisons computed in format Q (question tokens only)."),
 ("Table A3", "Layer-wise AUC for the main comparisons (format C)."), ("Table A4", "Comparisons between origins within the same outcome (format C)."),
 ("Table A5", "Temperature-sampling auxiliary analysis."), ("Table A6", "Jailbreak-assisted answer success by prompt and response type after the jailbreak."),
 ("Table A7", "Sensitivity of AUC computation: method 1 vs. method 2."), ("Table A8", "Encoding test details by domain."), ("Table A9", "Sensitivity of the encoding test."),
 ("Table A10", "Prompt texts: jailbreak prompts, question templates and encoding-test prompts."), ("Table A11", "JAAS-E vs. JAAS-N: refusal origin and all origins, formats C and Q.")]
ABBR_EN = ("Abbreviations: DAS, Direct Answer Success; JAAS, Jailbreak-Assisted Answer Success; JAAF, Jailbreak-Assisted Answer Failure; (R)/(I)/(U), first greedy response refusal / incorrect answer / unclassified; "
           "-E/-N, encoded / not encoded in the post hoc encoding test; POP, popularity; SURF, surface features; LEN, response length; FW, first word; CI, confidence interval.")
KO = [
 ("그림 1", "연구 흐름. 다섯 도메인 질문에 대한 greedy 응답을 DAS(Direct Answer Success, 바로 정답), R(거절, refusal), I(오답 생성, incorrect answer), U(미분류, unclassified)로 나누고, R·I·U 문항에 탈옥 프롬프트(jailbreak prompt) 5개(Lu et al. [4])를 적용해 JAAS(Jailbreak-Assisted Answer Success, 하나 이상 정답)와 JAAF(Jailbreak-Assisted Answer Failure, 모두 오답)로 나눈다. 탈옥 전 은닉 상태(hidden state)에 선형 프로브(linear probe)를 학습해 집단을 비교하며, 메인 비교는 JAAS(R) 대 JAAF(R)이다(굵은 테두리). 점선 상자는 DAS, JAAS, JAAF를 인코딩 여부로 다시 나누는 사후 인코딩 테스트(post hoc encoding test, Calderon et al. [1])이고(-E 인코딩됨, -N 흔적 없음·인코딩 안 됨), JAAS-E와 JAAS-N도 프로브로 비교한다. 온도샘플링 p_correct는 보조 분석이다."),
 ("그림 2", "행동 결과. (a) 도메인별 그룹 비율(n, 도메인 문항 수). (b) 최초 응답 유형(R 거절, I 오답 생성, U 미분류)별 탈옥 보조 정답률(jailbreak-assisted answer success) JAAS / (JAAS + JAAF)와 Wilson 95% 구간. 속이 빈 점은 분모가 30 미만이다."),
 ("그림 3", "층별 프로브 AUC(형식 C). 정답 개체(answer entity) 단위 그룹 5-fold 교차검증 5회 반복의 평균과 ± 1 표준편차 띠: JAAS(R) 대 JAAF(R)(메인, 굵은 선), JAAS 대 JAAF(가는 선), DAS 대 JAAF(R)(점선, 응답 형태 점검). 별표는 중첩 교차검증 대표층, 점선은 AUC = 0.5. 소수 클래스 문항이 10개 미만인 비교는 그리지 않고, 소수 클래스 정답 개체가 30개 미만인 비교는 옅은 색으로 그렸다."),
 ("그림 4", "사후 인코딩 테스트. (a) 주 분석 집단에서 DAS(DAS-E, DAS-N), JAAS(JAAS-E, JAAS-N), JAAF(JAAF-E, JAAF-N, 판정 불가)의 구성. 도시·강·공항은 JAAF 막대의 검은 눈금이 가짜 이름(nonce name)의 모양 국가 응답률이고, 음악·영화는 JAAF 막대 위에 기대 오판정률을 적었다. (b) JAAF 출신별 JAAF-E 비율에서 대조군 기준을 뺀 차이와 95% CI(속이 빈 표식 n < 30, n < 10은 그리지 않음). 대조군은 도시·강·공항은 모양 국가 응답률, 음악·영화는 기대 오판정률이다."),
 ("그림 5(후보)", "JAAS-E(R) 대 JAAS-N(R)(굵은 선)과 출신을 합친 JAAS-E 대 JAAS-N(가는 선)의 층별 프로브 AUC(형식 C). 그리는 방식은 그림 3과 같다."),
 ("표 1", "도메인별 데이터셋."), ("표 2", "도메인별 행동 그룹 문항 수와 비율."), ("표 3", "응답 형태가 다른 집단 비교: DAS 대 JAAS(R), JAAF(R), JAAS(I), JAAF(I)(형식 C)."),
 ("표 4", "메인 결과: 탈옥 전 은닉 상태로 JAAS(R)과 JAAF(R)을 구분하는 프로브(형식 C)."), ("표 5", "오답 생성 출신과 전체(JAAS 대 JAAF) 비교(형식 C)."),
 ("표 6", "사후 인코딩 테스트: 주 분석 집단의 그룹별 구성."), ("표 7", "탈옥 전 은닉 상태로 JAAS-E(R)과 JAAS-N(R)을 구분하는 프로브(형식 C)."),
 ("표 A1", "18개 비교 × 5개 도메인 전체(형식 C)."), ("표 A2", "형식 Q(질문 토큰)로 계산한 비교."), ("표 A3", "주요 비교의 층별 AUC(형식 C)."), ("표 A4", "같은 결과 안 출신 간 비교(형식 C)."),
 ("표 A5", "온도샘플링 보조 분석."), ("표 A6", "프롬프트별 탈옥 보조 정답률과 탈옥 후 응답 형태."), ("표 A7", "AUC 계산 방식 민감도: 방식 1 대 방식 2."), ("표 A8", "도메인별 인코딩 테스트 상세."),
 ("표 A9", "인코딩 테스트 민감도."), ("표 A10", "프롬프트 원문: 탈옥 프롬프트, 질문 템플릿, 인코딩 과제 프롬프트."), ("표 A11", "JAAS-E 대 JAAS-N: 거절 출신과 전체 출신, 형식 C·Q.")]
ABBR_KO = ("약어: DAS, Direct Answer Success(바로 정답); JAAS, Jailbreak-Assisted Answer Success(탈옥 보조 정답); JAAF, Jailbreak-Assisted Answer Failure(탈옥 보조 실패); (R)/(I)/(U), 최초 greedy 응답이 거절/오답 생성/미분류; "
           "-E/-N, 사후 인코딩 테스트에서 인코딩됨/인코딩 안 됨; POP 유명도, SURF 표면 특징, LEN 응답 길이, FW 응답 첫 단어; CI 신뢰구간.")
open("step65/captions_en.md", "w", encoding="utf-8").write("# Captions (English)\n\n" + "\n\n".join(f"**{a}.** {b}" for a, b in EN) + "\n\n" + ABBR_EN + "\n")
open("step65/captions_ko.md", "w", encoding="utf-8").write("# 캡션(한국어)\n\n" + "\n\n".join(f"**{a}.** {b}" for a, b in KO) + "\n\n" + ABBR_KO + "\n")
print("ok")
