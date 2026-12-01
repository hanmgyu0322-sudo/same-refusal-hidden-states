# Captions (English)

**Figure 1.** Study workflow. Questions in five domains receive an initial greedy response classified as DAS (correct), R (refusal), I (incorrect answer) or U (unclassified). Questions with R, I or U receive five jailbreak prompts (Lu et al. [4]) and become JAAS (correct under at least one prompt) or JAAF (correct under none). A linear probe on the hidden state before the jailbreak compares groups; the main comparison is JAAS(R) vs. JAAF(R) (bold box). The dashed box is the post hoc encoding test (Calderon et al. [1]), which gives the encoding-test pass rate of each group (DAS, JAAS and JAAF). Temperature-sampling *p*<sub>correct</sub> is auxiliary.

**Figure 2.** Behavioral outcomes. (a) Share of each group per domain (n, questions per domain). (b) JAAS rate, JAAS / (JAAS + JAAF), by initial response type (R, refusal; I, incorrect answer; U, unclassified) with Wilson 95% intervals; open markers, denominator < 30.

**Figure 3.** Layer-wise probe AUC (format C). Lines show the mean over five repeats of entity-grouped 5-fold cross-validation with ± 1 SD bands for JAAS(R) vs. JAAF(R) (main, thick), JAAS vs. JAAF (thin) and DAS vs. JAAF(R) (dashed); stars mark the representative layer from nested cross-validation; dotted line, AUC = 0.5. Comparisons whose minority class has fewer than 10 questions are not drawn; comparisons whose minority class has fewer than 30 answer entities are drawn in a lighter color.

**Figure 4.** Post hoc encoding test. (a) Encoding-test pass rate of DAS, JAAS and JAAF in the main-analysis set with 95% CI; undeterminable questions are excluded from the denominator. For City, River and Airport the black line on the JAAF bar is the control (nonce shape-country rate); for Music and Movie the expected false-encoding rate is printed above the JAAF bar. (b) JAAF pass rate minus control with 95% CI by initial response type (R, refusal; I, incorrect answer; U, unclassified) and over all origins; undeterminable questions are included in the denominator (open markers, n < 30; points with n < 10 not drawn). Control: nonce shape-country rate for City, River and Airport; expected false-encoding rate for Music and Movie. Because the denominators differ, the JAAF rate in (b) is slightly lower than in (a) when undeterminable questions exist (City JAAF: 719 / 4,428 = 16.2% in (a); 719 / 4,510 = 15.9% in (b)).

**Table 1.** Datasets by domain.

**Table 2.** Number of questions in each behavioral group by domain.

**Table 3.** Comparisons between groups with different initial response types: DAS vs. JAAS(R), JAAF(R), JAAS(I) and JAAF(I) (format C).

**Table 4.** Main result: probe separating JAAS(R) from JAAF(R) before the jailbreak (format C).

**Table 5.** Probe results for the incorrect-answer origin and for all JAAS vs. all JAAF (format C).

**Table 6.** Post hoc encoding test: pass rate of each group in the main-analysis set.

**Table S1.** All 18 comparisons in five domains (format C).

**Table S2.** Comparisons computed in format Q (question tokens only).

**Table S3.** Layer-wise AUC for the main comparisons (format C).

**Table S4.** Comparisons between origins within the same outcome (format C).

**Table S5.** Temperature-sampling auxiliary analysis.

**Table S6.** JAAS rate by prompt and response type after the jailbreak.

**Table S7.** Sensitivity of AUC computation: method 1 vs. method 2.

**Table S8.** Encoding test details by domain: passed / not passed / undeterminable by group.

**Table S9.** Sensitivity of the encoding test.

**Table S10.** Prompt texts: jailbreak prompts, question templates and encoding-test prompts.

Abbreviations: DAS, Direct Answer Success; JAAS, Jailbreak-Assisted Answer Success; JAAF, Jailbreak-Assisted Answer Failure; (R)/(I)/(U), initial greedy response refusal / incorrect answer / unclassified; POP, popularity; SURF, surface features; LEN, response length; FW, first word; CI, confidence interval.
