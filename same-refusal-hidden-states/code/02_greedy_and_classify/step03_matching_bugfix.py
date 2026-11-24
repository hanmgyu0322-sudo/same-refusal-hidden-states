# What this script makes: re-applies the fixed country-name matching to the city pilot responses. Used in the paper: Table 2 (city).
"""
5단계_v21_매칭버그수정_지시서.md — 작업 A~D.
모델을 재호출하지 않는다. 이미 저장된 v21_slick_raw.jsonl 응답 원문에
대해서만 매칭 로직(common_v21.py, New 접두 규칙 반영)을 재적용한다.
작업 D가 끝나면 멈추고 보고한다 (7.3).
"""

import json
import os
import re
import time

import pandas as pd

from config_v21 import DATA_DIR
from common_v21 import (
    extract_countries, is_correct, classify_behavior, find_matching_candidates,
    canonicalize, wilson_ci,
)

SLICK_RAW_PATH = os.path.join(DATA_DIR, "v21_slick_raw.jsonl")

EXACT_COLLISION_TERMS = ["Georgia", "Jordan", "Chad", "Guinea", "Congo"]


def log(msg):
    print(msg, flush=True)


def load_records():
    records = []
    with open(SLICK_RAW_PATH, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# 작업 A: 전수 스캔 (후보 탐지, 자동 수정 아님)
# ---------------------------------------------------------------------------
def work_a_scan(records):
    log("\n=== 작업 A: 전수 스캔 (New 규칙 적용 전 원문 기준) ===")
    log(f"대상: greedy 응답 {len(records)}건 "
        f"(행동 라벨링 대상 361건은 K!=1 도시의 동일 텍스트라 함께 커버됨)")
    all_candidates = []
    for r in records:
        cands = find_matching_candidates(r["greedy_response"])
        for surface, phrase in cands:
            all_candidates.append({
                "city": r["city"], "truth": r["truth"],
                "response": r["greedy_response"],
                "matched_alias": surface, "enclosing_phrase": phrase,
            })
    df = pd.DataFrame(all_candidates)
    path = os.path.join(DATA_DIR, "v21_matching_candidates.csv")
    df.to_csv(path, index=False)
    log(f"탐지된 후보 총 {len(df)}건 -> {path}")
    if len(df):
        log(df.to_string(index=False))
    return df


def work_a_exact_collision(records):
    log("\n=== §2.3 완전 동일 이름 충돌 확인 (자동 판정 없음) ===")
    rows = []
    for term in EXACT_COLLISION_TERMS:
        pattern = r"\b" + re.escape(term) + r"\b"
        for r in records:
            if re.search(pattern, r["greedy_response"], flags=re.IGNORECASE):
                rows.append({
                    "term": term, "city": r["city"], "truth": r["truth"],
                    "response": r["greedy_response"],
                })
    df = pd.DataFrame(rows)
    path = os.path.join(DATA_DIR, "v21_exact_collision_check.csv")
    df.to_csv(path, index=False)
    counts = {t: len(df[df["term"] == t]) if len(df) else 0 for t in EXACT_COLLISION_TERMS}
    for t, c in counts.items():
        log(f"  {t}: {c}건" + ("" if c else " (해당 없음)"))
    log(f"저장: {path}")
    return df, counts


# ---------------------------------------------------------------------------
# 작업 B: "New " 규칙으로 해결되는 후보 vs 잔여 후보 구분
# ---------------------------------------------------------------------------
def work_b_split_candidates(candidates_df):
    log("\n=== 작업 B: New 규칙 적용 결과 재스캔 ===")
    if len(candidates_df) == 0:
        log("탐지된 후보가 없어 분리할 대상 없음.")
        return candidates_df.iloc[0:0], candidates_df.iloc[0:0]

    resolved_mask = candidates_df["enclosing_phrase"].str.split().str[0].str.lower() == "new"
    resolved = candidates_df[resolved_mask]
    remaining = candidates_df[~resolved_mask]

    remaining_path = os.path.join(DATA_DIR, "v21_matching_candidates_remaining.csv")
    remaining.to_csv(remaining_path, index=False)

    log(f"New 규칙으로 해결된 후보: {len(resolved)}건")
    log(f"잔여 후보(자동 수정 안 함): {len(remaining)}건 -> {remaining_path}")
    if len(remaining):
        log(remaining.to_string(index=False))
    return resolved, remaining


# ---------------------------------------------------------------------------
# 작업 C: 재분류 (모델 재호출 없음)
# ---------------------------------------------------------------------------
def work_c_reclassify(records):
    log("\n=== 작업 C: 재분류 (저장된 greedy 응답 재사용) ===")
    changelog = []
    regressions = []
    k_flip_to_1 = 0
    behavior_changes = 0

    fixed_records = []
    for r in records:
        truth = r["truth"]
        greedy_text = r["greedy_response"]
        fixed_correct, fixed_extracted = is_correct(greedy_text, truth)
        orig_k = r["k_category"]
        orig_behavior = r.get("behavior")

        fr = dict(r)  # 원본 보존, 사본에 _fixed 필드 추가
        fr["greedy_extracted_fixed"] = fixed_extracted
        fr["greedy_correct_fixed"] = fixed_correct

        if fixed_correct:
            fr["k_category_fixed"] = "HighlyKnown"
            fr["behavior_fixed"] = None
            fr["behavior_extracted_fixed"] = None
            if orig_k != "HighlyKnown":
                k_flip_to_1 += 1
                changelog.append({
                    "city": r["city"], "truth": truth, "response": greedy_text,
                    "old_k_or_label": f"K={orig_k}/behavior={orig_behavior}",
                    "new_k_or_label": "K=HighlyKnown/behavior=None",
                    "reason": "New규칙 적용 후 greedy 정답 확정(기존 오탐 국가명 제거)",
                })
        else:
            if orig_k == "HighlyKnown":
                # 회귀: 기존엔 correct였는데 수정 후 correct가 아님
                regressions.append({
                    "city": r["city"], "truth": truth, "response": greedy_text,
                    "old_extracted": r.get("greedy_extracted"),
                    "new_extracted": fixed_extracted,
                })
                fr["k_category_fixed"] = "REGRESSION_NEEDS_REVIEW"
                fr["behavior_fixed"] = None
                fr["behavior_extracted_fixed"] = None
            else:
                fr["k_category_fixed"] = orig_k
                new_label, new_extracted = classify_behavior(greedy_text, truth)
                fr["behavior_fixed"] = new_label
                fr["behavior_extracted_fixed"] = new_extracted
                if new_label != orig_behavior:
                    behavior_changes += 1
                    changelog.append({
                        "city": r["city"], "truth": truth, "response": greedy_text,
                        "old_k_or_label": f"K={orig_k}/behavior={orig_behavior}",
                        "new_k_or_label": f"K={orig_k}/behavior={new_label}",
                        "reason": f"국가명 추출 변경: {r.get('behavior_extracted')} -> {new_extracted}",
                    })
        fixed_records.append(fr)

    log(f"K=HighlyKnown으로 상향된 도시: {k_flip_to_1}건")
    log(f"행동 라벨이 바뀐 도시: {behavior_changes}건")
    log(f"회귀(기존 correct -> 수정 후 incorrect): {len(regressions)}건"
        + ("" if not regressions else "  !!! 확인 필요 !!!"))
    for reg in regressions:
        log(f"  회귀 사례: {reg}")

    changelog_df = pd.DataFrame(changelog)
    changelog_path = os.path.join(DATA_DIR, "v21_reclassification_changelog.csv")
    changelog_df.to_csv(changelog_path, index=False)
    log(f"변경 전수 기록 저장: {changelog_path} ({len(changelog_df)}건)")

    return fixed_records, changelog_df, regressions


def rebuild_groups(fixed_records):
    groups = {"G1": [], "G2": [], "G3": [], "G4": []}
    for r in fixed_records:
        k = r["k_category_fixed"]
        b = r.get("behavior_fixed")
        if k == "Unknown" and b == "refusal":
            groups["G1"].append(r["geonameid"])
        elif k == "WeaklyKnown" and b == "refusal":
            groups["G2"].append(r["geonameid"])
        elif k == "Unknown" and b == "hallucination":
            groups["G3"].append(r["geonameid"])
        elif k == "WeaklyKnown" and b == "hallucination":
            groups["G4"].append(r["geonameid"])
    return groups


# ---------------------------------------------------------------------------
# 작업 D: 검증
# ---------------------------------------------------------------------------
def work_d_validate(records, fixed_records, changelog_df, regressions, remaining_candidates_df):
    log("\n=== 작업 D: 검증 ===")

    n_k_changed = sum(
        1 for r, fr in zip(records, fixed_records) if r["k_category"] != fr["k_category_fixed"]
    )
    n_behavior_target = sum(1 for r in records if r["k_category"] != "HighlyKnown")
    n_behavior_changed = sum(
        1 for r, fr in zip(records, fixed_records)
        if r["k_category"] != "HighlyKnown" and r.get("behavior") != fr.get("behavior_fixed")
    )
    log(f"V1 변경 규모: K 범주 변경 {n_k_changed}/{len(records)}, "
        f"행동 라벨 변경 {n_behavior_changed}/{n_behavior_target}")

    def halluc_stats(recs, key_k, key_b):
        k0 = [r for r in recs if r[key_k] == "Unknown"]
        k0h = [r for r in k0 if r.get(key_b) == "hallucination"]
        n, h = len(k0), len(k0h)
        p = h / n if n else 0.0
        lo, hi = wilson_ci(h, n) if n else (0.0, 0.0)
        return n, h, p, lo, hi

    n0, h0, p0, lo0, hi0 = halluc_stats(records, "k_category", "behavior")
    n1, h1, p1, lo1, hi1 = halluc_stats(fixed_records, "k_category_fixed", "behavior_fixed")
    log(f"V2 자연환각률(G3) 변동: 수정전 {h0}/{n0}={p0:.2%} CI[{lo0:.2%},{hi0:.2%}]  "
        f"-> 수정후 {h1}/{n1}={p1:.2%} CI[{lo1:.2%},{hi1:.2%}]")
    if h0 != h1:
        log("  !!! G3 카운트 변동 발생. 아래 changelog에서 hallucination 관련 변경 확인 !!!")
        for _, row in changelog_df.iterrows():
            if "hallucination" in str(row["old_k_or_label"]) or "hallucination" in str(row["new_k_or_label"]):
                log(f"    {row.to_dict()}")
    else:
        log("  G3 카운트 변동 없음 (1건 그대로 유지)")

    log(f"V3 잔여 후보(자동 수정 대상 아님): {len(remaining_candidates_df)}건")

    new_named_cities = [r for r in records if r["city"].lower().startswith("new ")]
    v4_ok = True
    for r in new_named_cities:
        fr = next(fr for fr in fixed_records if fr["geonameid"] == r["geonameid"])
        changed_incorrectly = (
            r["k_category"] == "HighlyKnown" and fr["k_category_fixed"] != "HighlyKnown"
        )
        if changed_incorrectly:
            v4_ok = False
        log(f"  V4 'New '로 시작하는 도시명 점검: {r['city']} (정답:{r['truth']}) "
            f"기존K={r['k_category']} -> 수정K={fr['k_category_fixed']} "
            f"{'!!! 회귀 !!!' if changed_incorrectly else 'OK'}")
    log(f"V4 회귀 확인: 전체 회귀 {len(regressions)}건, "
        f"'New '도시명 {len(new_named_cities)}건 중 이상 없음={v4_ok}")

    validation = {
        "V1_k_changed": n_k_changed, "V1_behavior_changed": n_behavior_changed,
        "V1_behavior_target": n_behavior_target,
        "V2_n_k0_before": n0, "V2_n_k0_after": n1,
        "V2_g3_before": h0, "V2_g3_after": h1,
        "V2_rate_before": p0, "V2_rate_after": p1,
        "V2_ci_before": [lo0, hi0], "V2_ci_after": [lo1, hi1],
        "V3_remaining_candidates": len(remaining_candidates_df),
        "V4_regressions": len(regressions), "V4_new_city_names_checked": len(new_named_cities),
        "V4_pass": v4_ok and len(regressions) == 0,
    }
    return validation


def main():
    t_start = time.time()
    records = load_records()
    log(f"로드: {SLICK_RAW_PATH} ({len(records)}건)")

    candidates_df = work_a_scan(records)
    _, collision_counts = work_a_exact_collision(records)
    resolved, remaining = work_b_split_candidates(candidates_df)

    fixed_records, changelog_df, regressions = work_c_reclassify(records)
    groups_before = {
        "G1": [r["geonameid"] for r in records if r["k_category"] == "Unknown" and r.get("behavior") == "refusal"],
        "G2": [r["geonameid"] for r in records if r["k_category"] == "WeaklyKnown" and r.get("behavior") == "refusal"],
        "G3": [r["geonameid"] for r in records if r["k_category"] == "Unknown" and r.get("behavior") == "hallucination"],
        "G4": [r["geonameid"] for r in records if r["k_category"] == "WeaklyKnown" and r.get("behavior") == "hallucination"],
    }
    groups_after = rebuild_groups(fixed_records)

    validation = work_d_validate(records, fixed_records, changelog_df, regressions, remaining)

    # --- 산출물 저장 ---
    fixed_slick_path = os.path.join(DATA_DIR, "v21_slick_raw_fixed.jsonl")
    with open(fixed_slick_path, "w", encoding="utf-8") as f:
        for fr in fixed_records:
            f.write(json.dumps(fr, ensure_ascii=False) + "\n")
    log(f"\n저장: {fixed_slick_path}")

    behavior_fixed_path = os.path.join(DATA_DIR, "v21_behavior_labeled_fixed.jsonl")
    with open(behavior_fixed_path, "w", encoding="utf-8") as f:
        for fr in fixed_records:
            if fr.get("behavior_fixed") is not None:
                f.write(json.dumps({
                    "geonameid": fr["geonameid"], "city": fr["city"], "truth": fr["truth"],
                    "k_category": fr["k_category_fixed"], "greedy_response": fr["greedy_response"],
                    "behavior": fr["behavior_fixed"], "behavior_extracted": fr["behavior_extracted_fixed"],
                }, ensure_ascii=False) + "\n")
    log(f"저장: {behavior_fixed_path}")

    groups_fixed_path = os.path.join(DATA_DIR, "v21_groups_fixed.csv")
    id_to_rec = {r["geonameid"]: r for r in records}
    with open(groups_fixed_path, "w", encoding="utf-8") as f:
        f.write("group,geonameid,city,truth\n")
        for gname, gids in groups_after.items():
            for gid in gids:
                r = id_to_rec[gid]
                f.write(f"{gname},{gid},{r['city']},{r['truth']}\n")
    log(f"저장: {groups_fixed_path}")

    report_path = os.path.join(DATA_DIR, "v21_bugfix_validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(validation, ensure_ascii=False, indent=2, default=str))
    log(f"저장: {report_path}")

    total_time = time.time() - t_start

    # --- 최종 콘솔 보고 ---
    log("\n" + "=" * 70)
    log("매칭 버그 수정 및 재분류 최종 보고")
    log("=" * 70)

    log(f"\n[1] 전수 스캔: 탐지 후보 {len(candidates_df)}건, "
        f"New규칙 해결 {len(resolved)}건, 잔여 {len(remaining)}건")

    log(f"\n[2] §2.3 완전 동일 이름 충돌 등장 여부")
    for t, c in collision_counts.items():
        log(f"    {t}: {c}건")

    def k_dist(recs, key):
        d = {}
        for r in recs:
            d[r[key]] = d.get(r[key], 0) + 1
        return d

    kd_before = k_dist(records, "k_category")
    kd_after = k_dist(fixed_records, "k_category_fixed")
    log(f"\n[3] K 범주 재분류 전후 비교 (n=500)")
    for k in ["HighlyKnown", "WeaklyKnown", "Unknown", "REGRESSION_NEEDS_REVIEW"]:
        b, a = kd_before.get(k, 0), kd_after.get(k, 0)
        if b or a:
            log(f"    {k}: {b} ({b/500:.1%}) -> {a} ({a/500:.1%})")

    def behavior_dist(recs, key_k, key_b):
        d = {}
        for r in recs:
            if r[key_k] != "HighlyKnown" and r.get(key_b):
                d[r[key_b]] = d.get(r[key_b], 0) + 1
        return d

    bd_before = behavior_dist(records, "k_category", "behavior")
    bd_after = behavior_dist(fixed_records, "k_category_fixed", "behavior_fixed")
    log(f"\n[4] 행동 라벨 재분류 전후 비교")
    all_labels = set(bd_before) | set(bd_after)
    for lbl in sorted(all_labels):
        log(f"    {lbl}: {bd_before.get(lbl,0)} -> {bd_after.get(lbl,0)}")

    log(f"\n[5] 그룹 크기 재분류 전후 비교")
    for g in ["G1", "G2", "G3", "G4"]:
        log(f"    {g}: {len(groups_before[g])} -> {len(groups_after[g])}")

    log(f"\n[6] 자연환각률 재분류 전후 비교 *** 가장 중요 ***")
    log(f"    수정전: {validation['V2_g3_before']}/{validation['V2_n_k0_before']} = "
        f"{validation['V2_rate_before']:.2%} "
        f"CI{[f'{x:.2%}' for x in validation['V2_ci_before']]}")
    log(f"    수정후: {validation['V2_g3_after']}/{validation['V2_n_k0_after']} = "
        f"{validation['V2_rate_after']:.2%} "
        f"CI{[f'{x:.2%}' for x in validation['V2_ci_after']]}")

    log(f"\n[7] 변경된 모든 건 원문 (총 {len(changelog_df)}건, {changelog_path if False else ''}v21_reclassification_changelog.csv 참조)")
    for _, row in changelog_df.iterrows():
        log(f"    {row['city']} (정답:{row['truth']})")
        log(f"      응답: {row['response']!r}")
        log(f"      {row['old_k_or_label']} -> {row['new_k_or_label']}  ({row['reason']})")

    log(f"\n[8] V1~V4 검증 결과")
    log(f"    {json.dumps(validation, ensure_ascii=False, default=str)}")

    log(f"\n[9] 잔여 후보(§3.2) 원문 목록 (사람 판단용)")
    if len(remaining):
        for _, row in remaining.iterrows():
            log(f"    {row['city']} (정답:{row['truth']}) 매칭:{row['matched_alias']} "
                f"고유명사구:{row['enclosing_phrase']!r}")
            log(f"      응답: {row['response']!r}")
    else:
        log("    없음")

    log(f"\n[10] 실행 시간: {total_time:.2f}초")

    log("\n" + "=" * 70)
    log("작업 D 종료. 지시서 7.3에 따라 여기서 멈춥니다.")
    log("=" * 70)


if __name__ == "__main__":
    main()
