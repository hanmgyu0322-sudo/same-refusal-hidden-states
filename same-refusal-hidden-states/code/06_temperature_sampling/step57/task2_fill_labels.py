# What this script makes: writes p_correct into step57_labels.csv. Used in the paper: Table S5.
"""step57 작업2 마무리: step57_labels.csv의 p_correct 열만 채우고(DS는 비움) 다시 동결. 다른 열이 한 칸도 바뀌지 않았는지 확인한다.
이전 해시는 step57/step57_labels_v0.sha256으로 보존."""
import hashlib, os, shutil, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib57 as L  # noqa: E402
L.check_label_hash()
old = pd.read_csv(L.LABELS, dtype=str, keep_default_na=False)
P = pd.read_csv("step57/results/pcorrect.csv")
P["도메인"] = P.domain.map(L.KR)
assert not P.duplicated(["도메인", "item_id"]).any() and (P.n_samples == 15).all()
key = old["도메인"] + "|" + old["item_id"]
pm = dict(zip(P["도메인"] + "|" + P.item_id.astype(str), P.p_correct))
nonds = old["그룹"] != "DS"
assert set(key[nonds]) == set(pm), "p_correct 대상 집합 불일치"
new = old.copy()
new["p_correct"] = [repr(float(pm[k])) if k in pm else "" for k in key]
assert (new.drop(columns="p_correct") == old.drop(columns="p_correct")).all().all()
assert (new.loc[~nonds, "p_correct"] == "").all()
if not os.path.exists("step57/step57_labels_v0.sha256"):
    shutil.copy(L.LABEL_SHA, "step57/step57_labels_v0.sha256")
os.chmod(L.LABELS, 0o644)
new.to_csv(L.LABELS, index=False, encoding="utf-8-sig"); os.chmod(L.LABELS, 0o444)
h = hashlib.sha256(open(L.LABELS, "rb").read()).hexdigest()
open(L.LABEL_SHA, "w").write(f"{h}  {L.LABELS}\n")
chk = pd.read_csv(L.LABELS, keep_default_na=False, na_values=[""])
assert np.isfinite(pd.to_numeric(chk.loc[chk["그룹"] != "DS", "p_correct"])).all()
L.progress(f"작업2 라벨 파일 p_correct 기록 완료, 재동결 SHA256 {h[:16]}… (이전 해시는 step57_labels_v0.sha256)")
