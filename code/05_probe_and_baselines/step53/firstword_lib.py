# What this script makes: first-word-only baseline (FW). Used in the paper: baseline FW in Tables 3-5, S1-S4.
"""응답 첫 단어 단독 베이스라인(c1c2_length_check.py와 같은 함수)."""
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def first_word(t):
    m = re.search(r"[A-Za-z0-9']+", str(t))
    return m.group(0).lower() if m else "<none>"


def first_word_auc(words, y, g):
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260827).split(np.zeros(len(y)), y, g):
        vc = pd.Series(words[tr]).value_counts()
        vocab = {w: i for i, w in enumerate(vc[vc >= 2].index)}
        def enc(ws):
            M = np.zeros((len(ws), len(vocab) + 1))
            for r, w in enumerate(ws):
                M[r, vocab.get(w, len(vocab))] = 1
            return M
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(enc(words[tr]), y[tr])
        oof[te] = m.predict_proba(enc(words[te]))[:, 1]
    return float(roc_auc_score(y, oof))


