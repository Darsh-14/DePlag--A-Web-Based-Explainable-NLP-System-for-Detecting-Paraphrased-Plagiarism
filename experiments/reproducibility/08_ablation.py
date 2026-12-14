"""In-domain ablations on the verified 10k test split (no new model inference needed).

A. Component ablation: does adding lexical (Jaccard, TF-IDF) or bi-encoder (SBERT) signals to the
   cross-encoder help? 5-fold stratified CV logistic-regression stacking on the test set, McNemar vs
   'RoBERTa only' (same CV protocol).
B. Robustness by input length (word-count quartiles of the pair).
C. Calibration: reliability (10 bins) and expected calibration error of the RoBERTa probability.
Outputs: results/abl_*.csv
"""
import os, re
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, brier_score_loss

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
D, R, C = (os.path.join(HERE, x) for x in ("data", "results", "cache"))
rd = lambda n: pd.read_csv(os.path.join(D, n), keep_default_na=False)
test, train = rd("test_with_roberta.csv"), rd("train_pairs.csv")
y, rp = test.label.values, test.roberta_proba.values
sb = np.load(os.path.join(C, "test_deplag_brain.npy"))


def words(t): return set(re.findall(r"[a-z0-9]+", str(t).lower()))
jac = np.array([len(words(a) & words(b)) / max(len(words(a) | words(b)), 1) for a, b in zip(test.text_a, test.text_b)])
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
tf.fit(pd.concat([train.text_a, train.text_b]).sample(100000, random_state=SEED))
tfc = np.asarray(tf.transform(test.text_a).multiply(tf.transform(test.text_b)).sum(1)).ravel()
logit = np.log(np.clip(rp, 1e-6, 1 - 1e-6) / np.clip(1 - rp, 1e-6, 1))

# ---------- A ----------
feats = {"RoBERTa cross-encoder only": [logit], "+ Jaccard": [logit, jac], "+ TF-IDF cosine": [logit, tfc],
         "+ SBERT cosine": [logit, sb], "+ Jaccard + TF-IDF + SBERT": [logit, jac, tfc, sb],
         "No cross-encoder (Jaccard + TF-IDF + SBERT)": [jac, tfc, sb], "SBERT cosine only": [sb], "Jaccard only": [jac]}
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows, base = [], None
for name, f in feats.items():
    X = np.c_[tuple(f)]
    pr = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=skf, method="predict_proba")[:, 1]
    p = (pr >= 0.5).astype(int)
    if base is None:
        base = p
    b10, b01 = int(((base == y) & (p != y)).sum()), int(((base != y) & (p == y)).sum())
    rows.append(dict(configuration=name, accuracy=accuracy_score(y, p), f1=f1_score(y, p), mcc=matthews_corrcoef(y, p),
                     auc=roc_auc_score(y, pr), base_only_correct=b10, config_only_correct=b01,
                     mcnemar_p_vs_base=binomtest(min(b10, b01), b10 + b01, 0.5).pvalue if b10 + b01 else 1.0))
pd.DataFrame(rows).round(4).to_csv(os.path.join(R, "abl_components.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string())

# ---------- B ----------
wl = test.text_a.str.split().str.len() + test.text_b.str.split().str.len()
q = pd.qcut(wl, 4, labels=False, duplicates="drop")
pred = (rp >= 0.435).astype(int)
lb = []
for k in sorted(q.unique()):
    m = (q == k).values
    lb.append(dict(quartile=int(k) + 1, words_min=int(wl[m].min()), words_max=int(wl[m].max()), n=int(m.sum()),
                   pos_rate=y[m].mean(), accuracy=accuracy_score(y[m], pred[m]), f1=f1_score(y[m], pred[m]),
                   mcc=matthews_corrcoef(y[m], pred[m])))
pd.DataFrame(lb).round(4).to_csv(os.path.join(R, "abl_length.csv"), index=False)
print(pd.DataFrame(lb).round(4).to_string())

# ---------- C ----------
bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(rp, bins) - 1, 0, 9)
cal = [dict(bin=f"[{bins[b]:.1f},{bins[b + 1]:.1f})", n=int((idx == b).sum()), mean_conf=rp[idx == b].mean(),
            frac_pos=y[idx == b].mean()) for b in range(10) if (idx == b).any()]
cal = pd.DataFrame(cal)
ece = float((cal.n / len(y) * (cal.mean_conf - cal.frac_pos).abs()).sum())
cal.round(4).to_csv(os.path.join(R, "abl_calibration.csv"), index=False)
pd.Series(dict(ece=ece, brier=brier_score_loss(y, rp))).round(4).to_csv(os.path.join(R, "abl_calibration_summary.csv"))
print(cal.round(3).to_string(), "\nECE", round(ece, 4), "Brier", round(brier_score_loss(y, rp), 4))
