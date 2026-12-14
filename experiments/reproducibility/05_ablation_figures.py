"""Ablations on the in-domain test set + paper figures. Run after 02, 03 and 04."""
import os, re, json, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, roc_curve
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R, C = os.path.join(HERE, "results"), os.path.join(HERE, "cache")
FIG = os.path.join(ROOT, "Paper_pdf", "revised", "figures"); os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRID, INK, INK2 = "#e6e6e6", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

test = pd.read_csv(os.path.join(HERE, "data", "test_with_roberta.csv"), keep_default_na=False)
y, rp = test.label.values, test.roberta_proba.values
sb = np.load([os.path.join(C, f) for f in os.listdir(C) if f.startswith("test_") and "deplag_brain" in f][0])
t5 = np.load(os.path.join(C, "test_t5cos.npy")); jac = np.load(os.path.join(C, "test_jac.npy"))
fit = pickle.load(open(os.path.join(C, "fitted_baselines.pkl"), "rb"))
lrp = fit["lr"].predict_proba(np.c_[t5, jac])[:, 1]
A, B = fit["tfidf"].transform(test.text_a), fit["tfidf"].transform(test.text_b)
tfc = np.asarray(A.multiply(B).sum(1)).ravel()

# ---------- Ablation 1: decision threshold sensitivity ----------
rows = []
for t in np.round(np.arange(0.20, 0.81, 0.05), 3):
    p = (rp >= t).astype(int)
    rows.append(dict(threshold=t, accuracy=accuracy_score(y, p), f1=f1_score(y, p), mcc=matthews_corrcoef(y, p),
                     fpr=((p == 1) & (y == 0)).sum() / (y == 0).sum(), fnr=((p == 0) & (y == 1)).sum() / (y == 1).sum()))
thr_df = pd.DataFrame(rows).round(4); thr_df.to_csv(os.path.join(R, "ablation_threshold.csv"), index=False)

# ---------- Ablation 2: component contribution (5-fold CV stacking on test) ----------
logit = np.log(np.clip(rp, 1e-6, 1 - 1e-6) / np.clip(1 - rp, 1e-6, 1))
feats = {"RoBERTa only": [logit], "RoBERTa + Jaccard": [logit, jac], "RoBERTa + SBERT cosine": [logit, sb],
         "RoBERTa + SBERT + Jaccard": [logit, sb, jac], "SBERT + Jaccard (no cross-encoder)": [sb, jac],
         "SBERT only": [sb], "Jaccard only": [jac]}
skf = StratifiedKFold(5, shuffle=True, random_state=42)
ab, base_pred = [], None
for name, f in feats.items():
    X = np.c_[tuple(f)]
    pr = cross_val_predict(LogisticRegression(), X, y, cv=skf, method="predict_proba")[:, 1]
    pd_ = (pr >= 0.5).astype(int)
    if base_pred is None: base_pred = pd_
    a = int(((base_pred == y) & (pd_ != y)).sum()); b = int(((base_pred != y) & (pd_ == y)).sum())
    ab.append(dict(configuration=name, accuracy=accuracy_score(y, pd_), f1=f1_score(y, pd_),
                   mcc=matthews_corrcoef(y, pd_), auc=roc_auc_score(y, pr),
                   mcnemar_p_vs_roberta_only=binomtest(min(a, b), a + b, 0.5).pvalue if a + b else 1.0))
pd.DataFrame(ab).round(4).to_csv(os.path.join(R, "ablation_components.csv"), index=False)

# ---------- Ablation 3: performance by lexical-overlap band (where paraphrase plagiarism lives) ----------
bands = [(0, .2), (.2, .4), (.4, .6), (.6, 1.01)]
lb = []
for lo, hi in bands:
    m = (jac >= lo) & (jac < hi)
    for nm, s, thr in [("RoBERTa", rp, 0.435), ("Previous DePlag (t5+LR)", lrp, 0.5)]:
        p = (s >= thr).astype(int)
        lb.append(dict(jaccard_band=f"[{lo:.1f},{min(hi,1):.1f})", system=nm, n=int(m.sum()), pos_rate=y[m].mean(),
                       accuracy=accuracy_score(y[m], p[m]), mcc=matthews_corrcoef(y[m], p[m])))
pd.DataFrame(lb).round(4).to_csv(os.path.join(R, "ablation_lexical_bands.csv"), index=False)

# ---------- Text-length stats for the dataset table ----------
wl = {s: round(float(pd.concat([d.text_a, d.text_b]).str.split().str.len().mean()), 1) for s, d in test.groupby("source")}
for c in ("Webis-CPC-11", "Clough-Stevenson", "PlagBench"):
    p = os.path.join(R, f"corpus_scores_{c}.csv")
    if os.path.exists(p):
        d = pd.read_csv(p); wl[c] = round(float(pd.concat([d.words_a, d.words_b]).mean()), 1); wl[c + "_n"] = len(d)
json.dump(wl, open(os.path.join(R, "avg_words.json"), "w"), indent=2)

# ---------- Sub-type label vs ground-truth category ----------
for c, col in (("Clough-Stevenson", "group"), ("PlagBench", "group")):
    p = os.path.join(R, f"corpus_scores_{c}.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        if c == "PlagBench":
            d = d[d.label == 1].copy(); d["group"] = d.group.str.split("|").str[0]
        pd.crosstab(d[col], d.subtype).to_csv(os.path.join(R, f"subtype_vs_truth_{c}.csv"))

# ---------- Figure 2: ROC + threshold sensitivity ----------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for (nm, s, col) in [("RoBERTa cross-encoder", rp, BLUE), ("Previous DePlag (T5+LR)", lrp, ORANGE),
                     ("SBERT cosine", sb, AQUA), ("TF-IDF cosine", tfc, YELLOW)]:
    fpr, tpr, _ = roc_curve(y, s)
    ax[0].plot(fpr, tpr, color=col, label=f"{nm} (AUC {roc_auc_score(y, s):.3f})")
ax[0].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC, 10,000 test pairs")
ax[0].legend(loc="lower right", fontsize=7)
for (k, col, nm) in [("accuracy", BLUE, "Accuracy"), ("f1", ORANGE, "F1"), ("mcc", AQUA, "MCC")]:
    ax[1].plot(thr_df.threshold, thr_df[k], color=col, marker="o", ms=3, label=nm)
ax[1].axvline(0.435, color=INK2, lw=0.8, ls="--"); ax[1].text(0.445, ax[1].get_ylim()[0] + 0.01, "τ = 0.435", color=INK2, fontsize=7)
ax[1].set(xlabel="Decision threshold τ", ylabel="Score", title="(b) Threshold sensitivity (RoBERTa)")
ax[1].legend(fontsize=7)
fig.savefig(os.path.join(FIG, "fig2_roc_threshold.png")); plt.close(fig)

# ---------- Figure 3: plagiarism corpora ----------
pg = os.path.join(R, "plagiarism_corpora_by_group.csv")
if os.path.exists(pg):
    g = pd.read_csv(pg)
    systems = [("DePlag RoBERTa (proposed)", BLUE, "RoBERTa (proposed)"), ("Previous DePlag (t5+LR)", ORANGE, "Previous DePlag"),
               ("SBERT cosine", AQUA, "SBERT cosine"), ("TF-IDF cosine", YELLOW, "TF-IDF cosine")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    cs = g[g.corpus == "Clough-Stevenson"]; cats = ["cut", "light", "heavy", "non"]
    pb = g[g.corpus == "PlagBench"].copy(); pb["ptype"] = pb.group.str.split("|").str[0]
    pbt = pb.groupby(["system", "ptype"]).apply(lambda d: 100*np.average(d.accuracy, weights=d.n)).reset_index(name="acc")
    w = 0.2
    for i, (s, col, lab) in enumerate(systems):
        v = [cs[(cs.system == s) & (cs.group == c)].flagged_pct.mean() for c in cats]
        ax[0].bar(np.arange(4) + (i - 1.5) * w, v, w * 0.92, color=col, label=lab)
    ax[0].set_xticks(range(4), ["cut", "light rev.", "heavy rev.", "non-plag."])
    ax[0].set(ylabel="% flagged as plagiarism", title="(a) Clough–Stevenson by category", ylim=(0, 105))
    ax[0].legend(fontsize=7, loc="lower left")
    pts = sorted(pbt.ptype.unique())
    for i, (s, col, lab) in enumerate(systems):
        v = [pbt[(pbt.system == s) & (pbt.ptype == t)].acc.mean() for t in pts]
        ax[1].bar(np.arange(len(pts)) + (i - 1.5) * w, v, w * 0.92, color=col, label=lab)
    ax[1].set_xticks(range(len(pts)), pts)
    ax[1].set(ylabel="Accuracy (%)", title="(b) PlagBench accuracy by type", ylim=(0, 105))
    fig.savefig(os.path.join(FIG, "fig3_plagiarism_corpora.png")); plt.close(fig)

# ---------- Figure 4: deletion faithfulness ----------
fp = os.path.join(R, "faithfulness_summary.csv")
if os.path.exists(fp):
    f = pd.read_csv(fp)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for v, col, lab in [("top-IG", BLUE, "Top-k IG words"), ("random", ORANGE, "Random k words"), ("bottom-IG", AQUA, "Bottom-k IG words")]:
        d = f[f.variant == v]
        ax[0].plot(d.k, d.d_cos_mean, color=col, marker="o", ms=4, label=lab)
        ax[1].plot(d.k, d.d_rob_mean, color=col, marker="o", ms=4, label=lab)
    ax[0].set(xlabel="Words erased (k)", ylabel="Mean drop in SBERT cosine", title="(a) Evidence model", xticks=[1, 2, 3])
    ax[1].set(xlabel="Words erased (k)", ylabel="Mean drop in RoBERTa P(plag.)", title="(b) Decision model", xticks=[1, 2, 3])
    ax[0].legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig4_faithfulness.png")); plt.close(fig)
print("done; figures in", FIG)
