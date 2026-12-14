"""Real results for the paper (no sentence-T5).
Uses the verified 10k test split with saved RoBERTa probabilities and cached SBERT cosines.
Outputs: experiments/reproducibility/results/*.csv and Paper_pdf/revised/figures/*.png
"""
import os, re, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve, confusion_matrix)

SEED = 42
rng = np.random.default_rng(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
D, R, C = (os.path.join(HERE, x) for x in ("data", "results", "cache"))
FIG = os.path.join(ROOT, "Paper_pdf", "revised", "figures")
for p in (R, FIG):
    os.makedirs(p, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRID, INK, INK2 = "#e6e6e6", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

rd = lambda n: pd.read_csv(os.path.join(D, n), keep_default_na=False)
test, val, train = rd("test_with_roberta.csv"), rd("val_pairs.csv"), rd("train_pairs.csv")
y, yv, rp = test.label.values, val.label.values, test.roberta_proba.values
sb_t, sb_v = np.load(os.path.join(C, "test_deplag_brain.npy")), np.load(os.path.join(C, "val_deplag_brain.npy"))


def words(t): return set(re.findall(r"[a-z0-9]+", str(t).lower()))
def jac(df): return np.array([len(words(a) & words(b)) / max(len(words(a) | words(b)), 1) for a, b in zip(df.text_a, df.text_b)])
def best_thr(yy, s):
    ts = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(ts[int(np.argmax([accuracy_score(yy, s >= t) for t in ts]))])


j_t, j_v = jac(test), jac(val)
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
tf.fit(pd.concat([train.text_a, train.text_b]).sample(100000, random_state=SEED))
tfc = lambda df: np.asarray(tf.transform(df.text_a).multiply(tf.transform(df.text_b)).sum(1)).ravel()
tf_t, tf_v = tfc(test), tfc(val)

systems = {}
for name, st, sv in [("Jaccard word overlap", j_t, j_v), ("TF-IDF cosine (1-2 gram)", tf_t, tf_v),
                     ("SBERT cosine (bi-encoder)", sb_t, sb_v)]:
    t = best_thr(yv, sv); systems[name] = (st, (st >= t).astype(int), t)
systems["DePlag RoBERTa cross-encoder"] = (rp, (rp >= 0.435).astype(int), 0.435)


def met(yy, s, p):
    return dict(accuracy=accuracy_score(yy, p), precision=precision_score(yy, p, zero_division=0),
                recall=recall_score(yy, p), f1=f1_score(yy, p), mcc=matthews_corrcoef(yy, p), auc=roc_auc_score(yy, s))


ref = systems["DePlag RoBERTa cross-encoder"][1]
rows = []
for name, (s, p, t) in systems.items():
    m = met(y, s, p)
    bs = [accuracy_score(y[b], p[b]) for b in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
    a = int(((ref == y) & (p != y)).sum()); b = int(((ref != y) & (p == y)).sum())
    rows.append(dict(system=name, threshold=round(t, 4), **{k: round(v, 4) for k, v in m.items()},
                     acc_ci_lo=round(np.percentile(bs, 2.5), 4), acc_ci_hi=round(np.percentile(bs, 97.5), 4),
                     only_roberta_correct=a, only_baseline_correct=b,
                     mcnemar_p=binomtest(min(a, b), a + b, 0.5).pvalue if a + b and name != "DePlag RoBERTa cross-encoder" else None))
base = pd.DataFrame(rows); base.to_csv(os.path.join(R, "t_baselines.csv"), index=False)
print(base.to_string())

# per-source for every system
ps = []
for name, (s, p, t) in systems.items():
    for src in ["qqp", "paws", "stsb", "mrpc"]:
        k = test.source.values == src
        ps.append(dict(system=name, source=src, n=int(k.sum()), accuracy=round(accuracy_score(y[k], p[k]), 4),
                       mcc=round(matthews_corrcoef(y[k], p[k]), 4), auc=round(roc_auc_score(y[k], s[k]), 4)))
pd.DataFrame(ps).to_csv(os.path.join(R, "t_per_source_all.csv"), index=False)

# threshold sensitivity
th = []
for t in np.round(np.arange(0.20, 0.81, 0.05), 3):
    p = (rp >= t).astype(int)
    th.append(dict(threshold=t, accuracy=accuracy_score(y, p), precision=precision_score(y, p), recall=recall_score(y, p),
                   f1=f1_score(y, p), mcc=matthews_corrcoef(y, p)))
th = pd.DataFrame(th).round(4); th.to_csv(os.path.join(R, "t_threshold.csv"), index=False)

# lexical-overlap bands
lb = []
for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
    k = (j_t >= lo) & (j_t < hi)
    for name in ("DePlag RoBERTa cross-encoder", "SBERT cosine (bi-encoder)", "TF-IDF cosine (1-2 gram)"):
        s, p, _ = systems[name]
        lb.append(dict(band=f"{lo:.1f}-{min(hi, 1):.1f}", system=name, n=int(k.sum()), pos_pct=round(100 * y[k].mean(), 1),
                       accuracy=round(accuracy_score(y[k], p[k]), 4)))
lb = pd.DataFrame(lb); lb.to_csv(os.path.join(R, "t_lexical_bands.csv"), index=False)

# sub-type distribution among flagged test pairs (deployed rule, app's own Jaccard)
from app import _jaccard as app_jac, _classify_type
ja = np.array([app_jac(a, b) for a, b in zip(test.text_a, test.text_b)])
sub = pd.Series([_classify_type(bool(f), float(c), float(jj)) for f, c, jj in zip(ref, sb_t, ja)])
st = pd.crosstab(sub[ref == 1], np.where(y[ref == 1] == 1, "true positive", "false positive"), margins=True)
st.to_csv(os.path.join(R, "t_subtypes.csv"))
# score distribution summary + text lengths
json.dump({"avg_words": {s: round(float(pd.concat([d.text_a, d.text_b]).str.split().str.len().mean()), 1)
                         for s, d in test.groupby("source")},
           "excluding_qqp_accuracy": round(accuracy_score(y[test.source != "qqp"], ref[test.source != "qqp"]), 4),
           "n_excluding_qqp": int((test.source != "qqp").sum())},
          open(os.path.join(R, "t_misc.json"), "w"), indent=2)

# ---------------- figures ----------------
# Fig A: confusion matrix (regenerated from the saved predictions)
cm = confusion_matrix(y, ref)
fig, ax = plt.subplots(figsize=(3.4, 3.0))
ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15); ax.grid(False)
for i in range(2):
    for k in range(2):
        ax.text(k, i, f"{cm[i, k]:,}", ha="center", va="center", fontsize=11, color="white" if cm[i, k] > cm.max() / 2 else INK)
ax.set_xticks([0, 1], ["Original", "Plagiarised"]); ax.set_yticks([0, 1], ["Original", "Plagiarised"])
ax.set(xlabel="Predicted label", ylabel="True label", title="Test set (n = 10,000), τ = 0.435")
fig.savefig(os.path.join(FIG, "fig_confusion.png")); plt.close(fig)

# Fig B: ROC (4 systems)
fig, ax = plt.subplots(figsize=(3.6, 3.2))
for (name, col) in zip(systems, [YELLOW, AQUA, ORANGE, BLUE][::-1][::-1]):
    pass
for name, col, lab in [("DePlag RoBERTa cross-encoder", BLUE, "RoBERTa cross-encoder"), ("SBERT cosine (bi-encoder)", ORANGE, "SBERT cosine"),
                       ("TF-IDF cosine (1-2 gram)", AQUA, "TF-IDF cosine"), ("Jaccard word overlap", YELLOW, "Jaccard overlap")]:
    s = systems[name][0]; fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, color=col, label=f"{lab} (AUC {roc_auc_score(y, s):.3f})")
ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
ax.set(xlabel="False positive rate", ylabel="True positive rate"); ax.legend(loc="lower right", fontsize=7)
fig.savefig(os.path.join(FIG, "fig_roc.png")); plt.close(fig)

# Fig C: threshold sensitivity
fig, ax = plt.subplots(figsize=(4.2, 2.9))
for k, col, lab in [("accuracy", BLUE, "Accuracy"), ("f1", ORANGE, "F1"), ("mcc", AQUA, "MCC")]:
    ax.plot(th.threshold, th[k], color=col, marker="o", ms=3, label=lab)
ax.axvline(0.435, color=INK2, lw=0.8, ls="--")
ax.set(xlabel="Decision threshold τ", ylabel="Score"); ax.legend(fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.62))
fig.savefig(os.path.join(FIG, "fig_threshold.png")); plt.close(fig)

# Fig D: probability distribution by true label
fig, ax = plt.subplots(figsize=(4.2, 2.9))
bins = np.linspace(0, 1, 41)
ax.hist(rp[y == 0], bins=bins, color=ORANGE, alpha=0.85, label="Original pairs (label 0)", edgecolor="white", linewidth=0.5)
ax.hist(rp[y == 1], bins=bins, color=BLUE, alpha=0.65, label="Plagiarised pairs (label 1)", edgecolor="white", linewidth=0.5)
ax.axvline(0.435, color=INK2, lw=0.8, ls="--")
ax.set(xlabel="Cross-encoder probability P(plagiarised)", ylabel="Number of test pairs"); ax.legend(fontsize=7, loc="upper center")
fig.savefig(os.path.join(FIG, "fig_prob_hist.png")); plt.close(fig)

# Fig E: accuracy by lexical-overlap band
fig, ax = plt.subplots(figsize=(5.0, 2.9))
bands = lb.band.unique(); w = 0.26
for i, (name, col, lab) in enumerate([("DePlag RoBERTa cross-encoder", BLUE, "RoBERTa cross-encoder"),
                                      ("SBERT cosine (bi-encoder)", ORANGE, "SBERT cosine"), ("TF-IDF cosine (1-2 gram)", AQUA, "TF-IDF cosine")]):
    v = [100 * lb[(lb.band == b) & (lb.system == name)].accuracy.iloc[0] for b in bands]
    ax.bar(np.arange(len(bands)) + (i - 1) * w, v, w * 0.92, color=col, label=lab)
ns = [lb[lb.band == b].n.iloc[0] for b in bands]
ax.set_xticks(range(len(bands)), [f"{b}\n(n={n:,})" for b, n in zip(bands, ns)], fontsize=7)
ax.set(xlabel="Jaccard word overlap between the two texts", ylabel="Accuracy (%)", ylim=(0, 100)); ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.savefig(os.path.join(FIG, "fig_lexical_bands.png")); plt.close(fig)
print(th.to_string()); print(lb.to_string()); print(st.to_string()); print(open(os.path.join(R, "t_misc.json")).read())
