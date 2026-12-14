"""Figure for the external-corpus evaluation (reads results/ext_overall.csv, ext_by_group.csv)."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(HERE, "results")
FIG = os.path.join(ROOT, "Paper_pdf", "revised", "figures")
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRID, INK, INK2 = "#e6e6e6", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight"})

systems = [("DePlag RoBERTa", "Cross-encoder (ours)", BLUE), ("SBERT cosine", "SBERT cosine", ORANGE),
           ("TF-IDF cosine", "TF-IDF cosine", AQUA), ("Jaccard", "Jaccard", YELLOW)]

# (a) per-corpus MCC
o = pd.read_csv(os.path.join(R, "ext_overall.csv"))
corpora = ["APT (AP-H)", "PADBen", "Clough-Stevenson", "PlagBench", "PAN-13", "Webis-CPC-11"]
# (b) flag rate per plagiarism type for the corpora with type labels
g = pd.read_csv(os.path.join(R, "ext_by_group.csv"))
groups = [("PADBen", "LLM topic continuation", "PADBen: LLM same-topic\n(negative)"),
          ("PlagBench", "negative", "PlagBench: negative"),
          ("PlagBench", "verbatim", "PlagBench: verbatim"),
          ("PlagBench", "paraphrase", "PlagBench: paraphrase"),
          ("PlagBench", "summary", "PlagBench: summary"),
          ("PAN-13", "no-obfuscation", "PAN-13: copy"),
          ("PAN-13", "random", "PAN-13: random obf."),
          ("PAN-13", "translation", "PAN-13: translation obf."),
          ("PAN-13", "summary", "PAN-13: summary")]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
h = 0.2
y = np.arange(len(corpora))
for i, (key, lab, col) in enumerate(systems):
    v = [o[(o.corpus == c) & (o.system == key)].mcc.iloc[0] for c in corpora]
    a1.barh(y + (i - 1.5) * h, v, height=h - 0.03, color=col, label=lab)
a1.set_yticks(y, corpora); a1.invert_yaxis(); a1.axvline(0, color=INK2, lw=0.8)
a1.set_xlabel("MCC (zero-shot)"); a1.set_title("(a) Overall, by corpus", loc="left", fontsize=9.5, color=INK)
a1.grid(axis="y", visible=False)

y2 = np.arange(len(groups))
for i, (key, lab, col) in enumerate(systems):
    v = [g[(g.corpus == c) & (g.group == gr) & (g.system == key)].flagged_pct.iloc[0] for c, gr, _ in groups]
    a2.barh(y2 + (i - 1.5) * h, v, height=h - 0.03, color=col)
a2.set_yticks(y2, [t for _, _, t in groups]); a2.invert_yaxis()
a2.set_xlim(0, 100); a2.set_xlabel("Pairs flagged as plagiarised (%)")
a2.set_title("(b) Flag rate by plagiarism type", loc="left", fontsize=9.5, color=INK)
a2.grid(axis="y", visible=False)
a2.axhline(1.5, color=INK2, lw=0.6, ls=":")
a2.text(99, 0.55, "negatives:\nlower is better", ha="right", va="center", fontsize=7.5, color=INK2)
fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(FIG, "fig_external.png"))
print("saved fig_external.png")
