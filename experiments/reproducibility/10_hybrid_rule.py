"""Hybrid OR-rule: flag if cross-encoder P >= 0.435 OR word Jaccard > 0.7 (the app's verbatim cut-off).
Evaluated on the in-domain test split and on the six external corpora (cached scores)."""
import os, re, json, importlib.util
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score
HERE = os.path.dirname(os.path.abspath(__file__)); R, C = os.path.join(HERE, "results"), os.path.join(HERE, "cache")
spec = importlib.util.spec_from_file_location("m", os.path.join(HERE, "07_external_corpora.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rows = []
def add(name, y, rob, jac, groups=None):
    base, hyb = (rob >= 0.435).astype(int), ((rob >= 0.435) | (jac > 0.7)).astype(int)
    b10, b01 = int(((base == y) & (hyb != y)).sum()), int(((base != y) & (hyb == y)).sum())
    for nm, p in (("Cross-encoder", base), ("Cross-encoder OR Jaccard>0.7", hyb)):
        rows.append(dict(corpus=name, rule=nm, accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                         recall=recall_score(y, p), f1=f1_score(y, p), mcc=matthews_corrcoef(y, p),
                         fpr=float(p[y == 0].mean()) if (y == 0).any() else np.nan,
                         mcnemar_p=binomtest(min(b10, b01), b10 + b01, .5).pvalue if b10 + b01 else 1.0))
t = pd.read_csv(os.path.join(HERE, "data", "test_with_roberta.csv"), keep_default_na=False)
add("In-domain test", t.label.values, t.roberta_proba.values, m.jac(t))
for name, loader in [("Webis-CPC-11", m.load_webis), ("Clough-Stevenson", m.load_clough), ("PlagBench", m.load_plagbench),
                     ("PAN-13", m.load_pan13), ("APT (AP-H)", m.load_apt), ("PADBen", m.load_padben)]:
    m.rng = np.random.default_rng(42)  # same PAN-13 sample as 07
    df = loader().reset_index(drop=True); z = np.load(os.path.join(C, "ext_" + re.sub(r"\W+", "_", name) + ".npz"))
    assert len(z["rob"]) == len(df), name
    add(name, df.label.values, z["rob"], z["jac"])
out = pd.DataFrame(rows).round(4); out.to_csv(os.path.join(R, "hybrid_rule.csv"), index=False); print(out.to_string())
