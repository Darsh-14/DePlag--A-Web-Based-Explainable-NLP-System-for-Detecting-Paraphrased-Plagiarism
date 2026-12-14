"""Quantitative analysis of the explanation layer (IG + GWIE) using the shipped code.

On a random sample of correctly flagged test pairs (RoBERTa pred=1, label=1):
  A. GWIE behaviour at the deployed setting (alpha=0.75, K=6, IG steps=8):
     applicability, convergence, counterfactual-set size, runtime.
  B. Sensitivity of GWIE to alpha and K.
  C. Deletion faithfulness: erase the top-k IG words vs k random content words vs the
     bottom-k IG words; measure the drop in SBERT cosine AND in RoBERTa probability.
"""
import os, sys, time, json, re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from sentence_transformers import SentenceTransformer, CrossEncoder
from explainability.gwie import GWIE, _mask_words, STOPWORDS, _canonical_word
from explainability.integrated_gradients import IntegratedGradients, aggregate_to_words

SEED, N = 42, int(os.environ.get("N_PAIRS", 300))
rng = np.random.default_rng(SEED)
R = os.path.join(HERE, "results"); os.makedirs(R, exist_ok=True)

test = pd.read_csv(os.path.join(HERE, "data", "test_with_roberta.csv"), keep_default_na=False)
tp = test[(test.label == 1) & (test.roberta_proba >= 0.435)].sample(N, random_state=SEED).reset_index(drop=True)

sbert = SentenceTransformer("models/deplag_brain", device="cpu")
ce = CrossEncoder("models", device="cpu", max_length=192)
ig = IntegratedGradients(sbert, n_steps=8)


def cos(a, e):
    v = sbert.encode(a, normalize_embeddings=True, show_progress_bar=False)
    return float(v @ e)


def rob(pairs):
    p = ce.predict(pairs, show_progress_bar=False)
    p = np.asarray(p)
    if p.ndim == 2:  # 2-logit head -> softmax prob of class 1
        p = np.exp(p - p.max(1, keepdims=True)); p = p[:, 1] / p.sum(1)
    return p


def content(word):
    k = _canonical_word(word)
    return bool(k) and k not in STOPWORDS and len(k) > 2


# ---------- A + B: GWIE behaviour ----------
configs = [(0.75, 6, "deployed")] + [(a, 6, "alpha") for a in (0.65, 0.85)] + [(0.75, k, "K") for k in (3, 12)]
gw_rows = []
for alpha, K, grp in configs:
    g = GWIE(sbert, alpha=alpha, max_iter=K, ig_steps=8)
    for i, r in tp.iterrows():
        e_src = sbert.encode(r.text_a, normalize_embeddings=True, show_progress_bar=False)
        t0 = time.perf_counter()
        out = g.explain(r.text_b, e_src)
        dt = time.perf_counter() - t0
        n_content = sum(content(w) for w in re.findall(r"\S+", r.text_b))
        gw_rows.append(dict(alpha=alpha, K=K, group=grp, idx=i, init_sim=out["initial_similarity"],
                            applicable=out["initial_similarity"] >= alpha, converged=out["converged"],
                            set_size=len(out["counterfactual_set"]), n_content=n_content,
                            final_sim=out["final_similarity"], seconds=dt))
        if (i + 1) % 25 == 0:
            print(f"  GWIE a={alpha} K={K}: {i + 1}/{len(tp)} pairs, last {dt:.1f}s", flush=True)
    print("done GWIE", alpha, K, flush=True)
    pd.DataFrame(gw_rows).to_csv(os.path.join(R, "gwie_runs_partial.csv"), index=False)
gw = pd.DataFrame(gw_rows); gw.to_csv(os.path.join(R, "gwie_runs.csv"), index=False)

summ = []
for (alpha, K, grp), d in gw.groupby(["alpha", "K", "group"]):
    a = d[d.applicable]
    c = a[a.converged]
    summ.append(dict(alpha=alpha, K=K, group=grp, n=len(d), applicable_pct=100 * len(a) / len(d),
                     converged_pct_of_applicable=100 * len(c) / max(len(a), 1),
                     set_size_mean=c.set_size.mean(), set_size_median=c.set_size.median(),
                     set_frac_of_content_words=(c.set_size / c.n_content.clip(lower=1)).mean(),
                     seconds_mean=a.seconds.mean(), seconds_p95=a.seconds.quantile(0.95)))
pd.DataFrame(summ).round(4).to_csv(os.path.join(R, "gwie_summary.csv"), index=False)
print(pd.DataFrame(summ).round(3).to_string())

# ---------- C: deletion faithfulness ----------
fa = []
for i, r in tp.iterrows():
    e_src = sbert.encode(r.text_a, normalize_embeddings=True, show_progress_bar=False)
    wa = [(w, s) for w, s in aggregate_to_words(ig.attribute(r.text_b, e_src, device="cpu"), r.text_b) if content(w)]
    if len(wa) < 4:
        continue
    order = [w for w, _ in sorted(wa, key=lambda x: -x[1])]
    base_c, base_r = cos(r.text_b, e_src), rob([(r.text_a, r.text_b)])[0]
    for k in (1, 2, 3):
        variants = {"top-IG": order[:k], "bottom-IG": order[-k:],
                    "random": list(rng.choice(order, k, replace=False))}
        texts = {n: _mask_words(r.text_b, ws) for n, ws in variants.items()}
        rp = rob([(r.text_a, t) for t in texts.values()])
        for (n, t), p in zip(texts.items(), rp):
            fa.append(dict(idx=i, k=k, variant=n, d_cos=base_c - cos(t, e_src), d_rob=base_r - p,
                           flip=int(base_r >= 0.435 and p < 0.435)))
    if (i + 1) % 25 == 0:
        print(f"  faithfulness: {i + 1}/{len(tp)} pairs", flush=True)
fa = pd.DataFrame(fa); fa.to_csv(os.path.join(R, "faithfulness_runs.csv"), index=False)
fs = fa.groupby(["k", "variant"]).agg(n=("idx", "count"), d_cos_mean=("d_cos", "mean"),
                                      d_rob_mean=("d_rob", "mean"), flip_pct=("flip", "mean")).reset_index()
fs["flip_pct"] *= 100
tests = []
for k in (1, 2, 3):
    top = fa[(fa.k == k) & (fa.variant == "top-IG")].set_index("idx")
    for other in ("random", "bottom-IG"):
        o = fa[(fa.k == k) & (fa.variant == other)].set_index("idx").loc[top.index]
        for m in ("d_cos", "d_rob"):
            tests.append(dict(k=k, vs=other, metric=m, top_mean=top[m].mean(), other_mean=o[m].mean(),
                              wilcoxon_p=wilcoxon(top[m], o[m]).pvalue))
fs.round(4).to_csv(os.path.join(R, "faithfulness_summary.csv"), index=False)
pd.DataFrame(tests).to_csv(os.path.join(R, "faithfulness_tests.csv"), index=False)
print(fs.round(4).to_string()); print(pd.DataFrame(tests).to_string())
