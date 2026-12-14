"""Strengthening GWIE: four experiments on the same 100 correctly flagged test pairs
used in 03_gwie_analysis.py (seed 42).

  A. Mask token: '[ERASED]' (deployed) vs the model's own mask token vs deleting the word.
     Deletion test on the cross-encoder with cross-encoder IG ordering (top / random / bottom).
     The primary mask for B and C is fixed in advance as the one with the LOWEST random-erasure
     flip rate (least out-of-distribution artefact).
  B. GWIE on the decision model (cross-encoder): stop when P_theta < tau (0.435), K = 6,
     with the deployed pruning pass. Compared with four other erasure orders under the same
     stopping rule, cap and pruning: random, static leave-one-out, static attention, and
     dynamic best-first (greedy leave-one-out, as in SEDC-style search).
  C. Optimality gap: exhaustive search for the smallest erasure set (size <= 6) on pairs with
     at most 12 candidate words, for GWIE-CE (P_theta < tau) and for the deployed SBERT GWIE
     (cos < 0.75, '[ERASED]').
The deployed code in explainability/ is not modified.
"""
import os, sys, time, re, json, itertools, zlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from sentence_transformers import SentenceTransformer, CrossEncoder
from explainability.gwie import GWIE, STOPWORDS, _canonical_word
from explainability.integrated_gradients import IntegratedGradients, aggregate_to_words

torch.set_grad_enabled(True)
SEED, N, TAU, K, ALPHA, STEPS, MAXC = 42, int(os.environ.get("N_PAIRS", 100)), 0.435, 6, 0.75, 8, 12
R = os.path.join(HERE, "results"); os.makedirs(R, exist_ok=True)
test = pd.read_csv(os.path.join(HERE, "data", "test_with_roberta.csv"), keep_default_na=False)
tp = test[(test.label == 1) & (test.roberta_proba >= TAU)].sample(N, random_state=SEED).reset_index(drop=True)

sbert = SentenceTransformer("models/deplag_brain", device="cpu")
ce = CrossEncoder("models", device="cpu", max_length=192)
M, T = ce.model.eval(), ce.tokenizer
EMB = M.get_input_embeddings()
MASKS = {"erased": "[ERASED]", "model_mask": T.mask_token, "delete": ""}
log = lambda *a: print(*a, flush=True)


def content(w):
    k = _canonical_word(w)
    return bool(k) and k not in STOPWORDS and len(k) > 2 and k not in ("erased", "mask")


def mask_words(text, words, tok):
    for w in words:
        pat = rf"(?<!\w){re.escape(w.strip())}(?!\w)"
        text = re.sub(pat, tok, text, count=1, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip() if tok == "" else text


def prob(a, texts):
    """Cross-encoder P(plagiarised) for (a, t) pairs, same path as the paper (softmax of 2 logits)."""
    out = [np.zeros(0)]
    for i in range(0, len(texts), 64):
        p = np.asarray(ce.predict([(a, t) for t in texts[i:i + 64]], show_progress_bar=False))
        if p.ndim == 2:
            p = np.exp(p - p.max(1, keepdims=True)); p = p[:, 1] / p.sum(1)
        out.append(p)
    return np.concatenate(out)


def words_from_tokens(toks, scores):
    """Merge RoBERTa sub-words (G-prefixed word starts) into words; repeated words keep the max."""
    ws, cur, sc = [], "", 0.0
    for t, s in zip(toks, scores):
        if t.startswith("Ġ") or not cur:
            if cur: ws.append((cur, sc))
            cur, sc = t.lstrip("Ġ"), s
        else:
            cur += t; sc += s
    if cur: ws.append((cur, sc))
    best = {}
    for w, s in ws:
        w = "".join(ch for ch in w if ch.isalnum() or ch in "-'").strip("-'")
        if w and content(w):
            best[w] = max(best.get(w, -1e9), s)
    return best


def ce_ig(a, b):
    """Signed integrated gradients of P_theta w.r.t. the embeddings of the suspicious-text tokens
    (zero baseline on those tokens only; source and special tokens fixed). Returns {word: score}."""
    enc = T(a, b, return_tensors="pt", truncation="longest_first", max_length=192)
    seq = enc.sequence_ids(0)
    bm = torch.tensor([s == 1 for s in seq])
    with torch.no_grad():
        x = EMB(enc["input_ids"])
    base = x.clone(); base[0, bm] = 0
    g = torch.zeros_like(x)
    for s in range(1, STEPS + 1):
        z = (base + s / STEPS * (x - base)).detach().requires_grad_(True)
        p = torch.softmax(M(inputs_embeds=z, attention_mask=enc["attention_mask"]).logits, -1)[0, 1]
        p.backward(); g += z.grad
    attr = ((x - base) * g / STEPS).sum(-1)[0]
    toks = T.convert_ids_to_tokens(enc["input_ids"][0])
    idx = [i for i in range(len(seq)) if seq[i] == 1]
    return words_from_tokens([toks[i] for i in idx], [attr[i].item() for i in idx])


def ce_attention(a, b):
    enc = T(a, b, return_tensors="pt", truncation="longest_first", max_length=192)
    with torch.no_grad():
        att = M(**enc, output_attentions=True).attentions[-1][0].mean(0)[0]  # last layer, CLS row
    seq = enc.sequence_ids(0); toks = T.convert_ids_to_tokens(enc["input_ids"][0])
    idx = [i for i in range(len(seq)) if seq[i] == 1]
    return words_from_tokens([toks[i] for i in idx], [att[i].item() for i in idx])


def prune(a, b, chosen, tok, crit):
    kept = list(chosen)
    for w in chosen:
        cand = [x for x in kept if x != w]
        if cand and crit(a, mask_words(b, cand, tok)):
            kept = cand
    return kept


def search(a, b, cands, order_fn, tok, dynamic):
    """Greedy erasure under the GWIE stopping rule (P < tau), cap K, then prune."""
    crit = lambda a_, t: prob(a_, [t])[0] < TAU
    chosen, cur, calls, t0 = [], b, 0, time.perf_counter()
    order = None if dynamic else order_fn(a, b, cur, chosen, cands)
    for _ in range(K):
        if crit(a, cur):
            break
        if dynamic:
            order = order_fn(a, b, cur, chosen, cands)
        nxt = [w for w in order if w not in chosen]
        if not nxt:
            break
        chosen.append(nxt[0]); cur = mask_words(b, chosen, tok)
    conv = crit(a, mask_words(b, chosen, tok)) if chosen else False
    if conv:
        chosen = prune(a, b, chosen, tok, crit)
    return dict(converged=conv, size=len(chosen), seconds=time.perf_counter() - t0, set=" | ".join(chosen))


# ---------------- per-pair candidates and attributions ----------------
log(f"pairs: {len(tp)}")
info = []
for i, r in tp.iterrows():
    t0 = time.perf_counter()
    ig = ce_ig(r.text_a, r.text_b)
    info.append(dict(ig=ig, cands=list(ig.keys()), ig_sec=time.perf_counter() - t0))
    if (i + 1) % 25 == 0: log(f"  CE-IG {i + 1}/{len(tp)}")

# ---------------- A: mask comparison (deletion test on the decision model) ----------------
RESUME = os.environ.get("RESUME") == "1"
rng = np.random.default_rng(SEED)
rows_a = pd.read_csv(os.path.join(R, "gwie2_mask_runs.csv")).to_dict("records") if RESUME else []
for i, r in ([] if RESUME else tp.iterrows()):
    ig = info[i]["ig"]
    if len(ig) < 4: continue
    order = sorted(ig, key=lambda w: -ig[w]); base = prob(r.text_a, [r.text_b])[0]
    for k in (1, 2, 3):
        var = {"top": order[:k], "bottom": order[-k:], "random": list(rng.choice(order, k, replace=False))}
        for mname, tok in MASKS.items():
            ps = prob(r.text_a, [mask_words(r.text_b, ws, tok) for ws in var.values()])
            for (vn, _), p in zip(var.items(), ps):
                rows_a.append(dict(idx=i, k=k, mask=mname, variant=vn, d_p=base - p, flip=int(p < TAU)))
A = pd.DataFrame(rows_a); A.to_csv(os.path.join(R, "gwie2_mask_runs.csv"), index=False)
As = A.groupby(["mask", "k", "variant"]).agg(n=("idx", "count"), d_p=("d_p", "mean"), flip=("flip", "mean")).reset_index()
As["flip"] *= 100
tests_a = []
for mname in MASKS:
    for k in (1, 2, 3):
        top = A[(A["mask"] == mname) & (A.k == k) & (A.variant == "top")].set_index("idx")
        for other in ("random", "bottom"):
            o = A[(A["mask"] == mname) & (A.k == k) & (A.variant == other)].set_index("idx").loc[top.index]
            tests_a.append(dict(mask=mname, k=k, vs=other, top_dp=top.d_p.mean(), other_dp=o.d_p.mean(),
                                p=wilcoxon(top.d_p, o.d_p).pvalue))
As.round(4).to_csv(os.path.join(R, "gwie2_mask_summary.csv"), index=False)
pd.DataFrame(tests_a).to_csv(os.path.join(R, "gwie2_mask_tests.csv"), index=False)
rand_flip = As[As.variant == "random"].groupby("mask").flip.mean()
PRIMARY = rand_flip.idxmin()
log(As.round(3).to_string()); log(pd.DataFrame(tests_a).round(4).to_string())
log("random-erasure flip by mask:", rand_flip.round(2).to_dict(), "-> primary mask:", PRIMARY)
json.dump(dict(primary_mask=PRIMARY, random_flip=rand_flip.round(3).to_dict()), open(os.path.join(R, "gwie2_primary.json"), "w"))
TOK = MASKS[PRIMARY]

# ---------------- B: GWIE on the cross-encoder vs other erasure orders ----------------
def o_gwie(tok):
    def f(a, b, cur, chosen, cands):
        ig = ce_ig(a, cur)
        return [w for w in sorted(ig, key=lambda w: -ig[w]) if w in cands]
    return f

def o_random(a, b, cur, chosen, cands):
    return list(np.random.default_rng(zlib.crc32(b.encode()) + SEED).permutation(cands))

def o_loo(tok):
    def f(a, b, cur, chosen, cands):
        ps = prob(a, [mask_words(b, [w], tok) for w in cands])
        return [cands[j] for j in np.argsort(ps)]
    return f

def o_greedy(tok):
    def f(a, b, cur, chosen, cands):
        rest = [w for w in cands if w not in chosen]
        if not rest:
            return []
        ps = prob(a, [mask_words(b, chosen + [w], tok) for w in rest])
        return [rest[j] for j in np.argsort(ps)]
    return f

def o_att(a, b, cur, chosen, cands):
    at = ce_attention(a, b)
    return [w for w in sorted(at, key=lambda w: -at[w]) if w in cands] + [w for w in cands if w not in at]

methods = [("GWIE-CE", o_gwie(TOK), True, TOK), ("random", o_random, False, TOK),
           ("leave-one-out", o_loo(TOK), False, TOK), ("attention", o_att, False, TOK),
           ("best-first", o_greedy(TOK), True, TOK)]
for mname, tok in MASKS.items():
    if mname != PRIMARY:
        methods.append((f"GWIE-CE[{mname}]", o_gwie(tok), True, tok))
rows_b = pd.read_csv(os.path.join(R, "gwie2_methods_runs.csv"), keep_default_na=False).to_dict("records") if RESUME else []
done_b = {d["idx"] for d in rows_b}
if RESUME: log(f"resuming Part B: {len(done_b)} pairs already done")
for i, r in tp.iterrows():
    c = info[i]["cands"]
    if not c or i in done_b: continue
    for name, fn, dyn, tok in methods:
        out = search(r.text_a, r.text_b, c, fn, tok, dyn)
        rows_b.append(dict(idx=i, method=name, n_cands=len(c), **out))
    if (i + 1) % 10 == 0:
        log(f"  B {i + 1}/{len(tp)}"); pd.DataFrame(rows_b).to_csv(os.path.join(R, "gwie2_methods_runs.csv"), index=False)
B = pd.DataFrame(rows_b); B.to_csv(os.path.join(R, "gwie2_methods_runs.csv"), index=False)
Bs = B.groupby("method").apply(lambda d: pd.Series(dict(
    n=len(d), converged_pct=100 * d.converged.mean(),
    size_mean=d[d.converged]["size"].mean(), size_median=d[d.converged]["size"].median(),
    frac_cands=(d[d.converged]["size"] / d[d.converged].n_cands).mean(),
    sec_mean=d.seconds.mean(), sec_p95=d.seconds.quantile(.95)))).reset_index()
tests_b = []
g = B[B.method == "GWIE-CE"].set_index("idx")
for other in B.method.unique():
    if other == "GWIE-CE": continue
    o = B[B.method == other].set_index("idx").loc[g.index]
    b01 = int(((g.converged) & (~o.converged)).sum()); b10 = int(((~g.converged) & (o.converged)).sum())
    both = g.converged & o.converged
    p_size = wilcoxon(g[both]["size"], o[both]["size"]).pvalue if (g[both]["size"] != o[both]["size"]).any() else 1.0
    tests_b.append(dict(vs=other, gwie_only_conv=b01, other_only_conv=b10,
                        mcnemar_p=binomtest(min(b01, b10), b01 + b10).pvalue if b01 + b10 else 1.0,
                        n_both=int(both.sum()), gwie_size=g[both]["size"].mean(), other_size=o[both]["size"].mean(),
                        size_wilcoxon_p=p_size))
Bs.round(4).to_csv(os.path.join(R, "gwie2_methods_summary.csv"), index=False)
pd.DataFrame(tests_b).to_csv(os.path.join(R, "gwie2_methods_tests.csv"), index=False)
log(Bs.round(3).to_string()); log(pd.DataFrame(tests_b).round(4).to_string())

# ---------------- C: optimality gap ----------------
def exhaustive(cands, crit_batch):
    for s in range(1, min(K, len(cands)) + 1):
        combos = list(itertools.combinations(cands, s))
        if crit_batch(combos).any():
            return s
    return None

rows_c = []
gw_sb = GWIE(sbert, alpha=ALPHA, max_iter=K, ig_steps=STEPS)
ig_sb = IntegratedGradients(sbert, n_steps=STEPS)
for i, r in tp.iterrows():
    # cross-encoder
    c = info[i]["cands"]; g_row = B[(B.idx == i) & (B.method == "GWIE-CE")]
    if 0 < len(c) <= MAXC and len(g_row):
        opt = exhaustive(c, lambda cs: prob(r.text_a, [mask_words(r.text_b, list(x), TOK) for x in cs]) < TAU)
        rows_c.append(dict(idx=i, model="cross-encoder", n_cands=len(c), opt=opt,
                           gwie_conv=bool(g_row.converged.iloc[0]), gwie_size=int(g_row["size"].iloc[0])))
    # deployed SBERT GWIE
    e = sbert.encode(r.text_a, normalize_embeddings=True, show_progress_bar=False)
    cs_sb = [w for w, _ in aggregate_to_words(ig_sb.attribute(r.text_b, e, device="cpu"), r.text_b) if content(w)]
    if 0 < len(cs_sb) <= MAXC:
        out = gw_sb.explain(r.text_b, e)
        def crit_sb(combos):
            v = sbert.encode([mask_words(r.text_b, list(x), "[ERASED]") for x in combos], normalize_embeddings=True,
                             show_progress_bar=False, batch_size=128)
            return (v @ e) < ALPHA
        opt = exhaustive(cs_sb, crit_sb)
        rows_c.append(dict(idx=i, model="SBERT (deployed)", n_cands=len(cs_sb), opt=opt,
                           gwie_conv=bool(out["converged"]), gwie_size=len(out["counterfactual_set"])))
    if (i + 1) % 10 == 0:
        log(f"  C {i + 1}/{len(tp)}"); pd.DataFrame(rows_c).to_csv(os.path.join(R, "gwie2_optimal_runs.csv"), index=False)
C = pd.DataFrame(rows_c); C.to_csv(os.path.join(R, "gwie2_optimal_runs.csv"), index=False)
cs = []
for m, d in C.groupby("model"):
    feas = d[d.opt.notna()]; both = feas[feas.gwie_conv]
    cs.append(dict(model=m, n_eligible=len(d), feasible_le_K=len(feas),
                   gwie_conv_of_feasible_pct=100 * feas.gwie_conv.mean() if len(feas) else np.nan,
                   optimal_pct=100 * (both.gwie_size == both.opt).mean() if len(both) else np.nan,
                   within1_pct=100 * ((both.gwie_size - both.opt) <= 1).mean() if len(both) else np.nan,
                   mean_excess=(both.gwie_size - both.opt).mean() if len(both) else np.nan,
                   opt_mean=both.opt.mean() if len(both) else np.nan, gwie_mean=both.gwie_size.mean() if len(both) else np.nan))
pd.DataFrame(cs).round(4).to_csv(os.path.join(R, "gwie2_optimal_summary.csv"), index=False)
log(pd.DataFrame(cs).round(3).to_string())
log("ALL DONE")
