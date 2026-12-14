"""Improving GWIE on the decision model (cross-encoder), with a held-out protocol.

Changes tested (all with the '<mask>' erasure chosen in 11_gwie_erasure_ablation.py, tau = 0.435, prune pass):
  1. IG baseline = the '<mask>' embedding on the suspicious-text tokens (matches the erasure actually made)
     instead of the zero vector.
  2. More IG steps (32 instead of 8); steps are batched.
  3. Hybrid: IG shortlists the top-m words, a forward pass verifies each, the best one is erased.
  4. Length scaling on longer paraphrased paragraphs (Webis-CPC-11), where scoring every word is costlier.

Protocol (no tuning on the test pairs):
  STAGE=dev   tune on DEV_N pairs drawn from the flagged test positives, excluding the 100 pairs of 03/11.
              Selection rule fixed in advance: highest convergence; within 2 points, smaller mean set,
              then lower mean time. Picked separately for pure GWIE (m = 1) and hybrid (m > 1).
  STAGE=test  run the two selected configurations and the four baselines once on the 100 pairs of 03/11.
  STAGE=long  run them on paraphrased Webis-CPC-11 paragraphs (K = 10 because paragraphs are longer).
Cost is reported as wall time and as model evaluations (forward passes; each IG step = 1 forward + 1 backward).
The deployed code in explainability/ is not modified.
"""
import os, sys, time, re, json, glob, zlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from sentence_transformers import CrossEncoder
from explainability.gwie import STOPWORDS, _canonical_word

torch.set_grad_enabled(True)
STAGE = os.environ.get("STAGE", "dev")
SEED, TAU, K = 42, 0.435, 6
DEV_N = int(os.environ.get("DEV_N", 60)); TEST_N = int(os.environ.get("N_PAIRS", 100))
LONG_N, K_LONG = int(os.environ.get("LONG_N", 40)), 10
R = os.path.join(HERE, "results"); os.makedirs(R, exist_ok=True)
DS = "D:/DePlag_datasets"

test = pd.read_csv(os.path.join(HERE, "data", "test_with_roberta.csv"), keep_default_na=False)
pool = test[(test.label == 1) & (test.roberta_proba >= TAU)]
tp_test = pool.sample(TEST_N, random_state=SEED)                       # identical to 03 / 11
tp_dev = pool.drop(pool.sample(100, random_state=SEED).index).sample(DEV_N, random_state=7)

ce = CrossEncoder("models", device="cpu", max_length=192)
M, T = ce.model.eval(), ce.tokenizer
EMB = M.get_input_embeddings()
TOK = T.mask_token
MASK_ID = T.mask_token_id
log = lambda *a: print(*a, flush=True)
NFWD = [0]   # running count of model evaluations


def content(w):
    k = _canonical_word(w)
    return bool(k) and k not in STOPWORDS and len(k) > 2 and k not in ("erased", "mask")


def mask_words(text, words, tok=TOK):
    for w in words:
        text = re.sub(rf"(?<!\w){re.escape(w.strip())}(?!\w)", tok, text, count=1, flags=re.IGNORECASE)
    return text


def prob(a, texts):
    out = [np.zeros(0)]
    for i in range(0, len(texts), 64):
        p = np.asarray(ce.predict([(a, t) for t in texts[i:i + 64]], show_progress_bar=False))
        if p.ndim == 2:
            p = np.exp(p - p.max(1, keepdims=True)); p = p[:, 1] / p.sum(1)
        out.append(p)
    NFWD[0] += len(texts)
    return np.concatenate(out)


def words_from_tokens(toks, scores):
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


def ce_ig(a, b, baseline="zero", steps=8, chunk=16):
    """Signed IG of P_theta w.r.t. the suspicious-text token embeddings. baseline: 'zero' or 'mask'."""
    enc = T(a, b, return_tensors="pt", truncation="longest_first", max_length=192)
    seq = enc.sequence_ids(0)
    bm = torch.tensor([s == 1 for s in seq])
    with torch.no_grad():
        x = EMB(enc["input_ids"])
        base = x.clone()
        base[0, bm] = 0 if baseline == "zero" else EMB(torch.tensor([MASK_ID]))[0]
    g = torch.zeros_like(x[0])
    alphas = torch.arange(1, steps + 1, dtype=x.dtype) / steps
    for i in range(0, steps, chunk):
        al = alphas[i:i + chunk].view(-1, 1, 1)
        z = (base + al * (x - base)).detach().requires_grad_(True)
        am = enc["attention_mask"].expand(len(al), -1)
        p = torch.softmax(M(inputs_embeds=z, attention_mask=am).logits, -1)[:, 1]
        p.sum().backward(); g += z.grad.sum(0)
    NFWD[0] += steps
    attr = ((x[0] - base[0]) * g / steps).sum(-1)
    toks = T.convert_ids_to_tokens(enc["input_ids"][0])
    idx = [i for i in range(len(seq)) if seq[i] == 1]
    return words_from_tokens([toks[i] for i in idx], [attr[i].item() for i in idx])


def ce_attention(a, b):
    enc = T(a, b, return_tensors="pt", truncation="longest_first", max_length=192)
    with torch.no_grad():
        att = M(**enc, output_attentions=True).attentions[-1][0].mean(0)[0]
    NFWD[0] += 1
    seq = enc.sequence_ids(0); toks = T.convert_ids_to_tokens(enc["input_ids"][0])
    idx = [i for i in range(len(seq)) if seq[i] == 1]
    return words_from_tokens([toks[i] for i in idx], [att[i].item() for i in idx])


def candidates(a, b):
    """Content words of the suspicious text, as the model's tokenizer sees them (same set for every method)."""
    enc = T(a, b, truncation="longest_first", max_length=192)
    seq = enc.sequence_ids(0); toks = T.convert_ids_to_tokens(enc["input_ids"])
    idx = [i for i in range(len(seq)) if seq[i] == 1]
    return list(words_from_tokens([toks[i] for i in idx], [0.0] * len(idx)).keys())


def search(a, b, cands, step_fn, k_max):
    """Greedy erasure: step_fn returns the next word to erase (or None). Stop when P < tau; then prune."""
    crit = lambda t: prob(a, [t])[0] < TAU
    NFWD[0] = 0
    chosen, cur, t0 = [], b, time.perf_counter()
    for _ in range(k_max):
        if crit(cur):
            break
        w = step_fn(a, b, cur, chosen, cands)
        if w is None:
            break
        chosen.append(w); cur = mask_words(b, chosen)
    conv = bool(chosen) and crit(mask_words(b, chosen))
    if conv:
        kept = list(chosen)
        for w in chosen:
            c = [x for x in kept if x != w]
            if c and crit(mask_words(b, c)):
                kept = c
        chosen = kept
    return dict(converged=conv, size=len(chosen), seconds=time.perf_counter() - t0, evals=NFWD[0],
                set=" | ".join(chosen))


# ---------------- step functions ----------------
def gwie_step(baseline, steps, m):
    def f(a, b, cur, chosen, cands):
        ig = ce_ig(a, cur, baseline, steps)
        order = [w for w in sorted(ig, key=lambda w: -ig[w]) if w in cands and w not in chosen]
        if not order:
            return None
        if m == 1:
            return order[0]
        short = order[:m]
        ps = prob(a, [mask_words(b, chosen + [w]) for w in short])
        return short[int(np.argmin(ps))]
    return f


def static_step(order_fn):
    cache = {}
    def f(a, b, cur, chosen, cands):
        if not chosen:
            cache["o"] = order_fn(a, b, cands)
        nxt = [w for w in cache["o"] if w not in chosen]
        return nxt[0] if nxt else None
    return f


def best_first(a, b, cur, chosen, cands):
    rest = [w for w in cands if w not in chosen]
    if not rest:
        return None
    ps = prob(a, [mask_words(b, chosen + [w]) for w in rest])
    return rest[int(np.argmin(ps))]


o_random = lambda a, b, c: list(np.random.default_rng(zlib.crc32(b.encode()) + SEED).permutation(c))
def o_loo(a, b, c):
    ps = prob(a, [mask_words(b, [w]) for w in c]); return [c[j] for j in np.argsort(ps)]
def o_att(a, b, c):
    at = ce_attention(a, b)
    return [w for w in sorted(at, key=lambda w: -at[w]) if w in c] + [w for w in c if w not in at]

BASELINES = {"random": static_step(o_random), "leave-one-out": static_step(o_loo),
             "attention": static_step(o_att), "best-first": best_first}


def cfg_name(bl, st, m):
    return f"GWIE[{bl},{st},m={m}]"


def run(pairs, methods, k_max, out_csv, tag):
    rows = []
    done = set()
    if os.path.exists(out_csv) and os.environ.get("RESUME") == "1":
        old = pd.read_csv(out_csv, keep_default_na=False); rows = old.to_dict("records")
        done = set(zip(old.idx, old.method))
    for n, (i, r) in enumerate(pairs.iterrows(), 1):
        c = candidates(r.text_a, r.text_b)
        if not c:
            continue
        for name, fn in methods.items():
            if (i, name) in done:
                continue
            rows.append(dict(idx=i, method=name, n_cands=len(c), n_words=len(r.text_b.split()),
                             **search(r.text_a, r.text_b, c, fn, k_max)))
        if n % 10 == 0:
            log(f"  {tag} {n}/{len(pairs)}"); pd.DataFrame(rows).to_csv(out_csv, index=False)
    D = pd.DataFrame(rows); D.to_csv(out_csv, index=False)
    return D


def summarise(D):
    return D.groupby("method").apply(lambda d: pd.Series(dict(
        n=len(d), converged_pct=100 * d.converged.mean(),
        size_mean=d[d.converged]["size"].mean(), size_median=d[d.converged]["size"].median(),
        sec_mean=d.seconds.mean(), sec_p95=d.seconds.quantile(.95), evals_mean=d.evals.mean())),
        include_groups=False).reset_index()


def pick(S, m_one):
    s = S[S.method.str.startswith("GWIE[") & (S.method.str.endswith("m=1]") == m_one)].copy()
    top = s.converged_pct.max()
    s = s[s.converged_pct >= top - 2].sort_values(["size_mean", "sec_mean"])
    return s.method.iloc[0]


def parse(name):
    bl, st, m = name[5:-1].split(","); return bl, int(st), int(m[2:])


def tests(D, ref):
    out = []
    g = D[D.method == ref].set_index("idx")
    for other in D.method.unique():
        if other == ref:
            continue
        o = D[D.method == other].set_index("idx").loc[g.index]
        b01 = int((g.converged & ~o.converged).sum()); b10 = int((~g.converged & o.converged).sum())
        both = g.converged & o.converged
        diff = (g[both]["size"] != o[both]["size"]).any()
        out.append(dict(ref=ref, vs=other, ref_only_conv=b01, other_only_conv=b10,
                        mcnemar_p=binomtest(min(b01, b10), b01 + b10).pvalue if b01 + b10 else 1.0,
                        n_both=int(both.sum()), ref_size=g[both]["size"].mean(), other_size=o[both]["size"].mean(),
                        size_wilcoxon_p=wilcoxon(g[both]["size"], o[both]["size"]).pvalue if diff else 1.0,
                        ref_sec=g.seconds.mean(), other_sec=o.seconds.mean()))
    return pd.DataFrame(out)


# =====================================================================================
if STAGE == "dev":
    grid = [("zero", 8, 1), ("mask", 8, 1), ("zero", 32, 1), ("mask", 32, 1), ("mask", 8, 3), ("mask", 32, 3)]
    extra = os.environ.get("GRID")
    if extra:
        grid = [(g.split(":")[0], int(g.split(":")[1]), int(g.split(":")[2])) for g in extra.split(";")]
    methods = {cfg_name(*g): gwie_step(*g) for g in grid}
    log(f"DEV: {len(tp_dev)} pairs, configs: {list(methods)}")
    D = run(tp_dev, methods, K, os.path.join(R, "gwie3_dev_runs.csv"), "dev")
    S = summarise(D); S.round(4).to_csv(os.path.join(R, "gwie3_dev_summary.csv"), index=False)
    sel = dict(pure=pick(S, True), hybrid=pick(S, False) if (~S.method.str.endswith("m=1]")).any() else None)
    json.dump(sel, open(os.path.join(R, "gwie3_selected.json"), "w"))
    log(S.round(3).to_string()); log("selected:", sel)

elif STAGE == "test":
    sel = json.load(open(os.path.join(R, "gwie3_selected.json")))
    methods = {f"GWIE-improved {sel['pure']}": gwie_step(*parse(sel["pure"]))}
    if sel.get("hybrid"):
        methods[f"GWIE-hybrid {sel['hybrid']}"] = gwie_step(*parse(sel["hybrid"]))
    if os.environ.get("ORIG") == "1":   # otherwise the original GWIE-CE runs of 11 (same pairs) are reused
        methods["GWIE-original [zero,8,m=1]"] = gwie_step("zero", 8, 1)
    methods.update(BASELINES)
    log(f"TEST: {len(tp_test)} pairs, methods: {list(methods)}")
    D = run(tp_test, methods, K, os.path.join(R, "gwie3_test_runs.csv"), "test")
    S = summarise(D); S.round(4).to_csv(os.path.join(R, "gwie3_test_summary.csv"), index=False)
    tt = pd.concat([tests(D, m) for m in methods if m.startswith("GWIE-improved") or m.startswith("GWIE-hybrid")])
    tt.to_csv(os.path.join(R, "gwie3_test_tests.csv"), index=False)
    # optimality vs the exhaustive minimum from 11 (same pairs, same mask, same candidates, sets <= 6)
    opt = pd.read_csv(os.path.join(R, "gwie2_optimal_runs.csv"))
    opt = opt[opt.model == "cross-encoder"].set_index("idx").opt
    D2 = D.assign(pos=D.idx.map({ix: k for k, ix in enumerate(tp_test.index)}))
    oc = []
    for m, d in D2.groupby("method"):
        d = d[d.pos.isin(opt.index)].copy(); d["opt"] = d.pos.map(opt)
        f = d[d.opt.notna()]; both = f[f.converged]
        oc.append(dict(method=m, feasible=len(f), conv_pct=100 * f.converged.mean(),
                       optimal_pct=100 * (both["size"] == both.opt).mean(),
                       within1_pct=100 * ((both["size"] - both.opt) <= 1).mean()))
    pd.DataFrame(oc).round(3).to_csv(os.path.join(R, "gwie3_test_optimal.csv"), index=False)
    log(S.round(3).to_string()); log(tt.round(4).to_string()); log(pd.DataFrame(oc).round(2).to_string())

elif STAGE == "long":
    sel = json.load(open(os.path.join(R, "gwie3_selected.json")))
    base = os.path.join(DS, "webis_cpc_11", "extracted", "Webis-CPC-11")
    rd = lambda p: " ".join(open(p, encoding="utf-8", errors="ignore").read().split())
    rows = []
    for mfile in sorted(glob.glob(os.path.join(base, "*-metadata.txt"))):
        i = os.path.basename(mfile).split("-")[0]
        if not re.search(r"Paraphrase:\s*yes", open(mfile, encoding="utf-8", errors="ignore").read(), re.I):
            continue
        a, b = rd(os.path.join(base, f"{i}-original.txt")), rd(os.path.join(base, f"{i}-paraphrase.txt"))
        if 30 <= len(b.split()) <= 85 and len(a.split()) <= 95:
            rows.append(dict(text_a=a, text_b=b))
    L = pd.DataFrame(rows)
    L = L.sample(min(len(L), 4 * LONG_N), random_state=SEED)
    L["p"] = [prob(a, [b])[0] for a, b in zip(L.text_a, L.text_b)]
    L = L[L.p >= TAU].head(LONG_N).reset_index(drop=True)
    methods = {f"GWIE-improved {sel['pure']}": gwie_step(*parse(sel["pure"]))}
    if sel.get("hybrid"):
        methods[f"GWIE-hybrid {sel['hybrid']}"] = gwie_step(*parse(sel["hybrid"]))
    methods.update({k: BASELINES[k] for k in ("leave-one-out", "best-first", "random")})
    log(f"LONG: {len(L)} Webis-CPC paragraphs, words {L.text_b.str.split().str.len().describe().round(1).to_dict()}")
    D = run(L, methods, K_LONG, os.path.join(R, "gwie3_long_runs.csv"), "long")
    S = summarise(D); S.round(4).to_csv(os.path.join(R, "gwie3_long_summary.csv"), index=False)
    log(S.round(3).to_string())
log("ALL DONE")
