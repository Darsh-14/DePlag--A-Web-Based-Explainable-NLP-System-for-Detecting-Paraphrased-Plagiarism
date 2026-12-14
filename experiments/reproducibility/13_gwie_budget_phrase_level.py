"""GWIE under a fixed compute budget and at phrase level, on fresh Webis-CPC-11 paragraphs.

Pre-registered before running (no tuning on these paragraphs):
  * Data: up to N_LONG paraphrased Webis-CPC-11 paragraphs (suspicious text 30-85 words, source <= 95 words)
    that were NOT among the 160 paragraphs sampled in 12_gwie_cross_encoder.py, kept if P_theta >= tau.
  * Decision model: the DePlag cross-encoder, P_theta = softmax(logits)[1], tau = 0.435, max_length 192.
  * Erasure: every erased word is replaced by '<mask>' (chosen in 11_gwie_erasure_ablation.py).
  * GWIE configurations are the ones selected on the dev pairs in 12: pure [mask baseline, 16 steps, m=1],
    hybrid [mask baseline, 8 steps, m=2]. The hybrid is the primary GWIE method.
  * Two evidence units: single content words (cap K=10) and contiguous spans of 2-4 words containing at
    least one content word (cap K=6 spans).
  * Cost is counted in forward-pass equivalents: each scored text = 1, each IG step = 3 (forward + backward,
    a backward pass costing about two forwards). Scores of texts already seen are cached for every method.
  * Option 1 (budget): a method succeeds at budget B if it reaches P_theta < tau having spent <= B.
    Reported as a curve over BUDGETS; primary budgets 25, 50, 100; plus the unlimited result.
  * Option 2 (phrases): the same methods with spans as the unit.
  * Methods: GWIE hybrid, GWIE pure, best-first (scores every remaining unit each step), leave-one-out
    (static), attention (static, last layer CLS row), random (static).
Environment variables: CODE_ROOT (folder holding explainability/), MODEL_DIR, DATA_DIR, OUT_DIR, N_LONG.
"""
import os, sys, time, re, json, bisect, zlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.environ.get("CODE_ROOT", os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, CODE_ROOT)
from explainability.gwie import STOPWORDS, _canonical_word
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(CODE_ROOT, "models"))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(HERE, "data"))
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "results")); os.makedirs(OUT, exist_ok=True)
N_LONG = int(os.environ.get("N_LONG", 60))
SEED, TAU, MAXLEN = 42, 0.435, 192
K_WORD, K_SPAN, SPAN_LENS, IG_COST = 10, 6, (2, 3, 4), 3
BUDGETS = [10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000]
PRIMARY_B = [25, 50, 100]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
log = lambda *a: print(*a, flush=True)

T = AutoTokenizer.from_pretrained(MODEL_DIR)
M = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, attn_implementation="eager").to(DEV).eval()
EMB = M.get_input_embeddings()
MASK, MASK_ID = T.mask_token, T.mask_token_id
sync = (lambda: torch.cuda.synchronize()) if DEV == "cuda" else (lambda: None)


def content(w):
    k = _canonical_word(w)
    return bool(k) and k not in STOPWORDS and len(k) > 2 and k not in ("erased", "mask")


@torch.no_grad()
def raw_prob(a, texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = T([a] * len(texts[i:i + bs]), texts[i:i + bs], truncation=True, max_length=MAXLEN,
                padding=True, return_tensors="pt").to(DEV)
        out.append(torch.softmax(M(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


class Pair:
    """One (source, suspicious) pair; tracks cost and caches scored texts."""
    def __init__(self, a, b):
        self.a, self.words = a, b.split()
        self.cache, self.cost = {}, 0
        enc = T(a, " ".join(self.words), truncation=True, max_length=MAXLEN, return_offsets_mapping=True)
        seq, offs = enc.sequence_ids(), enc["offset_mapping"]
        starts, pos = [], 0
        for w in self.words:
            starts.append(pos); pos += len(w) + 1
        vis = {bisect.bisect_right(starts, offs[i][0]) - 1 for i in range(len(seq)) if seq[i] == 1}
        self.visible = sorted(vis)            # words that survive truncation

    def text(self, S):
        return " ".join(MASK if i in S else w for i, w in enumerate(self.words))

    def p(self, sets):
        texts = [self.text(S) for S in sets]
        new = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if new:
            for t, v in zip(new, raw_prob(self.a, new)):
                self.cache[t] = float(v)
            self.cost += len(new)
        return np.array([self.cache[t] for t in texts])

    def ig(self, S, steps):
        """IG of P_theta w.r.t. suspicious-text token embeddings, '<mask>' baseline; summed per word position."""
        b = self.text(S)
        enc = T(self.a, b, truncation=True, max_length=MAXLEN, return_offsets_mapping=True, return_tensors="pt")
        seq = enc.sequence_ids(0); offs = enc.pop("offset_mapping")[0].tolist(); enc = enc.to(DEV)
        bm = torch.tensor([s == 1 for s in seq], device=DEV)
        with torch.no_grad():
            x = EMB(enc["input_ids"]); base = x.clone()
            base[0, bm] = EMB(torch.tensor([MASK_ID], device=DEV))[0]
        g = torch.zeros_like(x[0])
        al = (torch.arange(1, steps + 1, device=DEV, dtype=x.dtype) / steps).view(-1, 1, 1)
        for i in range(0, steps, 16):
            z = (base + al[i:i + 16] * (x - base)).detach().requires_grad_(True)
            pr = torch.softmax(M(inputs_embeds=z, attention_mask=enc["attention_mask"].expand(len(z), -1)).logits, -1)[:, 1]
            pr.sum().backward(); g += z.grad.sum(0)
        self.cost += IG_COST * steps
        attr = ((x[0] - base[0]) * g / steps).sum(-1).detach().cpu().numpy()
        starts, pos = [], 0
        for w in self.words:
            starts.append(pos); pos += len(w) + 1
        sc = np.zeros(len(self.words))
        for i in range(len(seq)):
            if seq[i] == 1:
                sc[bisect.bisect_right(starts, offs[i][0]) - 1] += attr[i]
        return sc

    def attention(self):
        b = self.text(set())
        enc = T(self.a, b, truncation=True, max_length=MAXLEN, return_offsets_mapping=True, return_tensors="pt")
        seq = enc.sequence_ids(0); offs = enc.pop("offset_mapping")[0].tolist(); enc = enc.to(DEV)
        with torch.no_grad():
            att = M(**enc, output_attentions=True).attentions[-1][0].mean(0)[0].float().cpu().numpy()
        self.cost += 1
        starts, pos = [], 0
        for w in self.words:
            starts.append(pos); pos += len(w) + 1
        sc = np.zeros(len(self.words))
        for i in range(len(seq)):
            if seq[i] == 1:
                sc[bisect.bisect_right(starts, offs[i][0]) - 1] += att[i]
        return sc


def units(P, kind):
    vis = set(P.visible)
    ok = [i for i in P.visible if content(P.words[i])]
    if kind == "word":
        return [frozenset([i]) for i in ok]
    out = []
    for L in SPAN_LENS:
        for s in range(len(P.words) - L + 1):
            span = frozenset(range(s, s + L))
            if span <= vis and any(content(P.words[i]) for i in span):
                out.append(span)
    return out


# ------------- methods: step(P, U, S, chosen) -> next unit or None -------------
def new_units(U, S, chosen):
    return [u for u in U if u not in chosen and not u <= S]


def gwie(steps, m):
    def f(P, U, S, chosen, st):
        rest = new_units(U, S, chosen)
        if not rest:
            return None
        sc = P.ig(S, steps)
        rest.sort(key=lambda u: -sum(sc[i] for i in u if i not in S))
        if m == 1:
            return rest[0]
        short = rest[:m]
        return short[int(np.argmin(P.p([S | u for u in short])))]
    return f


def best_first(P, U, S, chosen, st):
    rest = new_units(U, S, chosen)
    if not rest:
        return None
    return rest[int(np.argmin(P.p([S | u for u in rest])))]


def static(order_fn):
    def f(P, U, S, chosen, st):
        if "o" not in st:
            st["o"] = order_fn(P, U)
        rest = [u for u in st["o"] if u not in chosen and not u <= S]
        return rest[0] if rest else None
    return f


def o_loo(P, U):
    ps = P.p([u for u in U]); return [U[j] for j in np.argsort(ps, kind="stable")]
def o_att(P, U):
    sc = P.attention(); return sorted(U, key=lambda u: -sum(sc[i] for i in u))
def o_rand(P, U):
    r = np.random.default_rng(zlib.crc32(" ".join(P.words).encode()) + SEED)
    return [U[j] for j in r.permutation(len(U))]

METHODS = {"GWIE hybrid": gwie(8, 2), "GWIE pure": gwie(16, 1), "best-first": best_first,
           "leave-one-out": static(o_loo), "attention": static(o_att), "random": static(o_rand)}


def search(P, U, step, k_max):
    S, chosen, st, cost_conv = set(), [], {}, None
    sync(); t0 = time.perf_counter()
    for _ in range(k_max + 1):
        if P.p([S])[0] < TAU:
            cost_conv = P.cost; break
        if len(chosen) == k_max:
            break
        u = step(P, U, S, chosen, st)
        if u is None:
            break
        chosen.append(u); S = S | u
    sync(); t_conv = time.perf_counter() - t0
    conv = cost_conv is not None
    if conv:      # prune redundant units (reported separately; not part of the budget)
        kept = list(chosen)
        for u in chosen:
            c = [x for x in kept if x != u]
            if c and P.p([frozenset().union(*c)])[0] < TAU:
                kept = c
        chosen = kept
    Sf = frozenset().union(*chosen) if chosen else frozenset()
    return dict(converged=conv, cost_conv=cost_conv if conv else np.nan, cost_total=P.cost,
                sec_conv=t_conv, units=len(chosen), words=len(Sf), n_units=len(U),
                evidence=" | ".join(" ".join(P.words[i] for i in sorted(u)) for u in chosen))


# ----------------------------------- run -----------------------------------
t_all = time.perf_counter()
# sanity: our probability path reproduces the stored cross-encoder probabilities
chk = pd.read_csv(os.path.join(DATA_DIR, "sanity_test20.csv"), keep_default_na=False)
sanity = np.abs(np.array([raw_prob(a, [b])[0] for a, b in zip(chk.text_a, chk.text_b)]) - chk.roberta_proba.values)
log(f"device {DEV}; sanity max |P - stored| over {len(chk)} test pairs: {sanity.max():.2e}")

W = pd.read_csv(os.path.join(DATA_DIR, "webis_fresh.csv"), keep_default_na=False)
W["p"] = [raw_prob(a, [b])[0] for a, b in zip(W.text_a, W.text_b)]
W = W[W.p >= TAU].head(N_LONG).reset_index(drop=True)
log(f"paragraphs: {len(W)} (words median {W.text_b.str.split().str.len().median():.0f})")

rows = []
for kind, k_max in (("word", K_WORD), ("span", K_SPAN)):
    for n, r in W.iterrows():
        for name, fn in METHODS.items():
            P = Pair(r.text_a, r.text_b); U = units(P, kind)
            if not U:
                continue
            P.p([frozenset()])                              # initial score, same cost for every method
            rows.append(dict(kind=kind, idx=n, webis_id=r.webis_id, method=name, **search(P, U, fn, k_max)))
        if (n + 1) % 10 == 0:
            log(f"  {kind} {n + 1}/{len(W)}  ({time.perf_counter() - t_all:.0f}s)")
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "gwie4_runs.csv"), index=False)
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "gwie4_runs.csv"), index=False)

# budget curves
curve = []
for (kind, m), d in D.groupby(["kind", "method"]):
    for B in BUDGETS:
        curve.append(dict(kind=kind, method=m, budget=B, success_pct=100 * (d.converged & (d.cost_conv <= B)).mean()))
    curve.append(dict(kind=kind, method=m, budget="unlimited", success_pct=100 * d.converged.mean()))
C = pd.DataFrame(curve); C.to_csv(os.path.join(OUT, "gwie4_budget_curve.csv"), index=False)

summ = D.groupby(["kind", "method"]).apply(lambda d: pd.Series(dict(
    n=len(d), units_mean=d.n_units.mean(), success_pct=100 * d.converged.mean(),
    cost_conv_median=d.cost_conv.median(), cost_conv_mean=d.cost_conv.mean(),
    words_mean=d[d.converged].words.mean(), units_used_mean=d[d.converged].units.mean(),
    sec_conv_mean=d.sec_conv.mean(), sec_conv_median=d.sec_conv.median(),
    **{f"success_at_{B}": 100 * (d.converged & (d.cost_conv <= B)).mean() for B in PRIMARY_B},
    auc_budget=np.mean([(d.converged & (d.cost_conv <= B)).mean() for B in BUDGETS]))),
    include_groups=False).reset_index()
summ.round(3).to_csv(os.path.join(OUT, "gwie4_summary.csv"), index=False)

tests = []
for kind in ("word", "span"):
    g = D[(D.kind == kind) & (D.method == "GWIE hybrid")].set_index("idx")
    for other in METHODS:
        if other == "GWIE hybrid":
            continue
        o = D[(D.kind == kind) & (D.method == other)].set_index("idx").loc[g.index]
        for B in PRIMARY_B + [None]:
            gs = g.converged & ((g.cost_conv <= B) if B else True)
            os_ = o.converged & ((o.cost_conv <= B) if B else True)
            b01, b10 = int((gs & ~os_).sum()), int((~gs & os_).sum())
            tests.append(dict(kind=kind, vs=other, budget=B or "unlimited", gwie_pct=100 * gs.mean(),
                              other_pct=100 * os_.mean(), gwie_only=b01, other_only=b10,
                              mcnemar_p=binomtest(min(b01, b10), b01 + b10).pvalue if b01 + b10 else 1.0))
        both = g.converged & o.converged
        dc = g[both].cost_conv - o[both].cost_conv
        tests.append(dict(kind=kind, vs=other, budget="cost_conv (both succeed)", n_both=int(both.sum()),
                          gwie_cost_median=g[both].cost_conv.median(), other_cost_median=o[both].cost_conv.median(),
                          wilcoxon_p=wilcoxon(dc).pvalue if (dc != 0).any() else 1.0))
pd.DataFrame(tests).to_csv(os.path.join(OUT, "gwie4_tests.csv"), index=False)
json.dump(dict(device=DEV, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else None, n_paragraphs=len(W),
               sanity_max_abs_diff=float(sanity.max()), seconds_total=time.perf_counter() - t_all),
          open(os.path.join(OUT, "gwie4_meta.json"), "w"))
log(summ.round(2).to_string()); log(pd.DataFrame(tests).round(4).to_string())
log("ALL DONE")
