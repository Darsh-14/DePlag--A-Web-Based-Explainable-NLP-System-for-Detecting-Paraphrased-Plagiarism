"""GWIE-fast: first-order (HotFlip-style) gradient ranking + forward-verified shortlist (GCG-style).

Pre-registered before running:
  * GWIE-fast(M, m): at every step, rank the remaining units by integrated gradients with a '<mask>' baseline and
    M steps (M = 1 is gradient x (input - mask), the first-order estimate of the erasure effect, cost 3), then
    score the top m units with one forward pass each and erase the one that lowers P_theta most.
    m = 'sqrt' means ceil(sqrt(number of remaining units)).
  * Candidate configurations: (M, m) in {(1,2), (1,4), (1,8), (1,sqrt), (2,4), (2,sqrt)}.
  * Selection on DEV data only: 40 short test-set positives disjoint from the 100 short test pairs (K=6, words),
    and 40 flagged Webis-CPC-11 paragraphs disjoint from the 60 test paragraphs (words K=10, spans K=6).
    Rule: highest mean budget-AUC over the three dev settings; ties broken by mean unlimited success.
  * TEST: the selected configuration against GWIE hybrid (8,2), GWIE pure (16,1), best-first, leave-one-out,
    attention and random on the 100 short pairs (words, K=6) and the 60 test paragraphs (words K=10, spans K=6).
  * Everything else (cost accounting, '<mask>' erasure, caching, pruning, budgets) as in 13_gwie_budget_phrase_level.py.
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
N_LONG = int(os.environ.get("N_LONG", 60)); N_DEV = int(os.environ.get("N_DEV", 40)); SMOKE = os.environ.get("SMOKE") == "1"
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



import math
def gwie_fast(steps, m):
    def f(P, U, S, chosen, st):
        rest = new_units(U, S, chosen)
        if not rest:
            return None
        sc = P.ig(S, steps)
        rest.sort(key=lambda u: -sum(sc[i] for i in u if i not in S))
        mm = math.ceil(math.sqrt(len(rest))) if m == "sqrt" else m
        short = rest[:max(1, mm)]
        return short[int(np.argmin(P.p([S | u for u in short])))]
    return f

CONFIGS = {f"GWIE-fast[M={s},m={m}]": gwie_fast(s, m) for s, m in [(1, 2), (1, 4), (1, 8), (1, "sqrt"), (2, 4), (2, "sqrt")]}
if SMOKE:
    CONFIGS = dict(list(CONFIGS.items())[:2]); N_DEV = 2; N_LONG = 2

t_all = time.perf_counter()
chk = pd.read_csv(os.path.join(DATA_DIR, "sanity_test20.csv"), keep_default_na=False)
sanity = np.abs(np.array([raw_prob(a, [b])[0] for a, b in zip(chk.text_a, chk.text_b)]) - chk.roberta_proba.values)
log(f"device {DEV}; sanity max |P - stored| over {len(chk)} test pairs: {sanity.max():.2e}")

W = pd.read_csv(os.path.join(DATA_DIR, "webis_fresh.csv"), keep_default_na=False)
W["p"] = [raw_prob(a, [b])[0] for a, b in zip(W.text_a, W.text_b)]
W = W[W.p >= TAU].reset_index(drop=True)
LT, LD = W.head(N_LONG), W.iloc[60:60 + N_DEV]          # test = the same 60 paragraphs as 13; dev = next ones
SH = pd.read_csv(os.path.join(DATA_DIR, "short_pairs.csv"), keep_default_na=False)
ST, SD = SH[SH.role == "test"], SH[SH.role == "dev"].head(N_DEV)
if SMOKE:
    ST = ST.head(2)
log(f"long test {len(LT)}, long dev {len(LD)}, short test {len(ST)}, short dev {len(SD)}")

def run(sets, methods, tag):
    rows = []
    for setting, df, kind, k_max in sets:
        for n, (_, r) in enumerate(df.iterrows()):
            for name, fn in methods.items():
                P = Pair(r.text_a, r.text_b); U = units(P, kind)
                if not U:
                    continue
                P.p([frozenset()])
                rows.append(dict(setting=setting, idx=n, method=name, **search(P, U, fn, k_max)))
            if (n + 1) % 10 == 0:
                log(f"  {tag} {setting} {n + 1}/{len(df)} ({time.perf_counter() - t_all:.0f}s)")
                pd.DataFrame(rows).to_csv(os.path.join(OUT, f"gwie5_{tag}_runs.csv"), index=False)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, f"gwie5_{tag}_runs.csv"), index=False)
    return D

def item_auc(d):
    return np.mean([(d.converged & (d.cost_conv <= B)).astype(float) for B in BUDGETS], axis=0)

def summarise(D):
    return D.groupby(["setting", "method"]).apply(lambda d: pd.Series(dict(
        n=len(d), units_mean=d.n_units.mean(), success_pct=100 * d.converged.mean(),
        cost_conv_median=d.cost_conv.median(), words_mean=d[d.converged].words.mean(),
        sec_conv_median=d.sec_conv.median(),
        **{f"success_at_{B}": 100 * (d.converged & (d.cost_conv <= B)).mean() for B in PRIMARY_B},
        auc_budget=item_auc(d).mean())), include_groups=False).reset_index()

SETS_DEV = [("short-word", SD, "word", 6), ("long-word", LD, "word", K_WORD), ("long-span", LD, "span", K_SPAN)]
SETS_TEST = [("short-word", ST, "word", 6), ("long-word", LT, "word", K_WORD), ("long-span", LT, "span", K_SPAN)]

# ---- dev: choose the configuration ----
Ddev = run(SETS_DEV, {**CONFIGS, "GWIE hybrid": gwie(8, 2)}, "dev")
Sdev = summarise(Ddev); Sdev.round(4).to_csv(os.path.join(OUT, "gwie5_dev_summary.csv"), index=False)
agg = Sdev[Sdev.method.isin(CONFIGS)].groupby("method")[["auc_budget", "success_pct"]].mean()
sel = agg.sort_values(["auc_budget", "success_pct"], ascending=False).index[0]
log(agg.round(4).to_string()); log(f"SELECTED: {sel}")
json.dump(dict(selected=sel, dev=agg.round(4).reset_index().to_dict("records")),
          open(os.path.join(OUT, "gwie5_selected.json"), "w"), indent=1)

# ---- test ----
TEST_METHODS = {sel: CONFIGS[sel], "GWIE hybrid": gwie(8, 2), "GWIE pure": gwie(16, 1), "best-first": best_first,
                "leave-one-out": static(o_loo), "attention": static(o_att), "random": static(o_rand)}
D = run(SETS_TEST, TEST_METHODS, "test")
S = summarise(D); S.round(4).to_csv(os.path.join(OUT, "gwie5_test_summary.csv"), index=False)
curve = [dict(setting=s, method=m, budget=B, success_pct=100 * (d.converged & (d.cost_conv <= B)).mean())
         for (s, m), d in D.groupby(["setting", "method"]) for B in BUDGETS]
pd.DataFrame(curve).to_csv(os.path.join(OUT, "gwie5_test_curve.csv"), index=False)

tests = []
for setting in D.setting.unique():
    g = D[(D.setting == setting) & (D.method == sel)].set_index("idx")
    for other in TEST_METHODS:
        if other == sel:
            continue
        o = D[(D.setting == setting) & (D.method == other)].set_index("idx").loc[g.index]
        ag, ao = item_auc(g), item_auc(o); da = ag - ao
        row = dict(setting=setting, vs=other, auc_sel=ag.mean(), auc_other=ao.mean(),
                   auc_wilcoxon_p=wilcoxon(da).pvalue if (da != 0).any() else 1.0)
        for B in PRIMARY_B + [None]:
            gs = g.converged & ((g.cost_conv <= B) if B else True)
            os_ = o.converged & ((o.cost_conv <= B) if B else True)
            b01, b10 = int((gs & ~os_).sum()), int((~gs & os_).sum())
            k = B or "unl"
            row.update({f"sel_{k}": 100 * gs.mean(), f"oth_{k}": 100 * os_.mean(), f"gain_{k}": b01, f"loss_{k}": b10,
                        f"p_{k}": binomtest(min(b01, b10), b01 + b10).pvalue if b01 + b10 else 1.0})
        both = g.converged & o.converged; dc = g[both].cost_conv - o[both].cost_conv
        row.update(n_both=int(both.sum()), cost_sel=g[both].cost_conv.median(), cost_oth=o[both].cost_conv.median(),
                   cost_wilcoxon_p=wilcoxon(dc).pvalue if (dc != 0).any() else 1.0,
                   words_sel=g[both].words.mean(), words_oth=o[both].words.mean())
        tests.append(row)
pd.DataFrame(tests).to_csv(os.path.join(OUT, "gwie5_test_tests.csv"), index=False)
json.dump(dict(device=DEV, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else None, selected=sel,
               sanity_max_abs_diff=float(sanity.max()), seconds_total=time.perf_counter() - t_all),
          open(os.path.join(OUT, "gwie5_meta.json"), "w"))
log(S.round(2).to_string()); log(pd.DataFrame(tests).round(4).to_string())
log("ALL DONE")
