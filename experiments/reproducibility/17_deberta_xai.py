"""Sections 4.3 and 4.4 on the primary model: DeBERTa-v3-base (seed 42, max_length 512, natural sampling).

Pre-registered before running (no tuning; every configuration is fixed here):
  Decision: P_theta = softmax(logits)[1] of the cross-encoder on (source, suspicious); tau = the validation-selected
    threshold stored in the run's results.json; max_length 512 (the training length).
  Erasure: a suspicious-text word is replaced by the tokenizer's mask token ('[MASK]').
  Token -> word: a suspicious-text token belongs to the whitespace word containing its LAST character, as in
    explainability/cross_encoder_xai.py (SentencePiece offsets can start on the preceding space, so the first
    character would assign some tokens to the previous word). Only words visible after truncation are candidates.
  Short pairs: the correctly flagged test positives pool = test[(label == 1) & (P_saved >= tau)], P_saved from the
    run's test_predictions.csv (row-aligned with test_pairs.csv, checked); the 100 pairs = pool.sample(100, random_state=42),
    the same rule as 11/12. Webis-CPC-11: the first 60 rows of webis_fresh.csv with P_theta >= tau, as in 13/14/15.

PART A - Section 4.3, deletion test and erasure-mode control, on the 100 pairs
  IG of P_theta w.r.t. the suspicious-text token embeddings, '[MASK]'-embedding baseline, M = 8 steps, summed per word.
  Pairs with fewer than 4 content words are skipped (as in 11). For k in {1, 2, 3} erase the top-k, the bottom-k, or
  k random content words (rng seeded 42, drawn once per pair and k, shared by the three erasure modes).
  Erasure modes: '[MASK]' (model mask token), '[ERASED]' (literal string, the old deployed token), 'delete' (word removed).
  Report mean dP = P(original) - P(erased), flip rate (P < tau), Wilcoxon signed-rank top vs random and top vs bottom
  (Holm over the 6 tests of each mode). Control: the mode with the lowest mean random-erasure flip rate has the
  fewest out-of-distribution artefacts.

PART B - Section 4.4, counterfactual search
  Settings: short-word (100 pairs, content-word units, K = 6); long-word (60 paragraphs, K = 10);
  long-span (60 paragraphs, contiguous 2-4 word spans containing a content word, K = 6).
  Cost in forward-pass equivalents (scored text = 1, IG step = 3), per-pair caching of scored texts, the initial score
  counted for every method, pruning pass after convergence (not part of the budget), as in 13/14/15.
  Methods: best-first, leave-one-out (static), attention (static, last-layer CLS row), random (static),
    random shortlist, attention shortlist (15), GWIE-fast (M = 2, r = ceil(sqrt(n)), IG of P_theta; 14/15),
    GWIE-fast (logit-margin): identical, but IG of the pre-softmax margin z1 - z0,
    GWIE-fast (logit-margin + span NMS), long-span only (word units never overlap, so there it equals
    logit-margin): walk the margin-ranked units and keep a unit only if it shares <= 1 word with every unit kept
    so far, until r = ceil(sqrt(n)) are kept (fewer if the ranked list runs out). n = remaining units, as in 14.
  Metrics: success @50, @100 (cost <= B), budget-AUC (mean success over the 15 budgets 10..1000), unlimited success,
    median cost to converge, mean pruned evidence length in words (converged items).
  Primary tests: each new variant vs random shortlist and vs GWIE-fast, in every setting it runs in:
    Wilcoxon signed-rank on per-item budget-AUC; exact McNemar (binomial) on success@100; Holm over the 8
    comparisons, separately for each of the two test families.
  Secondary tests (own Holm families): GWIE-fast vs random / attention shortlist; NMS vs logit-margin.
Environment: RUN_DIR (holds results.json, test_predictions.csv, best_model/), MODEL_DIR (default RUN_DIR/best_model),
  TEST_CSV, WEBIS_CSV, OUT_DIR, CODE_ROOT (folder holding explainability/),
  ERASURE ('mask' default | 'delete'): how PART B erases a unit. With 'delete' the erased words are removed from the
    suspicious text; everything else in PART B is unchanged (same pairs, units, methods, costs, caching, pruning,
    tests). IG rankings are computed on the current text (erased words removed) with the same '[MASK]'-embedding
    baseline on the remaining suspicious tokens; deletion has no embedding, and the ranking is only a shortlist
    that every method verifies with real (deletion) forward passes.
  PARTS ('AB' default): which parts to run. PART A always compares all three erasure modes itself.
  GWIE_ONCE ('0' default | '1'): also run GWIE-once in PART B. Defined AFTER seeing the mask and delete runs on these
    same items, but before running it: one M = 1 gradient of P_theta x (input - '[MASK]') on the original text
    (cost 3), cached; every step shortlists the top r = ceil(sqrt(n)) remaining units by the cached scores and
    verifies them. Only if the previous erasure did not lower P_theta is the gradient recomputed (cost 3) on the
    current text. Tests: GWIE-once vs random shortlist and vs GWIE-fast in the three settings, Holm over these 6.
"""
import os, sys, time, json, bisect, zlib, math
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.environ.get("CODE_ROOT", os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, CODE_ROOT)
from explainability.cross_encoder_xai import STOPWORDS, _canonical_word
from transformers import AutoTokenizer, AutoModelForSequenceClassification

RUN_DIR = os.environ["RUN_DIR"]
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(RUN_DIR, "best_model"))
TEST_CSV = os.environ.get("TEST_CSV", os.path.join(HERE, "data", "test_pairs.csv"))
WEBIS_CSV = os.environ.get("WEBIS_CSV", os.path.join(HERE, "data", "webis_fresh.csv"))
OUT = os.environ.get("OUT_DIR", "/kaggle/working/xai_deberta"); os.makedirs(OUT, exist_ok=True)

RUN = json.load(open(os.path.join(RUN_DIR, "results.json")))
cfg = RUN["config"]
assert cfg["model"] == "microsoft/deberta-v3-base" and cfg["seed"] == 42 and cfg["sampling"] == "natural" \
    and cfg["max_length"] == 512, cfg
SEED, TAU, MAXLEN = 42, float(RUN["threshold"]), int(cfg["max_length"])
N_SHORT, N_LONG = 100, 60
IG_STEPS_A, MIN_CANDS_A, KS_A = 8, 4, (1, 2, 3)
K_SHORT, K_WORD, K_SPAN, SPAN_LENS = 6, 10, 6, (2, 3, 4)
GWIE_M, IG_COST = 2, 3
BUDGETS = [10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000]
REPORT_B = [25, 50, 100]
ERASURE = os.environ.get("ERASURE", "mask"); PARTS = os.environ.get("PARTS", "AB")
ONCE = os.environ.get("GWIE_ONCE", "0"); assert ONCE in ("0", "1"), ONCE
assert ERASURE in ("mask", "delete") and PARTS in ("A", "B", "AB"), (ERASURE, PARTS)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
log = lambda *a: print(*a, flush=True)

T = AutoTokenizer.from_pretrained(MODEL_DIR)
M = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, attn_implementation="eager").to(DEV).eval()
EMB = M.get_input_embeddings()
MASK, MASK_ID = T.mask_token, T.mask_token_id
assert MASK == "[MASK]" and T.is_fast, (MASK, T.is_fast)
sync = (lambda: torch.cuda.synchronize()) if DEV == "cuda" else (lambda: None)

CONFIG = dict(run_dir=RUN_DIR, model_dir=MODEL_DIR, test_csv=TEST_CSV, webis_csv=WEBIS_CSV, out_dir=OUT,
              model=cfg["model"], family=cfg["family"], train_seed=cfg["train_seed"], tau=TAU, max_length=MAXLEN,
              mask_token=MASK, seed=SEED, n_short=N_SHORT, n_long=N_LONG, ig_steps_deletion=IG_STEPS_A,
              min_cands_deletion=MIN_CANDS_A, ks_deletion=KS_A, k_short=K_SHORT, k_word=K_WORD, k_span=K_SPAN,
              span_lens=SPAN_LENS, gwie_fast_M=GWIE_M, shortlist_r="ceil(sqrt(n_remaining))", ig_cost=IG_COST,
              budgets=BUDGETS, erasure_part_b=ERASURE, parts=PARTS, gwie_once=ONCE, device=DEV, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else None,
              torch=torch.__version__, params_M=round(sum(p.numel() for p in M.parameters()) / 1e6, 1))
log("CONFIG " + json.dumps(CONFIG))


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
        starts, pos = [], 0
        for w in self.words:
            starts.append(pos); pos += len(w) + 1
        self.starts = starts
        enc = T(a, " ".join(self.words), truncation=True, max_length=MAXLEN, return_offsets_mapping=True)
        self.visible = sorted(set(self.word_index(enc.sequence_ids(), enc["offset_mapping"]).values()))

    def word_index(self, seq, offs, S=frozenset()):
        """token position -> ORIGINAL word index, for the text produced by text(S) (S only matters for deletion)."""
        keep = self.kept(S)
        starts, pos = [], 0
        for i in keep:
            starts.append(pos); pos += len(self.words[i]) + 1
        return {t: keep[bisect.bisect_right(starts, offs[t][1] - 1) - 1]
                for t, s in enumerate(seq) if s == 1 and offs[t][1] > offs[t][0]}

    def kept(self, S):
        return [i for i in range(len(self.words)) if not (ERASURE == "delete" and i in S)]

    def text(self, S):
        if ERASURE == "delete":
            return " ".join(self.words[i] for i in self.kept(S))
        return " ".join(MASK if i in S else w for i, w in enumerate(self.words))

    def p(self, sets):
        texts = [self.text(S) for S in sets]
        new = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if new:
            for t, v in zip(new, raw_prob(self.a, new)):
                self.cache[t] = float(v)
            self.cost += len(new)
        return np.array([self.cache[t] for t in texts])

    def ig(self, S, steps, target):
        """IG of target ('prob' = P_theta, 'margin' = z1 - z0) w.r.t. suspicious-text token embeddings,
        '[MASK]' baseline on those tokens; summed per word position."""
        enc = T(self.a, self.text(S), truncation=True, max_length=MAXLEN, return_offsets_mapping=True,
                return_tensors="pt")
        seq = enc.sequence_ids(0); offs = enc.pop("offset_mapping")[0].tolist(); enc = enc.to(DEV)
        bm = torch.tensor([s == 1 for s in seq], device=DEV)
        with torch.no_grad():
            x = EMB(enc["input_ids"]); base = x.clone()
            base[0, bm] = EMB(torch.tensor([MASK_ID], device=DEV))[0]
        extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        g = torch.zeros_like(x[0])
        al = (torch.arange(1, steps + 1, device=DEV, dtype=x.dtype) / steps).view(-1, 1, 1)
        for i in range(0, steps, 16):
            z = (base + al[i:i + 16] * (x - base)).detach().requires_grad_(True)
            n = len(z)
            lg = M(inputs_embeds=z, attention_mask=enc["attention_mask"].expand(n, -1),
                   **{k: v.expand(n, -1) for k, v in extra.items()}).logits.float()
            f = torch.softmax(lg, -1)[:, 1] if target == "prob" else lg[:, 1] - lg[:, 0]
            f.sum().backward(); g += z.grad.sum(0)
        self.cost += IG_COST * steps
        attr = ((x[0] - base[0]) * g / steps).sum(-1).detach().cpu().numpy()
        sc = np.zeros(len(self.words))
        for t, w in self.word_index(seq, offs, S).items():
            sc[w] += attr[t]
        return sc

    def attention(self):
        enc = T(self.a, self.text(set()), truncation=True, max_length=MAXLEN, return_offsets_mapping=True,
                return_tensors="pt")
        seq = enc.sequence_ids(0); offs = enc.pop("offset_mapping")[0].tolist(); enc = enc.to(DEV)
        with torch.no_grad():
            att = M(**enc, output_attentions=True).attentions[-1][0].mean(0)[0].float().cpu().numpy()
        self.cost += 1
        sc = np.zeros(len(self.words))
        for t, w in self.word_index(seq, offs).items():
            sc[w] += att[t]
        return sc


def holm(p):
    p = np.asarray(p, float); n = len(p); adj = np.empty(n); run = 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


# ===================================== data =====================================
t_all = time.perf_counter()
test = pd.read_csv(TEST_CSV, keep_default_na=False)
pred = pd.read_csv(os.path.join(RUN_DIR, "test_predictions.csv"))
assert len(test) == len(pred) and (test.label.values == pred.label.values).all() \
    and (test.source.values == pred.source.values).all(), "test_predictions.csv is not row-aligned with test_pairs.csv"
test["p_saved"] = pred.proba.values
pool = test[(test.label == 1) & (test.p_saved >= TAU)]
TP = pool.sample(N_SHORT, random_state=SEED)
TP["p_now"] = [raw_prob(a, [" ".join(b.split())])[0] for a, b in zip(TP.text_a, TP.text_b)]
diff = np.abs(TP.p_now - TP.p_saved)
log(f"test {test.shape}, predictions {pred.shape}, correctly flagged positives pool {len(pool)}, sampled {TP.shape}")
log(f"sanity: max |P_now - P_saved| over the {len(TP)} pairs = {diff.max():.2e}; "
    f"all still >= tau: {bool((TP.p_now >= TAU).all())}")
assert diff.max() < 0.02 and (TP.p_now >= TAU).all(), "the loaded model does not reproduce the saved test predictions"
TP = TP.reset_index().rename(columns={"index": "test_row"})
TP.drop(columns=["text_a", "text_b"]).to_csv(os.path.join(OUT, "short_pairs_deberta.csv"), index=False)

W = pd.read_csv(WEBIS_CSV, keep_default_na=False)
W["p"] = [raw_prob(a, [" ".join(b.split())])[0] for a, b in zip(W.text_a, W.text_b)]
log(f"webis_fresh {W.shape}, flagged (P >= tau) {int((W.p >= TAU).sum())}")
W = W[W.p >= TAU].head(N_LONG).reset_index(drop=True)
assert len(W) == N_LONG, len(W)
W[["webis_id", "p"]].to_csv(os.path.join(OUT, "webis_paragraphs_deberta.csv"), index=False)
nw = W.text_b.str.split().str.len()
log(f"webis test paragraphs {W.shape}, suspicious words median {nw.median():.0f} (min {nw.min()}, max {nw.max()})")

# ============================ PART A: deletion test (4.3) ============================
n_deletion_pairs = None
if "A" in PARTS:
    log("\n=== PART A: deletion test and erasure-mode control ===")


    def erase(words, pos, mode):
        pos = set(pos)
        if mode == "delete":
            return " ".join(w for i, w in enumerate(words) if i not in pos)
        tok = MASK if mode == "mask" else "[ERASED]"
        return " ".join(tok if i in pos else w for i, w in enumerate(words))


    MODES = ("mask", "erased", "delete")
    rng = np.random.default_rng(SEED)
    rows_a, attr_rows = [], []
    for n, r in TP.iterrows():
        P = Pair(r.text_a, r.text_b)
        cands = [i for i in P.visible if content(P.words[i])]
        if len(cands) < MIN_CANDS_A:
            continue
        sc = P.ig(set(), IG_STEPS_A, "prob")
        order = [cands[j] for j in np.argsort(-sc[cands], kind="stable")]
        attr_rows.append(dict(idx=n, test_row=r.test_row, n_cands=len(cands),
                              ranking=" | ".join(f"{P.words[i]}:{sc[i]:.4f}" for i in order)))
        base = raw_prob(r.text_a, [" ".join(P.words)])[0]
        for k in KS_A:
            var = {"top": order[:k], "bottom": order[-k:], "random": list(rng.choice(order, k, replace=False))}
            for mode in MODES:
                ps = raw_prob(r.text_a, [erase(P.words, v, mode) for v in var.values()])
                for (vn, v), p in zip(var.items(), ps):
                    rows_a.append(dict(idx=n, test_row=r.test_row, k=k, mode=mode, variant=vn, p0=base, p=p,
                                       d_p=base - p, flip=int(p < TAU), words=" | ".join(P.words[i] for i in v)))
        if (n + 1) % 25 == 0:
            log(f"  A {n + 1}/{len(TP)} ({time.perf_counter() - t_all:.0f}s)")
    A = pd.DataFrame(rows_a); A.to_csv(os.path.join(OUT, "deletion_runs.csv"), index=False)
    pd.DataFrame(attr_rows).to_csv(os.path.join(OUT, "deletion_ig_rankings.csv"), index=False)
    log(f"deletion test pairs used: {A.idx.nunique()} of {len(TP)} (skipped < {MIN_CANDS_A} content words)")
    As = A.groupby(["mode", "k", "variant"]).agg(n=("idx", "count"), d_p=("d_p", "mean"), d_p_median=("d_p", "median"),
                                                 flip=("flip", "mean")).reset_index()
    As["flip"] *= 100
    tests_a = []
    for mode in MODES:
        for k in KS_A:
            top = A[(A["mode"] == mode) & (A.k == k) & (A.variant == "top")].set_index("idx")
            for other in ("random", "bottom"):
                o = A[(A["mode"] == mode) & (A.k == k) & (A.variant == other)].set_index("idx").loc[top.index]
                dd = top.d_p - o.d_p
                tests_a.append(dict(mode=mode, k=k, vs=other, n=len(top), top_dp=top.d_p.mean(), other_dp=o.d_p.mean(),
                                    top_flip=100 * top.flip.mean(), other_flip=100 * o.flip.mean(),
                                    p=wilcoxon(top.d_p, o.d_p).pvalue if (dd != 0).any() else 1.0))
    TA = pd.DataFrame(tests_a)
    TA["p_holm"] = np.concatenate([holm(TA[TA["mode"] == m].p) for m in MODES])
    As.round(5).to_csv(os.path.join(OUT, "deletion_summary.csv"), index=False)
    TA.to_csv(os.path.join(OUT, "deletion_tests.csv"), index=False)
    ctrl = A[A.variant == "random"].groupby("mode").agg(random_flip_pct=("flip", "mean"), random_dp=("d_p", "mean"))
    ctrl["random_flip_pct"] *= 100
    ctrl.to_csv(os.path.join(OUT, "erasure_control.csv"))
    log(As.round(4).to_string()); log(TA.round(5).to_string())
    log("random-erasure control by mode:\n" + ctrl.round(4).to_string())
    log(f"lowest random-erasure flip rate: {ctrl.random_flip_pct.idxmin()}")
    n_deletion_pairs = int(A.idx.nunique())

# ======================= PART B: counterfactual search (4.4) =======================
if "B" not in PARTS:
    json.dump(dict(CONFIG, n_short_pool=len(pool), n_short=len(TP), n_deletion_pairs=n_deletion_pairs,
                   sanity_max_abs_diff=float(diff.max()), seconds_total=time.perf_counter() - t_all),
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    log(f"ALL DONE in {time.perf_counter() - t_all:.0f}s"); sys.exit(0)
log(f"\n=== PART B: counterfactual search (erasure: {ERASURE}) ===")


def units(P, kind):
    vis = set(P.visible)
    if kind == "word":
        return [frozenset([i]) for i in P.visible if content(P.words[i])]
    out = []
    for L in SPAN_LENS:
        for s in range(len(P.words) - L + 1):
            span = frozenset(range(s, s + L))
            if span <= vis and any(content(P.words[i]) for i in span):
                out.append(span)
    return out


def new_units(U, S, chosen):
    return [u for u in U if u not in chosen and not u <= S]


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


def r_of(n):
    return max(1, math.ceil(math.sqrt(n)))


def nms(ranked, r):
    kept = []
    for u in ranked:
        if all(len(u & v) <= 1 for v in kept):
            kept.append(u)
            if len(kept) == r:
                break
    return kept


def gwie_fast(target, use_nms=False):
    def f(P, U, S, chosen, st):
        rest = new_units(U, S, chosen)
        if not rest:
            return None
        sc = P.ig(S, GWIE_M, target)
        rest.sort(key=lambda u: -sum(sc[i] for i in u if i not in S))
        short = nms(rest, r_of(len(rest))) if use_nms else rest[:r_of(len(rest))]
        return short[int(np.argmin(P.p([S | u for u in short])))]
    return f


def gwie_once(P, U, S, chosen, st):
    rest = new_units(U, S, chosen)
    if not rest:
        return None
    cur = P.p([S])[0]                                    # already scored by search(), so no extra cost
    if "sc" not in st or cur >= st["p_prev"]:
        st["sc"] = P.ig(S, 1, "prob"); st["n_grad"] = st.get("n_grad", 0) + 1
    st["p_prev"] = cur
    sc = st["sc"]
    rest.sort(key=lambda u: -sum(sc[i] for i in u if i not in S))
    short = rest[:r_of(len(rest))]
    return short[int(np.argmin(P.p([S | u for u in short])))]


def shortlist(rank):
    def f(P, U, S, chosen, st):
        rest = new_units(U, S, chosen)
        if not rest:
            return None
        short = rank(P, rest, S, chosen, st)[:r_of(len(rest))]
        return short[int(np.argmin(P.p([S | u for u in short])))]
    return f


def rank_random(P, rest, S, chosen, st):
    r = np.random.default_rng(zlib.crc32(" ".join(P.words).encode()) + SEED + 1000 * len(chosen))
    return [rest[j] for j in r.permutation(len(rest))]


def rank_att(P, rest, S, chosen, st):
    if "att" not in st:
        st["att"] = P.attention()
    sc = st["att"]
    return sorted(rest, key=lambda u: -sum(sc[i] for i in u))


GF, LM, NMS = "GWIE-fast", "GWIE-fast (logit-margin)", "GWIE-fast (logit-margin + span NMS)"
RS, AS = "random shortlist", "attention shortlist"
BASE_METHODS = {"best-first": best_first, "leave-one-out": static(o_loo), "attention": static(o_att),
                "random": static(o_rand), RS: shortlist(rank_random), AS: shortlist(rank_att),
                GF: gwie_fast("prob"), LM: gwie_fast("margin")}
GO = "GWIE-once"
if ONCE == "1":
    BASE_METHODS[GO] = gwie_once
SETS = [("short-word", TP, "word", K_SHORT, BASE_METHODS),
        ("long-word", W, "word", K_WORD, BASE_METHODS),
        ("long-span", W, "span", K_SPAN, {**BASE_METHODS, NMS: gwie_fast("margin", use_nms=True)})]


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
                n_grad=st.get("n_grad", np.nan),
                p_final=float(P.p([Sf])[0]),
                evidence=" | ".join(" ".join(P.words[i] for i in sorted(u)) for u in chosen))


rows = []
for setting, df, kind, k_max, methods in SETS:
    for n, r in df.iterrows():
        for name, fn in methods.items():
            P = Pair(r.text_a, r.text_b); U = units(P, kind)
            if not U:
                continue
            P.p([frozenset()])                              # initial score, same cost for every method
            rows.append(dict(setting=setting, idx=n, method=name, **search(P, U, fn, k_max)))
        if (n + 1) % 10 == 0:
            log(f"  B {setting} {n + 1}/{len(df)} ({time.perf_counter() - t_all:.0f}s)")
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "cf_runs.csv"), index=False)
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "cf_runs.csv"), index=False)


def item_auc(d):
    return np.mean([(d.converged & (d.cost_conv <= B)).astype(float).values for B in BUDGETS], axis=0)


S = D.groupby(["setting", "method"]).apply(lambda d: pd.Series(dict(
    n=len(d), units_mean=d.n_units.mean(),
    **{f"success_at_{B}": 100 * (d.converged & (d.cost_conv <= B)).mean() for B in REPORT_B},
    success_unl=100 * d.converged.mean(), auc_budget=item_auc(d).mean(),
    cost_conv_median=d.cost_conv.median(), words_mean=d[d.converged].words.mean(),
    units_used_mean=d[d.converged].units.mean(), sec_conv_median=d.sec_conv.median())),
    include_groups=False).reset_index()
S.round(4).to_csv(os.path.join(OUT, "cf_summary.csv"), index=False)
curve = [dict(setting=s, method=m, budget=B, success_pct=100 * (d.converged & (d.cost_conv <= B)).mean())
         for (s, m), d in D.groupby(["setting", "method"]) for B in BUDGETS]
pd.DataFrame(curve).to_csv(os.path.join(OUT, "cf_budget_curve.csv"), index=False)


def compare(setting, a, b):
    g = D[(D.setting == setting) & (D.method == a)].set_index("idx")
    o = D[(D.setting == setting) & (D.method == b)].set_index("idx").loc[g.index]
    ag, ao = item_auc(g), item_auc(o); da = ag - ao
    row = dict(setting=setting, method=a, vs=b, n=len(g), auc_method=ag.mean(), auc_vs=ao.mean(),
               auc_wilcoxon_p=wilcoxon(da).pvalue if (da != 0).any() else 1.0)
    for B in [50, 100, None]:
        gs = g.converged & ((g.cost_conv <= B) if B else True)
        os_ = o.converged & ((o.cost_conv <= B) if B else True)
        b01, b10 = int((gs & ~os_).sum()), int((~gs & os_).sum())
        k = B or "unl"
        row.update({f"method_{k}": 100 * gs.mean(), f"vs_{k}": 100 * os_.mean(), f"only_method_{k}": b01,
                    f"only_vs_{k}": b10, f"mcnemar_p_{k}": binomtest(min(b01, b10), b01 + b10).pvalue if b01 + b10 else 1.0})
    both = g.converged & o.converged
    row.update(n_both=int(both.sum()), cost_method=g[both].cost_conv.median(), cost_vs=o[both].cost_conv.median(),
               words_method=g[both].words.mean(), words_vs=o[both].words.mean())
    return row


def family(pairs, tag):
    F = pd.DataFrame([compare(*p) for p in pairs]); F.insert(0, "family", tag)
    F["auc_wilcoxon_p_holm"] = holm(F.auc_wilcoxon_p); F["mcnemar_p_100_holm"] = holm(F.mcnemar_p_100)
    return F


settings = [s[0] for s in SETS]
primary = [(s, LM, v) for s in settings for v in (RS, GF)] + [("long-span", NMS, v) for v in (RS, GF)]
secondary = [(s, GF, v) for s in settings for v in (RS, AS)] + [("long-span", NMS, LM)]
fams = [family(primary, "primary"), family(secondary, "secondary")]
if ONCE == "1":
    fams.append(family([(s, GO, v) for s in settings for v in (RS, GF)], "gwie-once"))
    log("GWIE-once gradient computations per item:\n" + D[D.method == GO].groupby("setting").n_grad.describe().round(2).to_string())
TB = pd.concat(fams, ignore_index=True)
TB.to_csv(os.path.join(OUT, "cf_tests.csv"), index=False)

meta = dict(CONFIG, n_short_pool=len(pool), n_short=len(TP), n_deletion_pairs=n_deletion_pairs,
            n_webis_flagged=len(W), sanity_max_abs_diff=float(diff.max()), seconds_total=time.perf_counter() - t_all)
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
pd.set_option("display.width", 250)
log(S.round(2).to_string())
log(TB[["family", "setting", "method", "vs", "auc_method", "auc_vs", "auc_wilcoxon_p", "auc_wilcoxon_p_holm",
        "method_100", "vs_100", "only_method_100", "only_vs_100", "mcnemar_p_100", "mcnemar_p_100_holm"]]
    .round(4).to_string())
log(f"ALL DONE in {time.perf_counter() - t_all:.0f}s")
