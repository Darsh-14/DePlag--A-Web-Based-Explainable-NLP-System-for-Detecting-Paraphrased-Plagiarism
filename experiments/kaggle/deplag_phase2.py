"""DePlag Phase 2 evaluation (Kaggle). Reads Phase 1 outputs attached as kernel sources.

Subcommands
  ablation   component ablation with NO test-set fitting: logistic-regression stackers are fitted on the 10k
             validation pairs and evaluated once on the 10k test pairs; exact McNemar vs the primary cross-encoder
             stacker fitted the same way. Also length robustness and calibration of the primary model.
  external   zero-shot evaluation on six external corpora (no retraining, no threshold retuning) for DeBERTa-v3,
             RoBERTa, fine-tuned SBERT, TF-IDF and Jaccard. Cross-encoders use 512-token sliding-window max-pooling.

Primary model: cross_deberta-v3-base_L512_natural / seed42 (the XAI checkpoint).
Every threshold comes from the in-domain validation split: cross-encoders and SBERT use the threshold their own
Phase 1 run selected (results.json), Jaccard and TF-IDF use the quantile-grid rule of reproducibility/06+07.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, glob, json, re, sys, time, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deplag_phase1 import load_splits, metric_dict, score_pairs  # noqa: E402

SEED = 42
ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working/deplag_phase2" if ON_KAGGLE else os.path.join(os.getcwd(), "outputs", "phase2")
PRIMARY = "cross_deberta-v3-base_L512_natural"
SYSTEMS = {  # display name -> Phase 1 family
    "DeBERTa-v3 cross-encoder": "cross_deberta-v3-base_L512_natural",
    "RoBERTa cross-encoder": "cross_roberta-base_L512_natural",
    "SBERT bi-encoder (fine-tuned)": "bi_minilm-l6-v2_L256_online_contrastive_natural",
}


def run_dir(family, seed=42):
    """Locate a Phase 1 run directory among attached inputs (kernel output mounts vary in depth)."""
    hits = sorted(glob.glob(f"/kaggle/input/**/deplag_phase1/{family}/seed{seed}/results.json", recursive=True))
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "deplag_phase1", family, f"seed{seed}",
                         "results.json")
    if os.path.isfile(local):
        hits.append(local)
    if not hits:
        raise FileNotFoundError(f"Phase 1 run {family}/seed{seed} not attached (add its kernel as a kernel source)")
    d = os.path.dirname(hits[0])
    print(f"RUN {family}/seed{seed}: {d}", flush=True)
    return d


def mcnemar(base_ok, other_ok):
    from scipy.stats import binomtest
    b10, b01 = int((base_ok & ~other_ok).sum()), int((~base_ok & other_ok).sum())
    return b10, b01, (binomtest(min(b10, b01), b10 + b01, 0.5).pvalue if b10 + b01 else 1.0)


def words(t):
    return set(re.findall(r"[a-z0-9]+", str(t).lower()))


def jaccard(df):
    return np.array([len(words(a) & words(b)) / max(len(words(a) | words(b)), 1) for a, b in zip(df.text_a, df.text_b)])


def fit_tfidf(train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    tf.fit(pd.concat([train.text_a, train.text_b]).sample(100000, random_state=SEED))
    return lambda df: np.asarray(tf.transform(df.text_a).multiply(tf.transform(df.text_b)).sum(1)).ravel()


def best_thr(y, s):  # reproducibility/07 rule
    from sklearn.metrics import accuracy_score
    ts = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(ts[int(np.argmax([accuracy_score(y, s >= t) for t in ts]))])


# ------------------------------------------------------------------------------------------- ablation
def run_ablation(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss
    os.makedirs(a.out, exist_ok=True)
    splits = load_splits(a.data_dir)
    val, test = splits["val"], splits["test"]
    yv, yt = val.label.values, test.label.values

    prim = run_dir(PRIMARY, a.seed)
    sbd = run_dir(SYSTEMS["SBERT bi-encoder (fine-tuned)"], a.seed)
    pv, pt = (pd.read_csv(os.path.join(prim, f"{s}_predictions.csv")) for s in ("val", "test"))
    sv, st = (pd.read_csv(os.path.join(sbd, f"{s}_predictions.csv")) for s in ("val", "test"))
    for split_df, pred_df in ((val, pv), (test, pt), (val, sv), (test, st)):  # row alignment with the split CSVs
        assert len(pred_df) == len(split_df) and (pred_df.label.values == split_df.label.values).all() \
            and (pred_df.source.values == split_df.source.values).all(), "prediction rows not aligned with split"
    prim_thr = json.load(open(os.path.join(prim, "results.json")))["threshold"]

    tfc = fit_tfidf(splits["train"])
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    F = {"val": {"ce": logit(pv.proba.values), "jac": jaccard(val), "tfidf": tfc(val), "sbert": sv.cosine.values},
         "test": {"ce": logit(pt.proba.values), "jac": jaccard(test), "tfidf": tfc(test), "sbert": st.cosine.values}}
    configs = {"DeBERTa-v3 cross-encoder only": ["ce"], "+ Jaccard": ["ce", "jac"], "+ TF-IDF cosine": ["ce", "tfidf"],
               "+ SBERT cosine": ["ce", "sbert"], "+ Jaccard + TF-IDF + SBERT": ["ce", "jac", "tfidf", "sbert"],
               "No cross-encoder (Jaccard + TF-IDF + SBERT)": ["jac", "tfidf", "sbert"],
               "SBERT cosine only": ["sbert"], "Jaccard only": ["jac"]}
    rows, base_ok = [], None
    for name, keys in configs.items():
        Xv = np.c_[tuple(F["val"][k] for k in keys)]
        Xt = np.c_[tuple(F["test"][k] for k in keys)]
        lr = LogisticRegression(max_iter=1000).fit(Xv, yv)          # fitted on validation only
        pr = lr.predict_proba(Xt)[:, 1]                             # evaluated once on test
        ok = (pr >= 0.5).astype(int) == yt
        if base_ok is None:
            base_ok = ok
        b10, b01, p = mcnemar(base_ok, ok)
        m = metric_dict(yt, pr, 0.5)
        rows.append(dict(configuration=name, features="+".join(keys), accuracy=m["accuracy"], f1=m["f1"], mcc=m["mcc"],
                         auc=m["roc_auc"], base_only_correct=b10, config_only_correct=b01, mcnemar_p_vs_base=p,
                         coefficients=json.dumps(dict(zip(keys, np.round(lr.coef_[0], 4).tolist()))),
                         intercept=float(lr.intercept_[0])))
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(a.out, "abl_components.csv"), index=False)
    raw = metric_dict(yt, pt.proba.values, prim_thr)
    print(f"REFERENCE DeBERTa raw probability at its validation threshold {prim_thr:.3f}: {json.dumps(raw)}")
    print(comp.drop(columns=["coefficients"]).round(4).to_string())

    # length robustness (word-count quartiles), primary model at its validation threshold
    wl = test.text_a.str.split().str.len() + test.text_b.str.split().str.len()
    q = pd.qcut(wl, 4, labels=False, duplicates="drop")
    pred = (pt.proba.values >= prim_thr).astype(int)
    lb = []
    for k in sorted(q.unique()):
        msk = (q == k).values
        mm = metric_dict(yt[msk], pt.proba.values[msk], prim_thr)
        lb.append(dict(quartile=int(k) + 1, words_min=int(wl[msk].min()), words_max=int(wl[msk].max()), n=int(msk.sum()),
                       pos_rate=float(yt[msk].mean()), accuracy=mm["accuracy"], f1=mm["f1"], mcc=mm["mcc"]))
    pd.DataFrame(lb).to_csv(os.path.join(a.out, "abl_length.csv"), index=False)
    print(pd.DataFrame(lb).round(4).to_string())

    # calibration (10 equal-width bins)
    rp = pt.proba.values
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(rp, bins) - 1, 0, 9)
    cal = pd.DataFrame([dict(bin=f"[{bins[b]:.1f},{bins[b + 1]:.1f})", n=int((idx == b).sum()), mean_conf=rp[idx == b].mean(),
                             frac_pos=yt[idx == b].mean()) for b in range(10) if (idx == b).any()])
    ece = float((cal.n / len(yt) * (cal.mean_conf - cal.frac_pos).abs()).sum())
    cal.to_csv(os.path.join(a.out, "abl_calibration.csv"), index=False)
    summ = dict(ece=ece, brier=float(brier_score_loss(yt, rp)), model=PRIMARY, seed=a.seed, threshold=prim_thr,
                stacker_fit="validation (10,000)", stacker_eval="test (10,000), once", reference_raw=raw)
    json.dump(summ, open(os.path.join(a.out, "abl_summary.json"), "w"), indent=2)
    print(cal.round(4).to_string(), "\nECE", round(ece, 4), "Brier", round(summ["brier"], 4))
    print("WROTE", a.out)


# ------------------------------------------------------------------------------------------- external
def find_corpora(root):
    if root:
        return root
    hits = glob.glob("/kaggle/input/**/plagbench/plagbench_evaluation_set.csv", recursive=True)
    if not hits:
        raise FileNotFoundError("external corpora not attached (dataset bipin14/deplag-external-corpora)")
    return os.path.dirname(os.path.dirname(hits[0]))


def rd(p):
    return open(p, encoding="utf-8", errors="ignore").read().strip()


def load_webis(DS):
    base = os.path.join(DS, "webis_cpc_11", "extracted", "Webis-CPC-11")
    rows = []
    for m in sorted(glob.glob(os.path.join(base, "*-metadata.txt"))):
        i = os.path.basename(m).split("-")[0]
        lab = re.search(r"Paraphrase:\s*(\w+)", rd(m))
        o, p = os.path.join(base, f"{i}-original.txt"), os.path.join(base, f"{i}-paraphrase.txt")
        if lab and os.path.exists(o) and os.path.exists(p):
            yes = lab.group(1).lower() == "yes"
            rows.append(dict(text_a=rd(o), text_b=rd(p), label=int(yes), group="paraphrase" if yes else "non-paraphrase"))
    return pd.DataFrame(rows)


def load_clough(DS):
    base = os.path.join(DS, "clough_stevenson_short_answers", "mirror_udacity", "extracted", "data")
    info = pd.read_csv(os.path.join(base, "file_information.csv"))
    return pd.DataFrame([dict(text_a=rd(os.path.join(base, f"orig_task{r.Task}.txt")), text_b=rd(os.path.join(base, r.File)),
                              label=int(r.Category != "non"), group=r.Category) for _, r in info.iterrows() if r.Category != "orig"])


def load_plagbench(DS):
    d = pd.read_csv(os.path.join(DS, "plagbench", "plagbench_evaluation_set.csv"))
    return pd.DataFrame(dict(text_a=d.source_doc.astype(str), text_b=d.susp_doc.astype(str),
                             label=(d.label.str.lower() == "yes").astype(int), group=d.plagiarism_type.fillna("negative")))


def load_pan13(DS, per_type=300, max_susp=1500, max_src=4000, min_len=150):
    """Same construction as reproducibility/07, but with its own RNG (seed 42) so the pair sample no longer depends
    on how many bootstrap draws ran before it."""
    rng = np.random.default_rng(SEED)
    base = os.path.join(DS, "pan13_text_alignment", "pan13-text-alignment-test-corpus2-2013-01-21")
    txt = {}

    def get(kind, name):
        if (kind, name) not in txt:
            txt[(kind, name)] = open(os.path.join(base, kind, name), encoding="utf-8", errors="ignore").read()
        return txt[(kind, name)]

    rows, pos_lens = [], []
    for sub, grp in [("02-no-obfuscation", "no-obfuscation"), ("03-random-obfuscation", "random"),
                     ("04-translation-obfuscation", "translation"), ("05-summary-obfuscation", "summary")]:
        cand = []
        for x in sorted(glob.glob(os.path.join(base, sub, "*.xml"))):
            root = ET.parse(x).getroot()
            for f in root.iter("feature"):
                if f.get("name") != "plagiarism":
                    continue
                to, tl = int(f.get("this_offset")), int(f.get("this_length"))
                so, sl = int(f.get("source_offset")), int(f.get("source_length"))
                if min_len <= tl <= max_susp and min_len <= sl <= max_src:
                    cand.append((root.get("reference"), to, tl, f.get("source_reference"), so, sl))
        for k in sorted(rng.choice(len(cand), min(per_type, len(cand)), replace=False)):
            susp, to, tl, src, so, sl = cand[k]
            rows.append(dict(text_a=" ".join(get("src", src)[so:so + sl].split()),
                             text_b=" ".join(get("susp", susp)[to:to + tl].split()), label=1, group=grp))
            pos_lens.append((sl, tl))
    pf = os.path.join(base, "01-no-plagiarism", "pairs")
    pairs = [l.split() for l in open(pf).read().splitlines() if l.strip()] if os.path.exists(pf) else \
        [(os.path.basename(x).split("-source-")[0] + ".txt", "source-" + os.path.basename(x).split("-source-")[1][:-4] + ".txt")
         for x in sorted(glob.glob(os.path.join(base, "01-no-plagiarism", "*.xml")))]
    n_neg = len(rows)
    for k in rng.choice(len(pairs), n_neg, replace=len(pairs) < n_neg):
        susp, src = pairs[k]
        S, T = get("src", src), get("susp", susp)
        sl, tl = pos_lens[rng.integers(len(pos_lens))]
        sl, tl = min(sl, len(S) - 1), min(tl, len(T) - 1)
        so, to = rng.integers(0, len(S) - sl), rng.integers(0, len(T) - tl)
        rows.append(dict(text_a=" ".join(S[so:so + sl].split()), text_b=" ".join(T[to:to + tl].split()), label=0,
                         group="no-plagiarism"))
    return pd.DataFrame(rows)


def load_apt(DS):
    d = pd.read_csv(os.path.join(DS, "apt", "github_repo_data", "app", "test"), sep="\t", quoting=3, keep_default_na=False)
    y = d.labels.astype(int)
    return pd.DataFrame(dict(text_a=d.text_a.astype(str), text_b=d.text_b.astype(str), label=y,
                             group=np.where(y == 1, "adversarial paraphrase", "adversarial non-paraphrase")))


def load_padben(DS, train, n_each=1000):
    d = pd.DataFrame(json.load(open(os.path.join(DS, "padben", "github_data", "data", "data.json"), encoding="utf-8")))
    o, p, g = "human_original_text(type1)", "llm_paraphrased_original_text(type4)-prompt-based", "llm_generated_text(type2)"
    seen = set(train.text_a.str.strip()) | set(train.text_b.str.strip())
    d = d[~d[o].str.strip().isin(seen)]
    d = d[(d[o].str.len() > 20) & (d[p].str.len() > 20) & (d[g].str.len() > 20)]
    print(f"  PADBen originals not seen in training: {len(d)}", flush=True)
    s = d.sample(min(n_each, len(d)), random_state=SEED)
    s2 = d.drop(s.index).sample(min(n_each, len(d) - len(s)), random_state=SEED)
    return pd.concat([pd.DataFrame(dict(text_a=s[o], text_b=s[p], label=1, group="LLM paraphrase")),
                      pd.DataFrame(dict(text_a=s2[o], text_b=s2[g], label=0, group="LLM topic continuation"))],
                     ignore_index=True)


def classify_type(is_plag, cosine_sim, jac):  # app._classify_type (verbatim)
    if not is_plag: return "None"
    if jac > 0.7: return "Verbatim Copy"
    if jac > 0.3: return "Patchwriting"
    if cosine_sim > 0.85: return "Structural Plagiarism"
    return "Paraphrase Plagiarism"


def app_jac(a, b):
    A, B = set(" ".join(a.split()).lower().split()), set(" ".join(b.split()).lower().split())
    return len(A & B) / len(A | B) if (A | B) else 0.0


def run_external(a):
    import torch
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics import accuracy_score, roc_auc_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    assert torch.cuda.is_available(), "external evaluation needs a GPU kernel"
    os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)
    DS = find_corpora(a.corpora_dir)
    print("CORPORA", DS, flush=True)
    splits = load_splits(a.data_dir)
    val = splits["val"]
    yv = val.label.values
    tfc = fit_tfidf(splits["train"])

    dirs = {k: run_dir(f, a.seed) for k, f in SYSTEMS.items()}
    thr = {k: json.load(open(os.path.join(d, "results.json")))["threshold"] for k, d in dirs.items()}
    sb_key = "SBERT bi-encoder (fine-tuned)"
    thr[sb_key] = 2 * thr[sb_key] - 1  # Phase 1 threshold is on (cos+1)/2; score here is raw cosine
    thr["Jaccard"] = best_thr(yv, jaccard(val))
    thr["TF-IDF cosine"] = best_thr(yv, tfc(val))
    json.dump(thr, open(os.path.join(a.out, "ext_thresholds.json"), "w"), indent=2)
    print("THRESHOLDS (all from in-domain validation)", json.dumps(thr, indent=2), flush=True)

    ces = {}
    for k in ("DeBERTa-v3 cross-encoder", "RoBERTa cross-encoder"):
        md = os.path.join(dirs[k], "best_model")
        tok = AutoTokenizer.from_pretrained(md, use_fast=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(md, dtype=torch.float32).to("cuda").eval()
        ces[k] = (tok, mdl)
        print(f"LOADED {k} from {md}", flush=True)
    sb = SentenceTransformer(os.path.join(dirs[sb_key], "best_model"), device="cuda")
    print(f"LOADED {sb_key} max_seq_length={sb.max_seq_length}", flush=True)

    def sbert_cos(df):
        ea = sb.encode(df.text_a.tolist(), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        eb = sb.encode(df.text_b.tolist(), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        return (ea * eb).sum(1).astype(np.float64)

    corpora = [("Webis-CPC-11", lambda: load_webis(DS)), ("Clough-Stevenson", lambda: load_clough(DS)),
               ("PlagBench", lambda: load_plagbench(DS)), ("PAN-13", lambda: load_pan13(DS)),
               ("APT (AP-H)", lambda: load_apt(DS)), ("PADBen", lambda: load_padben(DS, splits["train"]))]
    boot_rng = np.random.default_rng(SEED)
    rows, grp_rows, sig_rows, sub_rows, spec = [], [], [], [], []
    for name, loader in corpora:
        t0 = time.time()
        df = loader().reset_index(drop=True)
        key = re.sub(r"\W+", "_", name)
        df.to_csv(os.path.join(a.out, "cache", f"pairs_{key}.csv"), index=False)
        cp = os.path.join(a.out, "cache", f"scores_{key}.npz")
        if os.path.exists(cp) and len(np.load(cp)["jac"]) == len(df):
            z = np.load(cp)
            S = {k: z[k] for k in z.files}
            print(f"{name}: loaded cached scores", flush=True)
        else:
            S = {"jac": jaccard(df), "tfidf": tfc(df), "sbert": sbert_cos(df)}
            for k, (tok, mdl) in ces.items():
                p, nch = score_pairs(mdl, tok, df.text_a.tolist(), df.text_b.tolist(), a.max_length, a.batch_size)
                S[k], S[k + "__chunks"] = p, nch
            np.savez(cp, **S)
        y = df.label.values
        sc = {"DeBERTa-v3 cross-encoder": S["DeBERTa-v3 cross-encoder"], "RoBERTa cross-encoder": S["RoBERTa cross-encoder"],
              sb_key: S["sbert"], "TF-IDF cosine": S["tfidf"], "Jaccard": S["jac"]}
        preds = {k: (v >= thr[k]).astype(int) for k, v in sc.items()}
        wl = df.text_a.str.split().str.len() + df.text_b.str.split().str.len()
        spec.append(dict(corpus=name, n=len(df), positives=int(y.sum()), negatives=int((1 - y).sum()),
                         mean_pair_words=round(float(wl.mean()), 1), median_pair_words=float(wl.median()),
                         pct_windowed_deberta=round(100 * float((S["DeBERTa-v3 cross-encoder__chunks"] > 1).mean()), 1),
                         pct_windowed_roberta=round(100 * float((S["RoBERTa cross-encoder__chunks"] > 1).mean()), 1),
                         max_chunks_deberta=int(S["DeBERTa-v3 cross-encoder__chunks"].max())))
        prim_ok = preds["DeBERTa-v3 cross-encoder"] == y
        for k, p in preds.items():
            m = metric_dict(y, sc[k], thr[k])
            bs = [accuracy_score(y[i], p[i]) for i in (boot_rng.integers(0, len(y), len(y)) for _ in range(1000))]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(corpus=name, system=k, n=len(df), accuracy=m["accuracy"], precision=m["precision"],
                             recall=m["recall"], f1=m["f1"], mcc=m["mcc"], auc=m["roc_auc"], acc_lo=lo, acc_hi=hi,
                             threshold=thr[k]))
            for g in sorted(df.group.unique()):
                msk = df.group.values == g
                grp_rows.append(dict(corpus=name, system=k, group=g, n=int(msk.sum()), label=int(y[msk][0]),
                                     flagged_pct=100 * p[msk].mean(), accuracy=accuracy_score(y[msk], p[msk])))
            if k != "DeBERTa-v3 cross-encoder":
                b10, b01, pv = mcnemar(prim_ok, p == y)
                sig_rows.append(dict(corpus=name, other_system=k, deberta_only_correct=b10, other_only_correct=b01,
                                     mcnemar_p=pv))
        ja = np.array([app_jac(x, z) for x, z in zip(df.text_a, df.text_b)])
        sub = [classify_type(bool(f), float(c), float(j)) for f, c, j in zip(preds["DeBERTa-v3 cross-encoder"], S["sbert"], ja)]
        for (g, s), n in pd.Series(1, index=pd.MultiIndex.from_arrays([df.group, sub])).groupby(level=[0, 1]).size().items():
            sub_rows.append(dict(corpus=name, group=g, subtype=s, n=int(n)))
        print(f"{name}: n={len(df)} {time.time() - t0:.0f}s | " + " | ".join(
            f"{k.split()[0]} acc={accuracy_score(y, p):.4f}" for k, p in preds.items()), flush=True)

    out = {"ext_overall.csv": rows, "ext_by_group.csv": grp_rows, "ext_mcnemar.csv": sig_rows,
           "ext_subtypes.csv": sub_rows, "ext_specs.csv": spec}
    for f, r in out.items():
        pd.DataFrame(r).to_csv(os.path.join(a.out, f), index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(spec).to_string())
    print(pd.DataFrame(rows)[["corpus", "system", "accuracy", "f1", "mcc", "auc", "acc_lo", "acc_hi"]].round(4).to_string())
    print(pd.DataFrame(sig_rows).to_string())
    print("WROTE", a.out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    ab = sub.add_parser("ablation")
    ex = sub.add_parser("external")
    for sp in (ab, ex):
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--data_dir", default=None)
        sp.add_argument("--out", default=OUT)
    ex.add_argument("--corpora_dir", default=None)
    ex.add_argument("--max_length", type=int, default=512)
    ex.add_argument("--batch_size", type=int, default=32)
    ab.set_defaults(func=run_ablation)
    ex.set_defaults(func=run_external)
    a = p.parse_args(argv)
    print("CONFIG", json.dumps({k: v for k, v in vars(a).items() if k != "func"}), flush=True)
    a.func(a)


if __name__ == "__main__":
    main()
