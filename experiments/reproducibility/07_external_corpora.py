"""Zero-shot evaluation on external plagiarism / paraphrase corpora (no retraining, no threshold retuning).

Systems: Jaccard, TF-IDF cosine, SBERT cosine (thresholds chosen on the in-domain validation split,
exactly as in 06_main_results.py) and the DePlag RoBERTa cross-encoder at tau = 0.435.

Corpora (D:/DePlag_datasets):
  Webis-CPC-11     crowd-sourced passage paraphrases (Burrows et al. 2013)
  Clough-Stevenson student short answers: cut/light/heavy vs non (Clough & Stevenson 2011)
  PlagBench        LLM-generated verbatim/paraphrase/summary plagiarism (Lee et al. 2025), eval set
  PAN-13           passage pairs cut from the PAN 2013 text-alignment test corpus 2 by the gold offsets
  APT (AP_H)       human adversarial paraphrases, test split (Nighojkar & Licato 2021)
  PADBen           LLM paraphrase (type4) vs LLM topic-continuation (type2) of the same human original
Outputs: results/ext_*.csv, cache/ext_*.npz
"""
import os, re, sys, glob, json, time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D, R, C = (os.path.join(HERE, x) for x in ("data", "results", "cache"))
DS = "D:/DePlag_datasets"
TAU = 0.435
rng = np.random.default_rng(SEED)


def rd(p):
    return open(p, encoding="utf-8", errors="ignore").read().strip()


# ------------------------------------------------------------------ loaders
def load_webis():
    base = os.path.join(DS, "webis_cpc_11", "extracted", "Webis-CPC-11")
    rows = []
    for m in glob.glob(os.path.join(base, "*-metadata.txt")):
        i = os.path.basename(m).split("-")[0]
        lab = re.search(r"Paraphrase:\s*(\w+)", rd(m))
        o, p = os.path.join(base, f"{i}-original.txt"), os.path.join(base, f"{i}-paraphrase.txt")
        if lab and os.path.exists(o) and os.path.exists(p):
            rows.append(dict(text_a=rd(o), text_b=rd(p), label=int(lab.group(1).lower() == "yes"),
                             group="paraphrase" if lab.group(1).lower() == "yes" else "non-paraphrase"))
    return pd.DataFrame(rows)


def load_clough():
    base = os.path.join(DS, "clough_stevenson_short_answers", "mirror_udacity", "extracted", "data")
    info = pd.read_csv(os.path.join(base, "file_information.csv"))
    rows = [dict(text_a=rd(os.path.join(base, f"orig_task{r.Task}.txt")), text_b=rd(os.path.join(base, r.File)),
                 label=int(r.Category != "non"), group=r.Category) for _, r in info.iterrows() if r.Category != "orig"]
    return pd.DataFrame(rows)


def load_plagbench():
    d = pd.read_csv(os.path.join(DS, "plagbench", "plagbench_evaluation_set.csv"))
    return pd.DataFrame(dict(text_a=d.source_doc.astype(str), text_b=d.susp_doc.astype(str),
                             label=(d.label.str.lower() == "yes").astype(int),
                             group=d.plagiarism_type.fillna("negative")))


def load_pan13(per_type=300, max_susp=1500, max_src=4000, min_len=150):
    base = os.path.join(DS, "pan13_text_alignment", "pan13-text-alignment-test-corpus2-2013-01-21")
    txt = {}
    def get(kind, name):
        k = (kind, name)
        if k not in txt:
            txt[k] = open(os.path.join(base, kind, name), encoding="utf-8", errors="ignore").read()
        return txt[k]
    rows, pos_lens = [], []
    for sub, grp in [("02-no-obfuscation", "no-obfuscation"), ("03-random-obfuscation", "random"),
                     ("04-translation-obfuscation", "translation"), ("05-summary-obfuscation", "summary")]:
        cand = []
        for x in sorted(glob.glob(os.path.join(base, sub, "*.xml"))):
            root = ET.parse(x).getroot()
            susp = root.get("reference")
            for f in root.iter("feature"):
                if f.get("name") != "plagiarism":
                    continue
                to, tl = int(f.get("this_offset")), int(f.get("this_length"))
                so, sl = int(f.get("source_offset")), int(f.get("source_length"))
                if min_len <= tl <= max_susp and min_len <= sl <= max_src:
                    cand.append((susp, to, tl, f.get("source_reference"), so, sl))
        pick = rng.choice(len(cand), min(per_type, len(cand)), replace=False)
        for k in sorted(pick):
            susp, to, tl, src, so, sl = cand[k]
            a = " ".join(get("src", src)[so:so + sl].split()); b = " ".join(get("susp", susp)[to:to + tl].split())
            rows.append(dict(text_a=a, text_b=b, label=1, group=grp)); pos_lens.append((sl, tl))
    # negatives: topically related document pairs with no plagiarism; random windows of matched length
    pairs = [l.split() for l in open(os.path.join(base, "01-no-plagiarism", "pairs")).read().splitlines() if l.strip()] \
        if os.path.exists(os.path.join(base, "01-no-plagiarism", "pairs")) else \
        [(os.path.basename(x).split("-source-")[0] + ".txt", "source-" + os.path.basename(x).split("-source-")[1][:-4] + ".txt")
         for x in glob.glob(os.path.join(base, "01-no-plagiarism", "*.xml"))]
    n_neg = sum(1 for r in rows)  # balanced
    for k in rng.choice(len(pairs), n_neg, replace=len(pairs) < n_neg):
        susp, src = pairs[k]
        S, T = get("src", src), get("susp", susp)
        sl, tl = pos_lens[rng.integers(len(pos_lens))]
        sl, tl = min(sl, len(S) - 1), min(tl, len(T) - 1)
        so, to = rng.integers(0, len(S) - sl), rng.integers(0, len(T) - tl)
        rows.append(dict(text_a=" ".join(S[so:so + sl].split()), text_b=" ".join(T[to:to + tl].split()),
                         label=0, group="no-plagiarism"))
    return pd.DataFrame(rows)


def load_apt():
    d = pd.read_csv(os.path.join(DS, "apt", "github_repo_data", "app", "test"), sep="\t", quoting=3,
                    keep_default_na=False)
    return pd.DataFrame(dict(text_a=d.text_a.astype(str), text_b=d.text_b.astype(str), label=d.labels.astype(int),
                             group=np.where(d.labels.astype(int) == 1, "adversarial paraphrase", "adversarial non-paraphrase")))


def load_padben(n_each=1000):
    d = pd.DataFrame(json.load(open(os.path.join(DS, "padben", "github_data", "data", "data.json"), encoding="utf-8")))
    o, p, g = "human_original_text(type1)", "llm_paraphrased_original_text(type4)-prompt-based", "llm_generated_text(type2)"
    train = pd.read_csv(os.path.join(D, "train_pairs.csv"), keep_default_na=False)
    seen = set(train.text_a.str.strip()) | set(train.text_b.str.strip())
    d = d[~d[o].str.strip().isin(seen)]
    d = d[(d[o].str.len() > 20) & (d[p].str.len() > 20) & (d[g].str.len() > 20)]
    print(f"  PADBen originals not seen in training: {len(d)}", flush=True)
    s = d.sample(min(n_each, len(d)), random_state=SEED)
    pos = pd.DataFrame(dict(text_a=s[o], text_b=s[p], label=1, group="LLM paraphrase"))
    s2 = d.drop(s.index).sample(min(n_each, len(d) - len(s)), random_state=SEED)
    neg = pd.DataFrame(dict(text_a=s2[o], text_b=s2[g], label=0, group="LLM topic continuation"))
    return pd.concat([pos, neg], ignore_index=True)


# ------------------------------------------------------------------ systems
def words(t): return set(re.findall(r"[a-z0-9]+", str(t).lower()))
def jac(df): return np.array([len(words(a) & words(b)) / max(len(words(a) | words(b)), 1) for a, b in zip(df.text_a, df.text_b)])
def best_thr(yy, s):
    ts = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(ts[int(np.argmax([accuracy_score(yy, s >= t) for t in ts]))])


def classify_type(is_plag, cosine_sim, jaccard):  # verbatim copy of app._classify_type
    if not is_plag: return "None"
    if jaccard > 0.7: return "Verbatim Copy"
    if jaccard > 0.3: return "Patchwriting"
    if cosine_sim > 0.85: return "Structural Plagiarism"
    return "Paraphrase Plagiarism"


def app_jac(a, b):  # app._jaccard on normalize()d text
    A, B = set(" ".join(a.split()).lower().split()), set(" ".join(b.split()).lower().split())
    return len(A & B) / len(A | B) if (A | B) else 0.0


if __name__ == "__main__":
    import torch
    torch.set_num_threads(os.cpu_count())
    from sentence_transformers import SentenceTransformer, CrossEncoder

    rdd = lambda n: pd.read_csv(os.path.join(D, n), keep_default_na=False)
    val, train = rdd("val_pairs.csv"), rdd("train_pairs.csv")
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    tf.fit(pd.concat([train.text_a, train.text_b]).sample(100000, random_state=SEED))
    tfc = lambda df: np.asarray(tf.transform(df.text_a).multiply(tf.transform(df.text_b)).sum(1)).ravel()
    yv = val.label.values
    thr = {"Jaccard": best_thr(yv, jac(val)), "TF-IDF cosine": best_thr(yv, tfc(val)),
           "SBERT cosine": best_thr(yv, np.load(os.path.join(C, "val_deplag_brain.npy")))}
    thr["DePlag RoBERTa"] = TAU
    json.dump(thr, open(os.path.join(R, "ext_thresholds.json"), "w"), indent=2)
    print("thresholds", thr, flush=True)

    sb = SentenceTransformer(os.path.join(ROOT, "models", "deplag_brain"), device="cpu")
    ce = CrossEncoder(os.path.join(ROOT, "models"), device="cpu", max_length=192)

    def rob(df):
        p = np.asarray(ce.predict(list(zip(df.text_a, df.text_b)), batch_size=32, show_progress_bar=False))
        if p.ndim == 2:
            p = np.exp(p - p.max(1, keepdims=True)); p = p[:, 1] / p.sum(1)
        return p

    def sbc(df):
        a = sb.encode(df.text_a.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        b = sb.encode(df.text_b.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return (a * b).sum(1)

    corpora = [("Webis-CPC-11", load_webis), ("Clough-Stevenson", load_clough), ("PlagBench", load_plagbench),
               ("PAN-13", load_pan13), ("APT (AP-H)", load_apt), ("PADBen", load_padben)]
    rows, grp_rows, sig_rows, sub_rows, spec = [], [], [], [], []
    for name, loader in corpora:
        t0 = time.time()
        df = loader().reset_index(drop=True)
        key = re.sub(r"\W+", "_", name)
        cp = os.path.join(C, f"ext_{key}.npz")
        if os.path.exists(cp) and len(np.load(cp)["rob"]) == len(df):
            z = np.load(cp); S = {k: z[k] for k in z.files}
        else:
            S = {"jac": jac(df), "tfidf": tfc(df), "sbert": sbc(df), "rob": rob(df)}
            np.savez(cp, **S)
        y = df.label.values
        sc = {"Jaccard": S["jac"], "TF-IDF cosine": S["tfidf"], "SBERT cosine": S["sbert"], "DePlag RoBERTa": S["rob"]}
        preds = {k: (v >= thr[k]).astype(int) for k, v in sc.items()}
        wl = pd.concat([df.text_a, df.text_b]).str.split().str.len()
        spec.append(dict(corpus=name, n=len(df), positives=int(y.sum()), negatives=int((1 - y).sum()),
                         mean_words=round(float(wl.mean()), 1), median_words=float(wl.median()),
                         pct_pairs_truncated=round(100 * float(((df.text_a.str.split().str.len() + df.text_b.str.split().str.len()) > 140).mean()), 1)))
        for k, p in preds.items():
            rec = dict(corpus=name, system=k, n=len(df), accuracy=accuracy_score(y, p),
                       precision=precision_score(y, p, zero_division=0), recall=recall_score(y, p),
                       f1=f1_score(y, p), mcc=matthews_corrcoef(y, p), auc=roc_auc_score(y, sc[k]))
            bs = [accuracy_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
            rec["acc_lo"], rec["acc_hi"] = np.percentile(bs, [2.5, 97.5])
            rows.append(rec)
            for g in sorted(df.group.unique()):
                m = df.group.values == g
                grp_rows.append(dict(corpus=name, system=k, group=g, n=int(m.sum()), label=int(y[m][0]),
                                     flagged_pct=100 * p[m].mean(), accuracy=accuracy_score(y[m], p[m])))
            if k != "DePlag RoBERTa":
                r_ok, b_ok = preds["DePlag RoBERTa"] == y, p == y
                b10, b01 = int((r_ok & ~b_ok).sum()), int((~r_ok & b_ok).sum())
                sig_rows.append(dict(corpus=name, baseline=k, roberta_only_correct=b10, baseline_only_correct=b01,
                                     mcnemar_p=binomtest(min(b10, b01), b10 + b01, 0.5).pvalue if b10 + b01 else 1.0))
        ja = np.array([app_jac(a, b) for a, b in zip(df.text_a, df.text_b)])
        sub = [classify_type(bool(f), float(c), float(j)) for f, c, j in zip(preds["DePlag RoBERTa"], S["sbert"], ja)]
        for (g, s), n in pd.Series(1, index=pd.MultiIndex.from_arrays([df.group, sub])).groupby(level=[0, 1]).size().items():
            sub_rows.append(dict(corpus=name, group=g, subtype=s, n=int(n)))
        print(f"{name}: n={len(df)} done in {time.time() - t0:.0f}s | RoBERTa acc={accuracy_score(y, preds['DePlag RoBERTa']):.4f}", flush=True)

    pd.DataFrame(rows).round(4).to_csv(os.path.join(R, "ext_overall.csv"), index=False)
    pd.DataFrame(grp_rows).round(4).to_csv(os.path.join(R, "ext_by_group.csv"), index=False)
    pd.DataFrame(sig_rows).to_csv(os.path.join(R, "ext_mcnemar.csv"), index=False)
    pd.DataFrame(sub_rows).to_csv(os.path.join(R, "ext_subtypes.csv"), index=False)
    pd.DataFrame(spec).to_csv(os.path.join(R, "ext_specs.csv"), index=False)
    print(pd.DataFrame(rows)[["corpus", "system", "accuracy", "f1", "mcc", "auc"]].round(3).to_string())
