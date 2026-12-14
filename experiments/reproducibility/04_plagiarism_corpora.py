"""Zero-shot transfer to plagiarism corpora (no retraining, no threshold retuning).

Corpora (D:/DePlag_datasets):
  * Webis-CPC-11  (Burrows et al. 2013): 7,859 crowd-sourced passage paraphrases, Yes/No.
  * Clough & Stevenson (2011): 95 student short answers vs Wikipedia source;
    categories cut / light / heavy (plagiarised) vs non (written independently).
  * PlagBench (Lee et al. 2024): 1,080 LLM-generated (GPT-3.5, GPT-4, Llama-2) verbatim,
    paraphrase and summary plagiarism cases with matched negatives.
Thresholds are those chosen on the in-domain validation split (02_baselines.py).
"""
import os, re, sys, glob, json, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R, C = os.path.join(HERE, "results"), os.path.join(HERE, "cache")
DS = "D:/DePlag_datasets"
sys.path.insert(0, ROOT)


def rd(p):
    return open(p, encoding="utf-8", errors="ignore").read().strip()


def load_webis():
    base = os.path.join(DS, "webis_cpc_11", "extracted", "Webis-CPC-11")
    rows = []
    for m in glob.glob(os.path.join(base, "*-metadata.txt")):
        i = os.path.basename(m).split("-")[0]
        meta = rd(m)
        lab = re.search(r"Paraphrase:\s*(\w+)", meta)
        o, p = os.path.join(base, f"{i}-original.txt"), os.path.join(base, f"{i}-paraphrase.txt")
        if lab and os.path.exists(o) and os.path.exists(p):
            rows.append(dict(text_a=rd(o), text_b=rd(p), label=int(lab.group(1).lower() == "yes"), group="all"))
    return pd.DataFrame(rows)


def load_clough():
    base = os.path.join(DS, "clough_stevenson_short_answers", "mirror_udacity", "extracted", "data")
    info = pd.read_csv(os.path.join(base, "file_information.csv"))
    rows = []
    for _, r in info.iterrows():
        if r.Category == "orig":
            continue
        rows.append(dict(text_a=rd(os.path.join(base, f"orig_task{r.Task}.txt")),
                         text_b=rd(os.path.join(base, r.File)),
                         label=int(r.Category != "non"), group=r.Category))
    return pd.DataFrame(rows)


def load_plagbench():
    d = pd.read_csv(os.path.join(DS, "plagbench", "plagbench_evaluation_set.csv"))
    return pd.DataFrame(dict(text_a=d.source_doc.astype(str), text_b=d.susp_doc.astype(str),
                             label=(d.label.str.lower() == "yes").astype(int),
                             group=d.plagiarism_type + "|" + d.generation.str.replace("Input.", "", regex=False)))


from sentence_transformers import SentenceTransformer, CrossEncoder
thr = json.load(open(os.path.join(R, "val_thresholds.json")))
fit = pickle.load(open(os.path.join(C, "fitted_baselines.pkl"), "rb"))
sb = SentenceTransformer(os.path.join(ROOT, "models", "deplag_brain"), device="cpu")
t5 = SentenceTransformer("sentence-transformers/sentence-t5-base", device="cpu")
ce = CrossEncoder(os.path.join(ROOT, "models"), device="cpu", max_length=192)


def words(t): return set(re.findall(r"[a-z0-9]+", t.lower()))
def jac(a, b):
    A, B = words(a), words(b); return len(A & B) / len(A | B) if A | B else 0.0


def cosm(m, df):
    a = m.encode(df.text_a.tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    b = m.encode(df.text_b.tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return (a * b).sum(1)


def rob(df):
    p = np.asarray(ce.predict(list(zip(df.text_a, df.text_b)), batch_size=32, show_progress_bar=False))
    if p.ndim == 2:
        p = np.exp(p - p.max(1, keepdims=True)); p = p[:, 1] / p.sum(1)
    return p


def score_all(df):
    j = np.array([jac(a, b) for a, b in zip(df.text_a, df.text_b)])
    tf = fit["tfidf"]; A, B = tf.transform(df.text_a), tf.transform(df.text_b)
    tc = np.asarray(A.multiply(B).sum(1)).ravel()
    s, t = cosm(sb, df), cosm(t5, df)
    lrp = fit["lr"].predict_proba(np.c_[t, j])[:, 1]
    rp = rob(df)
    k = {n: v for n, v in thr.items()}
    get = lambda key: [v for n, v in k.items() if n.startswith(key)][0]
    return {
        "Jaccard": (j, j >= get("Jaccard")),
        "TF-IDF cosine": (tc, tc >= get("TF-IDF")),
        "SBERT cosine": (s, s >= get("SBERT")),
        "sentence-t5 cosine": (t, t >= get("sentence-t5")),
        "Previous DePlag (t5+LR)": (lrp, lrp >= 0.5),
        "DePlag RoBERTa (proposed)": (rp, rp >= 0.435),
    }


rows, grp_rows = [], []
for name, loader in [("Webis-CPC-11", load_webis), ("Clough-Stevenson", load_clough), ("PlagBench", load_plagbench)]:
    df = loader()
    print(name, len(df), df.label.value_counts().to_dict(), flush=True)
    sc = score_all(df)
    y = df.label.values
    for sysn, (s, p) in sc.items():
        p = p.astype(int)
        rows.append(dict(corpus=name, system=sysn, n=len(df), accuracy=accuracy_score(y, p), f1=f1_score(y, p),
                         mcc=matthews_corrcoef(y, p), auc=roc_auc_score(y, s)))
        for g in sorted(df.group.unique()):
            m = df.group.values == g
            grp_rows.append(dict(corpus=name, system=sysn, group=g, n=int(m.sum()),
                                 label_pos=int(y[m].sum()), accuracy=accuracy_score(y[m], p[m]),
                                 flagged_pct=100 * p[m].mean()))
    # sub-type label exactly as the deployed app computes it (app._jaccard / app._classify_type)
    from app import _jaccard as app_jac, _classify_type
    from nlp.preprocess import normalize
    ja = np.array([app_jac(normalize(a), normalize(b)) for a, b in zip(df.text_a, df.text_b)])
    sub = [_classify_type(bool(f), float(c), float(j))
           for f, c, j in zip(sc["DePlag RoBERTa (proposed)"][1], sc["SBERT cosine"][0], ja)]
    df.assign(**{f"score_{k}": v[0] for k, v in sc.items()}, jac_app=ja, subtype=sub,
              words_a=df.text_a.str.split().str.len(), words_b=df.text_b.str.split().str.len()) \
      .drop(columns=["text_a", "text_b"]).to_csv(os.path.join(R, f"corpus_scores_{name}.csv"), index=False)

pd.DataFrame(rows).round(4).to_csv(os.path.join(R, "plagiarism_corpora.csv"), index=False)
pd.DataFrame(grp_rows).round(4).to_csv(os.path.join(R, "plagiarism_corpora_by_group.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string())
