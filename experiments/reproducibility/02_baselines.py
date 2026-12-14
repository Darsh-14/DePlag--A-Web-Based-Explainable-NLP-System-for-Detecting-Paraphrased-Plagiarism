"""Baselines vs the RoBERTa cross-encoder on the identical 10,000-pair test split.

Thresholds for similarity baselines are tuned on the validation split (max accuracy),
never on test. Outputs go to experiments/reproducibility/results/.
"""
import os, re, json, time
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

SEED = 42
rng = np.random.default_rng(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D, R, C = (os.path.join(HERE, x) for x in ("data", "results", "cache"))
for p in (R, C):
    os.makedirs(p, exist_ok=True)

test = pd.read_csv(os.path.join(D, "test_with_roberta.csv"), keep_default_na=False)
val = pd.read_csv(os.path.join(D, "val_pairs.csv"), keep_default_na=False)
train = pd.read_csv(os.path.join(D, "train_pairs.csv"), keep_default_na=False)
# The old system trained its LR head on a balanced 15k sample (paper Sec. 6 / Alg. 2)
tr15 = pd.concat([train[train.label == 0].sample(7500, random_state=SEED),
                  train[train.label == 1].sample(7500, random_state=SEED)]).reset_index(drop=True)


def words(t):
    return set(re.findall(r"[a-z0-9]+", str(t).lower()))


def jaccard(a, b):
    A, B = words(a), words(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def jac_col(df):
    return np.array([jaccard(a, b) for a, b in zip(df.text_a, df.text_b)])


def encode_cos(model_name, df, tag):
    short = os.path.basename(os.path.normpath(model_name)) if os.path.isdir(model_name) else model_name.replace("/", "_")
    path = os.path.join(C, f"{tag}_{short}.npy")
    if os.path.exists(path):
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name, device="cpu")
    ea = m.encode(df.text_a.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    eb = m.encode(df.text_b.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    cos = (ea * eb).sum(1)
    np.save(path, cos)
    return cos


def best_thr(y, s):
    ts = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    accs = [accuracy_score(y, s >= t) for t in ts]
    return float(ts[int(np.argmax(accs))])


def metrics(y, score, pred):
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred), mcc=matthews_corrcoef(y, pred),
                auc=roc_auc_score(y, score))


def boot_ci(y, score, pred, n=1000):
    idx = np.arange(len(y)); out = {k: [] for k in ("accuracy", "f1", "mcc", "auc")}
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        m = metrics(y[b], score[b], pred[b])
        for k in out:
            out[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def mcnemar(y, p_ref, p_other):
    a = ((p_ref == y) & (p_other != y)).sum()  # ref right, other wrong
    b = ((p_ref != y) & (p_other == y)).sum()
    return int(a), int(b), float(binomtest(int(min(a, b)), int(a + b), 0.5).pvalue) if a + b else 1.0


y = test.label.values
yv = val.label.values
systems = {}  # name -> (score, pred, note)

# 1. Jaccard word overlap
jt, jv, jtr = jac_col(test), jac_col(val), jac_col(tr15)
t = best_thr(yv, jv); systems["Jaccard word overlap"] = (jt, (jt >= t).astype(int), f"thr={t:.3f} (val)")

# 2. TF-IDF cosine (vectoriser fit on training texts)
tf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
tf.fit(pd.concat([train.text_a, train.text_b]).sample(100000, random_state=SEED))
def tfcos(df):
    A, B = tf.transform(df.text_a), tf.transform(df.text_b)
    return np.asarray(A.multiply(B).sum(1)).ravel()
tt, tv = tfcos(test), tfcos(val)
t = best_thr(yv, tv); systems["TF-IDF cosine (1-2 gram)"] = (tt, (tt >= t).astype(int), f"thr={t:.3f} (val)")

# 3. SBERT cosine (the DePlag evidence encoder)
sb = os.path.join(ROOT, "models", "deplag_brain")
st, sv = encode_cos(sb, test, "test"), encode_cos(sb, val, "val")
t = best_thr(yv, sv); systems["SBERT cosine (MiniLM, evidence stream)"] = (st, (st >= t).astype(int), f"thr={t:.3f} (val)")

# 4. sentence-t5-base cosine; 5. old paper's system: sentence-t5 + LR on [cos, jaccard]
T5 = "sentence-transformers/sentence-t5-base"
t5t, t5v, t5tr = encode_cos(T5, test, "test"), encode_cos(T5, val, "val"), encode_cos(T5, tr15, "tr15")
t = best_thr(yv, t5v); systems["sentence-t5-base cosine"] = (t5t, (t5t >= t).astype(int), f"thr={t:.3f} (val)")
lr = LogisticRegression(class_weight="balanced").fit(np.c_[t5tr, jtr], tr15.label.values)
p = lr.predict_proba(np.c_[t5t, jt])[:, 1]
systems["Previous DePlag (sentence-t5 + LR) [old paper]"] = (p, (p >= 0.5).astype(int), "LR on 15k balanced train pairs, thr=0.5")

# 6. Old paper's dual-threshold rule, Eq. (2): flag if L>=beta, or L<beta and S>=alpha (alpha=0.80, beta=0.40)
rule = ((jt >= 0.40) | (t5t >= 0.80)).astype(int)
systems["Dual-threshold rule (alpha=0.80, beta=0.40) [old paper]"] = (np.maximum(t5t, jt), rule, "fixed thresholds from old paper")

# 7. Proposed: fine-tuned RoBERTa cross-encoder
rp = test.roberta_proba.values
systems["DePlag RoBERTa cross-encoder (proposed)"] = (rp, (rp >= 0.435).astype(int), "thr=0.435 (val)")

import pickle
thr = {n: float(note.split("thr=")[1].split()[0]) for n, (_, _, note) in systems.items() if "(val)" in note}
json.dump(thr, open(os.path.join(R, "val_thresholds.json"), "w"), indent=2)
pickle.dump({"lr": lr, "tfidf": tf}, open(os.path.join(C, "fitted_baselines.pkl"), "wb"))

ref = systems["DePlag RoBERTa cross-encoder (proposed)"][1]
rows, per_src = [], []
for name, (s, pr, note) in systems.items():
    m = metrics(y, s, pr); ci = boot_ci(y, s, pr)
    a, b, pv = mcnemar(y, ref, pr)
    rows.append(dict(system=name, **{k: round(v, 4) for k, v in m.items()},
                     acc_ci=f"[{ci['accuracy'][0]:.4f}, {ci['accuracy'][1]:.4f}]",
                     f1_ci=f"[{ci['f1'][0]:.4f}, {ci['f1'][1]:.4f}]",
                     mcc_ci=f"[{ci['mcc'][0]:.4f}, {ci['mcc'][1]:.4f}]",
                     mcnemar_roberta_only_right=a, mcnemar_other_only_right=b, mcnemar_p=pv, note=note))
    for src in sorted(test.source.unique()):
        k = test.source.values == src
        mm = metrics(y[k], s[k], pr[k]) if len(set(y[k])) == 2 else {}
        per_src.append(dict(system=name, source=src, n=int(k.sum()), **{kk: round(v, 4) for kk, v in mm.items()}))
    print(f"{name:58s} acc={m['accuracy']:.4f} f1={m['f1']:.4f} mcc={m['mcc']:.4f} auc={m['auc']:.4f} p={pv:.2e}")

pd.DataFrame(rows).to_csv(os.path.join(R, "baselines_test.csv"), index=False)
pd.DataFrame(per_src).to_csv(os.path.join(R, "baselines_per_source.csv"), index=False)
np.save(os.path.join(C, "test_t5cos.npy"), t5t); np.save(os.path.join(C, "test_jac.npy"), jt)

# CPU latency per pair (mean over 200 test pairs, batch size 1)
sub = test.sample(200, random_state=SEED)
lat = {}
from sentence_transformers import SentenceTransformer, CrossEncoder
for nm, path in [("SBERT MiniLM", sb), ("sentence-t5-base", T5)]:
    m = SentenceTransformer(path, device="cpu"); m.encode(["warm up"])
    t0 = time.perf_counter()
    for a, b in zip(sub.text_a, sub.text_b):
        m.encode([a, b])
    lat[nm] = (time.perf_counter() - t0) / len(sub) * 1000
ce = CrossEncoder(os.path.join(ROOT, "models"), device="cpu", max_length=192); ce.predict([("a", "b")])
t0 = time.perf_counter()
for a, b in zip(sub.text_a, sub.text_b):
    ce.predict([(a, b)])
lat["RoBERTa cross-encoder"] = (time.perf_counter() - t0) / len(sub) * 1000
json.dump({k: round(v, 2) for k, v in lat.items()}, open(os.path.join(R, "latency_ms_per_pair_cpu.json"), "w"), indent=2)
print("latency ms/pair (CPU):", {k: round(v, 1) for k, v in lat.items()})
