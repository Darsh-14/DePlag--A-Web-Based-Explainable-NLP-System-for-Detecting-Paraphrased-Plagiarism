"""Rebuild the exact train/val/test splits used to train the RoBERTa cross-encoder
(code copied from deplag_cross_encoder_training.ipynb cells 3-4, SEED=42), then verify the
rebuilt test split against models/test_predictions.csv (label + source per row)."""
import os, re, sys
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
MAX_TRAIN_EXAMPLES, MAX_EVAL_EXAMPLES = 120000, 10000
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "experiments", "reproducibility", "data")
os.makedirs(OUT, exist_ok=True)


def clean_text(t):
    return " ".join(t.strip().split()) if isinstance(t, str) else ""


def norm_key(t):
    t = clean_text(t).lower()
    t = re.sub(r"[^a-z0-9\s]", "", t)
    return " ".join(t.split())


def as_pair_df(rows, source):
    df = pd.DataFrame(rows)
    df["text_a"] = df["text_a"].map(clean_text)
    df["text_b"] = df["text_b"].map(clean_text)
    df = df[(df.text_a != "") & (df.text_b != "")].copy()
    df["label"] = df["label"].astype(int)
    df = df[df.label.isin([0, 1])].copy()
    df["source"] = source
    return df[["text_a", "text_b", "label", "source"]].reset_index(drop=True)


def split_val_test(df, test_size=0.5):
    v, t = train_test_split(df, test_size=test_size, stratify=df.label, random_state=SEED)
    return v.reset_index(drop=True), t.reset_index(drop=True)


tr, va, te = [], [], []
mrpc = load_dataset("glue", "mrpc")
rows = lambda ds, s, a, b: [{"text_a": x[a], "text_b": x[b], "label": x["label"]} for x in ds[s]]
tr.append(as_pair_df(rows(mrpc, "train", "sentence1", "sentence2"), "mrpc"))
v, t = split_val_test(as_pair_df(rows(mrpc, "validation", "sentence1", "sentence2"), "mrpc")); va.append(v); te.append(t)

paws = load_dataset("paws", "labeled_final")
for s, lst in [("train", tr), ("validation", va), ("test", te)]:
    lst.append(as_pair_df(rows(paws, s, "sentence1", "sentence2"), "paws"))

qqp = load_dataset("glue", "qqp")
qrows = lambda s: [{"text_a": x["question1"], "text_b": x["question2"], "label": x["label"]}
                   for x in qqp[s] if x["question1"] and x["question2"]]
tr.append(as_pair_df(qrows("train"), "qqp"))
v, t = split_val_test(as_pair_df(qrows("validation"), "qqp")); va.append(v); te.append(t)

try:
    stsb = load_dataset("mteb/stsbenchmark-sts"); sk = "score"
except Exception:
    stsb = load_dataset("stsb_multi_mt", "en"); sk = "similarity_score"


def srows(s):
    out = []
    for x in stsb[s]:
        sc = float(x[sk])
        if sc >= 3.5: lab = 1
        elif sc <= 2.5: lab = 0
        else: continue
        out.append({"text_a": x["sentence1"], "text_b": x["sentence2"], "label": lab})
    return out


for s, lst in [("train", tr), ("validation", va), ("test", te)]:
    lst.append(as_pair_df(srows(s), "stsb"))

shuf = lambda parts: pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
train_df, val_df, test_df = shuf(tr), shuf(va), shuf(te)


def add_pair_key(df):
    a, b = df.text_a.map(norm_key), df.text_b.map(norm_key)
    df = df.copy()
    df["pair_key"] = np.minimum(a, b) + " ||| " + np.maximum(a, b)
    return df.drop_duplicates("pair_key").reset_index(drop=True)


def balance_binary(df, max_examples=None):
    c = df.label.value_counts().to_dict()
    per = min(c[0], c[1])
    if max_examples is not None:
        per = min(per, max_examples // 2)
    out = pd.concat([df[df.label == 0].sample(per, random_state=SEED),
                     df[df.label == 1].sample(per, random_state=SEED)], ignore_index=True)
    return out.sample(frac=1, random_state=SEED).reset_index(drop=True)


train_df, val_df, test_df = add_pair_key(train_df), add_pair_key(val_df), add_pair_key(test_df)
tk = set(train_df.pair_key)
val_df = val_df[~val_df.pair_key.isin(tk)].reset_index(drop=True)
vk = set(val_df.pair_key)
test_df = test_df[~test_df.pair_key.isin(tk | vk)].reset_index(drop=True)
train_df = balance_binary(train_df, MAX_TRAIN_EXAMPLES)
val_df = balance_binary(val_df, MAX_EVAL_EXAMPLES)
test_df = balance_binary(test_df, MAX_EVAL_EXAMPLES)

for n, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
    d.drop(columns=["pair_key"]).to_csv(os.path.join(OUT, f"{n}_pairs.csv"), index=False)
    print(n, len(d), d.source.value_counts().to_dict())

ref = pd.read_csv(os.path.join(ROOT, "models", "test_predictions.csv"))
ok = len(ref) == len(test_df) and (ref.label.values == test_df.label.values).all() \
     and (ref.source.values == test_df.source.values).all()
print("VERIFY test split matches saved RoBERTa predictions (label+source, row by row):", ok)
if ok:
    m = test_df.drop(columns=["pair_key"]).copy()
    m["roberta_proba"] = ref.proba.values
    m.to_csv(os.path.join(OUT, "test_with_roberta.csv"), index=False)
sys.exit(0 if ok else 1)
