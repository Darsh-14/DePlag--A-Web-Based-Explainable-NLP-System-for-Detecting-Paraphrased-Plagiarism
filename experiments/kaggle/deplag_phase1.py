"""DePlag Phase 1 training pipeline (Kaggle T4/P100, 16 GB).

Subcommands
  cross      fine-tune a cross-encoder (roberta-base or microsoft/deberta-v3-base) on the fixed 120k split
  bi         fine-tune the SBERT bi-encoder baseline (all-MiniLM-L6-v2) on the same split and sampler
  predict    score a CSV of (text_a, text_b) pairs with a trained cross-encoder, sliding-window for long pairs
  aggregate  mean +- std over seeds for one run family

Design decisions
  * Data split is FIXED: the train/val/test CSVs produced by experiments/reproducibility/01_rebuild_splits.py
    (the split of deplag_cross_encoder_training.ipynb, data seed 42, pair-level leakage removal). Their content
    hashes are asserted below, so every model and every training seed sees byte-identical data.
  * The training seed (42, 100, 2026) changes only model-head init, dropout, and the sampler draws.
  * Source imbalance: per-epoch temperature sampling, p(source) ~ n_source ** (1/T), drawn with replacement,
    N = len(train) draws per epoch, re-drawn every epoch with generator seed = training_seed + epoch.
    T=1 reproduces natural proportions in expectation; --sampling natural uses a plain shuffled epoch.
  * Pairs longer than max_length are scored with chunk-pair max-pooling (see score_pairs).
  * One (model, seed) per process; finished runs are skipped, interrupted runs resume from their last
    epoch checkpoint, and --import_from copies a previous session's run directory back in.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # two T4s would silently double the effective batch size
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, csv, glob, hashlib, itertools, json, math, random, shutil, sys, time
import numpy as np

SPLIT_HASHES = {  # sha256 over csv rows "text_a\x1ftext_b\x1flabel\x1fsource\n" (line-ending independent)
    "train": "74487d1edafafca06e1489836aa11a92a86ab5680ce6de9fe452ead3a8b6d35f",
    "val": "c48e4eba127640c62bff9194217b2792ef3563992fa9ef96d3fb44f5bf435868",
    "test": "a1dff19df68f1becfcafaa4f157c8c53824b1881a1c0ca984be14aca8e64c76a",
}
SPLIT_SIZES = {"train": 120000, "val": 10000, "test": 10000}
SOURCES = ("mrpc", "paws", "qqp", "stsb")
ON_KAGGLE = os.path.isdir("/kaggle/working")
DEFAULT_OUT = "/kaggle/working/deplag_phase1" if ON_KAGGLE else os.path.join(os.getcwd(), "outputs", "phase1")
MODEL_TAGS = {"roberta-base": "roberta-base", "microsoft/deberta-v3-base": "deberta-v3-base",
              "sentence-transformers/all-MiniLM-L6-v2": "minilm-l6-v2"}


# ----------------------------------------------------------------------------------------------- data
def content_hash(path):
    h = hashlib.sha256()
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            h.update(("\x1f".join(row[k] for k in ("text_a", "text_b", "label", "source")) + "\n").encode("utf-8"))
    return h.hexdigest()


def find_split(data_dir, split):
    if data_dir:
        cands = [os.path.join(data_dir, f"{split}_pairs.csv")]
    else:
        cands = sorted(glob.glob(f"/kaggle/input/**/{split}_pairs.csv", recursive=True))
        here = os.path.dirname(os.path.abspath(__file__))
        cands.append(os.path.join(here, "..", "reproducibility", "data", f"{split}_pairs.csv"))
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError(f"{split}_pairs.csv not found in {cands}. Attach the DePlag splits dataset "
                            f"(train/val/test_pairs.csv from experiments/reproducibility/data) or pass --data_dir.")


def load_splits(data_dir):
    import pandas as pd
    out = {}
    for split in ("train", "val", "test"):
        path = find_split(data_dir, split)
        digest = content_hash(path)
        if digest != SPLIT_HASHES[split]:
            raise ValueError(f"{path}: content hash {digest} != expected {SPLIT_HASHES[split]} - not the paper split")
        df = pd.read_csv(path, keep_default_na=False)
        df["label"] = df["label"].astype(int)
        assert len(df) == SPLIT_SIZES[split], (split, len(df))
        print(f"DATA {split}: {path} shape={df.shape} sha256(content)={digest[:16]}... "
              f"labels={df.label.value_counts().to_dict()} sources={df.source.value_counts().to_dict()}", flush=True)
        out[split] = df.reset_index(drop=True)
    return out


def source_weights(sources, temperature):
    """Per-example sampling weights so that p(source) ~ n_source ** (1/T)."""
    sources = np.asarray(sources)
    names, counts = np.unique(sources, return_counts=True)
    target = counts.astype(np.float64) ** (1.0 / temperature)
    target /= target.sum()
    per_src = {n: t / c for n, t, c in zip(names, target, counts)}
    w = np.array([per_src[s] for s in sources], dtype=np.float64)
    table = {n: {"n": int(c), "natural": float(c / counts.sum()), "target": float(t), "expected_draws": float(t * len(sources)),
                 "upsampling_factor": float(t * len(sources) / c)} for n, c, t in zip(names, counts, target)}
    return w, table


def make_epoch_sampler(weights, seed, sources):
    import torch
    from torch.utils.data import Sampler

    class EpochWeightedSampler(Sampler):
        """Draws len(weights) indices with replacement; deterministic per (seed, epoch) so resumes are exact."""

        def __init__(self):
            self.weights = torch.as_tensor(weights, dtype=torch.double)
            self.num_samples = len(weights)
            self.epoch, self._explicit = 0, False

        def set_epoch(self, epoch):
            self.epoch, self._explicit = int(epoch), True

        def __len__(self):
            return self.num_samples

        def __iter__(self):
            g = torch.Generator()
            g.manual_seed(seed + self.epoch)
            idx = torch.multinomial(self.weights, self.num_samples, replacement=True, generator=g).tolist()
            src, cnt = np.unique(np.asarray(sources)[idx], return_counts=True)
            print(f"SAMPLER epoch={self.epoch} generator_seed={seed + self.epoch} draws={dict(zip(src.tolist(), cnt.tolist()))}",
                  flush=True)
            if not self._explicit:
                self.epoch += 1
            return iter(idx)

    return EpochWeightedSampler()


# -------------------------------------------------------------------------------------------- metrics
def metric_dict(y_true, proba, threshold=0.5):
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=np.float64)
    assert np.isfinite(proba).all(), "non-finite scores"
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(set(y_true.tolist())) == 2 else float("nan"),
        "threshold": float(threshold),
    }


def threshold_sweep(y_true, proba):
    """Same 181-point grid and ranking (accuracy, then MCC) as deplag_cross_encoder_training.ipynb."""
    import pandas as pd
    rows = [metric_dict(y_true, proba, t) for t in np.linspace(0.05, 0.95, 181)]
    return pd.DataFrame(rows).sort_values(["accuracy", "mcc"], ascending=False)


def per_source(df, y, proba, threshold):
    rows = []
    for src in sorted(df.source.unique()):
        idx = df.source.values == src
        m = metric_dict(y[idx], proba[idx], threshold)
        m.update(source=src, n=int(idx.sum()), n_pos=int(y[idx].sum()))
        rows.append(m)
    return rows


def logits_to_proba(logits):
    z = np.asarray(logits, dtype=np.float64)
    assert np.isfinite(z).all(), "non-finite logits"
    if z.ndim == 1 or z.shape[1] == 1:
        return 1.0 / (1.0 + np.exp(-np.clip(z.reshape(-1), -50, 50)))
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -50, 50))
    return e[:, 1] / e.sum(axis=1)


# ------------------------------------------------------------------------- long-pair scoring (sliding window)
def _windows(n, size):
    """Start offsets of windows of `size` tokens over n tokens, 50% overlap, last window flush with the end."""
    if n <= size:
        return [0]
    stride = max(1, size // 2)
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] != n - size:
        starts.append(n - size)
    return starts


def build_pair_inputs(tok, text_a, text_b, max_length):
    """Model inputs for one pair. If the pair fits in max_length it is encoded exactly as in training;
    otherwise both texts are cut into overlapping token windows and every (window_a, window_b) combination is
    encoded. Budget: a side that fits in half the budget is kept whole and the other side gets the rest;
    otherwise each side gets half. Returns a list of encodings (one per chunk pair)."""
    ids_a = tok(text_a, add_special_tokens=False)["input_ids"]
    ids_b = tok(text_b, add_special_tokens=False)["input_ids"]
    budget = max_length - (len(tok("", "")["input_ids"]))  # number of special tokens in a pair encoding
    if len(ids_a) + len(ids_b) <= budget:
        # fits: encoded exactly as during training
        return [tok(text_a, text_b, truncation=True, max_length=max_length)]
    half = budget // 2
    if len(ids_a) <= half:
        wa, wb = len(ids_a), budget - len(ids_a)
    elif len(ids_b) <= half:
        wa, wb = budget - len(ids_b), len(ids_b)
    else:
        wa, wb = half, budget - half
    # windows are cut on token ids, decoded, and re-encoded as a normal pair (version-stable across tokenizer
    # APIs); truncation=True only guards the rare case where re-encoding a decoded window adds a token
    chunks_a = [tok.decode(ids_a[s:s + wa]) for s in _windows(len(ids_a), wa)]
    chunks_b = [tok.decode(ids_b[s:s + wb]) for s in _windows(len(ids_b), wb)]
    return [tok(ca, cb, truncation=True, max_length=max_length) for ca, cb in itertools.product(chunks_a, chunks_b)]


def score_pairs(model, tok, texts_a, texts_b, max_length, batch_size=64, device=None, fp16=True):
    """P(plagiarism) for each pair; for pairs over max_length, the max over chunk pairs (max-pooling).
    Returns (proba, n_chunks) as numpy arrays."""
    import torch
    device = device or next(model.parameters()).device
    model.eval()
    owners, encs = [], []
    for i, (a, b) in enumerate(zip(texts_a, texts_b)):
        e = build_pair_inputs(tok, a, b, max_length)
        owners.extend([i] * len(e))
        encs.extend(e)
    n_chunks = np.bincount(owners, minlength=len(texts_a))
    order = np.argsort([len(e["input_ids"]) for e in encs], kind="stable")  # length-sorted batches: less padding
    chunk_p = np.empty(len(encs), dtype=np.float64)
    use_amp = fp16 and device.type == "cuda"
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            ids = order[s:s + batch_size]
            batch = tok.pad([encs[j] for j in ids], return_tensors="pt")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            chunk_p[ids] = logits_to_proba(logits.float().cpu().numpy())
    proba = np.full(len(texts_a), -np.inf)
    np.maximum.at(proba, np.asarray(owners), chunk_p)
    assert np.isfinite(proba).all()
    return proba, n_chunks


def count_over_length(tok, df, max_length):
    enc = tok(list(df.text_a), list(df.text_b), add_special_tokens=True, truncation=False)
    lens = np.array([len(x) for x in enc["input_ids"]])
    return int((lens > max_length).sum()), int(lens.max()), float(np.percentile(lens, 99))


# ----------------------------------------------------------------------------------------- utilities
def set_all_seeds(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def env_report():
    import torch, transformers
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(f"ENV python={sys.version.split()[0]} torch={torch.__version__} transformers={transformers.__version__} "
          f"gpu={gpu} gpu_count={torch.cuda.device_count()}", flush=True)
    assert torch.cuda.is_available(), "no GPU: enable a GPU accelerator in the Kaggle notebook settings"


def prepare_run_dir(run_dir, import_from):
    if import_from:
        if not os.path.isdir(import_from):
            raise FileNotFoundError(import_from)
        if os.path.exists(run_dir):
            raise FileExistsError(f"{run_dir} already exists; refusing to overwrite it with --import_from")
        shutil.copytree(import_from, run_dir)
        print(f"IMPORTED {import_from} -> {run_dir}", flush=True)
    os.makedirs(run_dir, exist_ok=True)


def last_checkpoint(path):
    cks = [d for d in glob.glob(os.path.join(path, "checkpoint-*")) if os.path.isdir(d)]
    return max(cks, key=lambda d: int(d.rsplit("-", 1)[1])) if cks else None


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def finalize(run_dir, cfg, splits, val_proba, test_proba, extra):
    """Threshold on validation, evaluate once on test, write results.json and prediction CSVs."""
    import pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix
    y_val, y_test = splits["val"].label.values, splits["test"].label.values
    sweep = threshold_sweep(y_val, val_proba)
    sweep.to_csv(os.path.join(run_dir, "val_threshold_sweep.csv"), index=False)
    thr = float(sweep.iloc[0].threshold)
    test_pred = (test_proba >= thr).astype(int)
    results = {
        "config": cfg,
        "threshold": thr,
        "validation": metric_dict(y_val, val_proba, thr),
        "test": metric_dict(y_test, test_proba, thr),
        "validation_at_0.5": metric_dict(y_val, val_proba, 0.5),
        "test_at_0.5": metric_dict(y_test, test_proba, 0.5),
        "per_source_validation": per_source(splits["val"], y_val, val_proba, thr),
        "per_source_test": per_source(splits["test"], y_test, test_proba, thr),
        "confusion_matrix_test": confusion_matrix(y_test, test_pred).tolist(),
        **extra,
    }
    write_json(os.path.join(run_dir, "results.json"), results)
    pd.DataFrame(results["per_source_test"]).to_csv(os.path.join(run_dir, "per_source_test.csv"), index=False)
    pd.DataFrame(results["per_source_validation"]).to_csv(os.path.join(run_dir, "per_source_validation.csv"), index=False)
    for split, proba in (("val", val_proba), ("test", test_proba)):
        d = splits[split]
        pd.DataFrame({"label": d.label.values, "proba": proba, "pred": (proba >= thr).astype(int),
                      "source": d.source.values}).to_csv(os.path.join(run_dir, f"{split}_predictions.csv"), index=False)
    print("THRESHOLD (validation-selected):", thr)
    print("VALIDATION", json.dumps(results["validation"]))
    print("TEST", json.dumps(results["test"]))
    for r in results["per_source_validation"]:
        print("VAL_SOURCE", json.dumps(r))
    for r in results["per_source_test"]:
        print("TEST_SOURCE", json.dumps(r))
    print(classification_report(y_test, test_pred, target_names=["Not Plagiarism", "Plagiarism"], digits=4, zero_division=0))
    return results


# ------------------------------------------------------------------------------------- cross-encoder
def run_cross(a):
    import pandas as pd
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments)

    tag = MODEL_TAGS.get(a.model, a.model.replace("/", "__"))
    family = f"cross_{tag}_L{a.max_length}_{a.sampling}" + (f"T{a.temperature:g}" if a.sampling == "temperature" else "")
    run_dir = os.path.join(a.out_root, family, f"seed{a.seed}")
    if os.path.isfile(os.path.join(run_dir, "results.json")) and not a.import_from:
        print(f"SKIP {run_dir}/results.json exists", flush=True)
        return
    prepare_run_dir(run_dir, a.import_from)
    if os.path.isfile(os.path.join(run_dir, "results.json")):
        print(f"SKIP imported run already finished: {run_dir}", flush=True)
        return
    env_report()
    set_all_seeds(a.seed)

    cfg = {k: v for k, v in vars(a).items() if k != "func"}
    cfg.update(family=family, run_dir=run_dir, data_seed=42, train_seed=a.seed,
               effective_batch_size=a.per_device_batch_size * a.grad_accum)
    print("CONFIG", json.dumps(cfg, indent=2), flush=True)
    write_json(os.path.join(run_dir, "config.json"), cfg)

    splits = load_splits(a.data_dir)
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    for s, d in splits.items():
        n_over, mx, p99 = count_over_length(tok, d, a.max_length)
        print(f"LENGTH {s}: pairs_over_{a.max_length}={n_over} max_tokens={mx} p99_tokens={p99:.0f}", flush=True)

    def encode(df):
        ds = Dataset.from_pandas(df[["text_a", "text_b", "label"]], preserve_index=False)
        ds = ds.map(lambda b: tok(b["text_a"], b["text_b"], truncation=True, max_length=a.max_length), batched=True,
                    remove_columns=["text_a", "text_b"])
        return ds.rename_column("label", "labels")

    train_ds, val_ds = encode(splits["train"]), encode(splits["val"])
    print("TENSORS train", train_ds, "\nTENSORS val", val_ds, flush=True)

    train_sources = splits["train"].source.values
    if a.sampling == "temperature":
        weights, table = source_weights(train_sources, a.temperature)
        print("SAMPLING temperature", a.temperature, json.dumps(table, indent=2), flush=True)
        cfg["sampling_table"] = table
        write_json(os.path.join(run_dir, "config.json"), cfg)
    else:
        weights = None

    val_sources = splits["val"].source.values

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        proba = logits_to_proba(logits)
        m = metric_dict(labels, proba, 0.5)
        for src in SOURCES:
            idx = val_sources == src
            m[f"mcc_{src}"] = metric_dict(labels[idx], proba[idx], 0.5)["mcc"]
            m[f"f1_{src}"] = metric_dict(labels[idx], proba[idx], 0.5)["f1"]
        return m

    sampler_used = []

    class SourceSampledTrainer(Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            if weights is None:
                return super()._get_train_sampler(*args, **kwargs)
            sampler_used.append(True)
            return make_epoch_sampler(weights, a.seed, train_sources)

    # fp32 master weights: transformers v5 loads checkpoints in their stored dtype by default, and an fp16-stored
    # checkpoint (deberta-v3-base) then fails under AMP with "Attempting to unscale FP16 gradients".
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2, dtype=torch.float32)
    model.config.use_cache = False
    print(f"MODEL dtype={next(model.parameters()).dtype}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MODEL {a.model} params={n_params:,}", flush=True)

    steps_per_epoch = math.ceil(len(train_ds) / (a.per_device_batch_size * a.grad_accum))
    warmup_steps = int(steps_per_epoch * a.epochs * a.warmup_ratio)
    args = TrainingArguments(
        output_dir=run_dir,
        learning_rate=a.lr,
        per_device_train_batch_size=a.per_device_batch_size,
        gradient_accumulation_steps=a.grad_accum,
        per_device_eval_batch_size=a.eval_batch_size,
        num_train_epochs=a.epochs,
        weight_decay=a.weight_decay,
        warmup_steps=warmup_steps,
        max_grad_norm=1.0,
        optim="adamw_torch",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        label_smoothing_factor=a.label_smoothing,
        fp16=not a.no_fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=100,
        report_to="none",
        seed=a.seed,
        data_seed=a.seed,
        dataloader_num_workers=2,
    )
    print(f"SCHEDULE steps_per_epoch={steps_per_epoch} warmup_steps={warmup_steps}", flush=True)
    trainer = SourceSampledTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tok,
        data_collator=DataCollatorWithPadding(tokenizer=tok, pad_to_multiple_of=8), compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    ck = last_checkpoint(run_dir)
    print("RESUME from", ck if ck else "scratch", flush=True)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=ck)
    train_minutes = (time.time() - t0) / 60
    if weights is not None and not sampler_used:
        raise RuntimeError("Trainer never requested the temperature sampler (transformers API change?)")
    best_dir = os.path.join(run_dir, "best_model")
    trainer.save_model(best_dir)
    tok.save_pretrained(best_dir)
    write_json(os.path.join(run_dir, "log_history.json"), trainer.state.log_history)
    epoch_rows = [r for r in trainer.state.log_history if "eval_f1" in r]
    pd.DataFrame(epoch_rows).to_csv(os.path.join(run_dir, "val_per_epoch.csv"), index=False)
    for r in epoch_rows:
        print("EPOCH_VAL", json.dumps({k: r[k] for k in r if k == "epoch" or k.startswith("eval_mcc") or k == "eval_f1"}))
    print("BEST checkpoint", trainer.state.best_model_checkpoint, "metric", trainer.state.best_metric, flush=True)

    model = trainer.model.to("cuda").eval()
    val_proba, val_chunks = score_pairs(model, tok, list(splits["val"].text_a), list(splits["val"].text_b),
                                        a.max_length, a.eval_batch_size)
    test_proba, test_chunks = score_pairs(model, tok, list(splits["test"].text_a), list(splits["test"].text_b),
                                          a.max_length, a.eval_batch_size)
    finalize(run_dir, cfg, splits, val_proba, test_proba, {
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "train_minutes": train_minutes,
        "val_pairs_windowed": int((val_chunks > 1).sum()),
        "test_pairs_windowed": int((test_chunks > 1).sum()),
    })
    if not a.keep_checkpoints:
        for d in glob.glob(os.path.join(run_dir, "checkpoint-*")):
            shutil.rmtree(d)
        print("Removed epoch checkpoints (best_model/ kept). Use --keep_checkpoints to keep them.", flush=True)
    print("DONE", run_dir, flush=True)


# ---------------------------------------------------------------------------------------- bi-encoder
def run_bi(a):
    import pandas as pd
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
    from sentence_transformers.evaluation import BinaryClassificationEvaluator
    from torch.utils.data import BatchSampler
    from transformers import EarlyStoppingCallback

    tag = MODEL_TAGS.get(a.model, a.model.replace("/", "__"))
    family = f"bi_{tag}_L{a.max_seq_length}_{a.loss}_{a.sampling}" + (f"T{a.temperature:g}" if a.sampling == "temperature" else "")
    run_dir = os.path.join(a.out_root, family, f"seed{a.seed}")
    if os.path.isfile(os.path.join(run_dir, "results.json")) and not a.import_from:
        print(f"SKIP {run_dir}/results.json exists", flush=True)
        return
    prepare_run_dir(run_dir, a.import_from)
    if os.path.isfile(os.path.join(run_dir, "results.json")):
        print(f"SKIP imported run already finished: {run_dir}", flush=True)
        return
    env_report()
    import sentence_transformers
    print("ENV sentence_transformers", sentence_transformers.__version__, flush=True)
    set_all_seeds(a.seed)

    cfg = {k: v for k, v in vars(a).items() if k != "func"}
    cfg.update(family=family, run_dir=run_dir, data_seed=42, train_seed=a.seed,
               effective_batch_size=a.per_device_batch_size * a.grad_accum)
    print("CONFIG", json.dumps(cfg, indent=2), flush=True)
    write_json(os.path.join(run_dir, "config.json"), cfg)

    splits = load_splits(a.data_dir)
    model = SentenceTransformer(a.model, device="cuda")
    model.max_seq_length = a.max_seq_length
    print(f"MODEL {a.model} max_seq_length={model.max_seq_length}", flush=True)

    train_ds = Dataset.from_dict({"sentence1": list(splits["train"].text_a), "sentence2": list(splits["train"].text_b),
                                  "label": splits["train"].label.astype(int).tolist()})
    print("TENSORS train", train_ds, flush=True)
    train_sources = splits["train"].source.values
    if a.sampling == "temperature":
        weights, table = source_weights(train_sources, a.temperature)
        print("SAMPLING temperature", a.temperature, json.dumps(table, indent=2), flush=True)
        cfg["sampling_table"] = table
        write_json(os.path.join(run_dir, "config.json"), cfg)
    else:
        weights = None

    val = splits["val"]
    evaluator = BinaryClassificationEvaluator(list(val.text_a), list(val.text_b), val.label.astype(int).tolist(),
                                              name="val", batch_size=a.eval_batch_size)
    loss = (losses.OnlineContrastiveLoss(model, margin=a.margin) if a.loss == "online_contrastive"
            else losses.CosineSimilarityLoss(model))

    sampler_used = []

    class SourceSampledSTTrainer(SentenceTransformerTrainer):
        def get_batch_sampler(self, dataset, *args, **kwargs):
            # no eval_dataset is passed (the evaluator does validation), so the only 120k-row dataset is train
            if weights is None or len(dataset) != len(weights):
                return super().get_batch_sampler(dataset, *args, **kwargs)
            sampler_used.append(True)
            batch_size = kwargs.get("batch_size", args[0] if len(args) > 0 else None)
            drop_last = kwargs.get("drop_last", args[1] if len(args) > 1 else False)
            sampler = make_epoch_sampler(weights, a.seed, train_sources)

            class _BS(BatchSampler):
                def set_epoch(self, epoch):
                    self.sampler.set_epoch(epoch)

            return _BS(sampler, batch_size, drop_last)

    steps_per_epoch = math.ceil(len(train_ds) / (a.per_device_batch_size * a.grad_accum))
    args = SentenceTransformerTrainingArguments(
        output_dir=run_dir,
        learning_rate=a.lr,
        per_device_train_batch_size=a.per_device_batch_size,
        gradient_accumulation_steps=a.grad_accum,
        per_device_eval_batch_size=a.eval_batch_size,
        num_train_epochs=a.epochs,
        weight_decay=a.weight_decay,
        warmup_steps=int(steps_per_epoch * a.epochs * a.warmup_ratio),
        max_grad_norm=1.0,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_val_cosine_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=not a.no_fp16,
        logging_steps=100,
        report_to="none",
        seed=a.seed,
        data_seed=a.seed,
    )
    trainer = SourceSampledSTTrainer(model=model, args=args, train_dataset=train_ds, loss=loss, evaluator=evaluator,
                                     callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    ck = last_checkpoint(run_dir)
    print("RESUME from", ck if ck else "scratch", flush=True)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=ck)
    train_minutes = (time.time() - t0) / 60
    if weights is not None and not sampler_used:
        raise RuntimeError("SentenceTransformerTrainer never requested the temperature sampler (API change?)")
    best_dir = os.path.join(run_dir, "best_model")
    trainer.model.save(best_dir)
    write_json(os.path.join(run_dir, "log_history.json"), trainer.state.log_history)
    epoch_rows = [r for r in trainer.state.log_history if "eval_val_cosine_f1" in r]
    pd.DataFrame(epoch_rows).to_csv(os.path.join(run_dir, "val_per_epoch.csv"), index=False)
    print("BEST checkpoint", trainer.state.best_model_checkpoint, "metric", trainer.state.best_metric, flush=True)

    def cosine(df):
        ea = trainer.model.encode(list(df.text_a), batch_size=a.eval_batch_size, convert_to_tensor=True, normalize_embeddings=True)
        eb = trainer.model.encode(list(df.text_b), batch_size=a.eval_batch_size, convert_to_tensor=True, normalize_embeddings=True)
        return (ea * eb).sum(-1).float().cpu().numpy().astype(np.float64)

    val_cos, test_cos = cosine(splits["val"]), cosine(splits["test"])
    # cosine in [-1, 1] -> (cos + 1) / 2 in [0, 1], so the identical 0.05..0.95 threshold grid is used
    results = finalize(run_dir, cfg, splits, (val_cos + 1) / 2, (test_cos + 1) / 2, {
        "score": "(cosine + 1) / 2", "best_checkpoint": trainer.state.best_model_checkpoint, "train_minutes": train_minutes})
    print("THRESHOLD as cosine:", 2 * results["threshold"] - 1)
    for split, c in (("val", val_cos), ("test", test_cos)):
        p = os.path.join(run_dir, f"{split}_predictions.csv")
        d = pd.read_csv(p)
        d["cosine"] = c
        d.to_csv(p, index=False)
    if not a.keep_checkpoints:
        for d in glob.glob(os.path.join(run_dir, "checkpoint-*")):
            shutil.rmtree(d)
    print("DONE", run_dir, flush=True)


# ------------------------------------------------------------------------------------------- predict
def run_predict(a):
    import pandas as pd
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    env_report()
    tok = AutoTokenizer.from_pretrained(a.model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(a.model_dir).to("cuda").eval()
    df = pd.read_csv(a.csv, keep_default_na=False)
    print(f"DATA {a.csv} shape={df.shape}", flush=True)
    proba, chunks = score_pairs(model, tok, list(df[a.col_a].astype(str)), list(df[a.col_b].astype(str)),
                                a.max_length, a.eval_batch_size)
    df["proba"] = proba
    df["n_chunks"] = chunks
    df.to_csv(a.out, index=False)
    print(f"WROTE {a.out}: pairs={len(df)} windowed={(chunks > 1).sum()} max_chunks={chunks.max()}", flush=True)


# ----------------------------------------------------------------------------------------- aggregate
def run_aggregate(a):
    import pandas as pd
    fam_dir = os.path.join(a.out_root, a.family)
    runs = sorted(glob.glob(os.path.join(fam_dir, "seed*", "results.json")))
    if not runs:
        raise FileNotFoundError(f"no seed*/results.json under {fam_dir}")
    rows = []
    for p in runs:
        r = json.load(open(p, encoding="utf-8"))
        seed = r["config"]["seed"]
        rows.append({"seed": seed, "source": "all", "split": "test", **r["test"]})
        rows.append({"seed": seed, "source": "all", "split": "validation", **r["validation"]})
        for s in r["per_source_test"]:
            rows.append({"seed": seed, "split": "test", **s})
        for s in r["per_source_validation"]:
            rows.append({"seed": seed, "split": "validation", **s})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(fam_dir, "seed_metrics.csv"), index=False)
    metrics = ["accuracy", "precision", "recall", "f1", "mcc", "roc_auc", "threshold"]
    g = df.groupby(["split", "source"])[metrics]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).join(g.size().rename("n_seeds"))
    summary.to_csv(os.path.join(fam_dir, "seed_summary.csv"))
    pd.set_option("display.width", 200)
    print(df.to_string())
    print(summary.to_string())
    print("WROTE", os.path.join(fam_dir, "seed_metrics.csv"), "and seed_summary.csv")


# -------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--seed", type=int, default=42, help="training seed; paper runs use 42, 100, 2026")
        sp.add_argument("--data_dir", default=None, help="folder with train/val/test_pairs.csv (default: search /kaggle/input)")
        sp.add_argument("--out_root", default=DEFAULT_OUT)
        sp.add_argument("--import_from", default=None, help="previous run dir (e.g. under /kaggle/input) to resume from")
        sp.add_argument("--sampling", choices=["temperature", "natural"], default="temperature")
        sp.add_argument("--temperature", type=float, default=2.0)
        sp.add_argument("--epochs", type=int, default=3)
        sp.add_argument("--weight_decay", type=float, default=0.01)
        sp.add_argument("--warmup_ratio", type=float, default=0.06)
        sp.add_argument("--eval_batch_size", type=int, default=64)
        sp.add_argument("--keep_checkpoints", action="store_true")
        sp.add_argument("--no_fp16", action="store_true", help="train in fp32 (e.g. if DeBERTa-v3 hits NaN under fp16)")

    c = sub.add_parser("cross", help="fine-tune a cross-encoder")
    common(c)
    c.add_argument("--model", default="roberta-base", help="roberta-base | microsoft/deberta-v3-base")
    c.add_argument("--max_length", type=int, default=512)
    c.add_argument("--lr", type=float, default=5e-6, help="notebook value; see README_PHASE1 before changing")
    c.add_argument("--per_device_batch_size", type=int, default=16)
    c.add_argument("--grad_accum", type=int, default=2)
    c.add_argument("--label_smoothing", type=float, default=0.05)
    c.set_defaults(func=run_cross)

    b = sub.add_parser("bi", help="fine-tune the SBERT bi-encoder baseline")
    common(b)
    b.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    b.add_argument("--max_seq_length", type=int, default=256, help="per sentence (bi-encoder encodes each side alone)")
    b.add_argument("--lr", type=float, default=2e-5)
    b.add_argument("--per_device_batch_size", type=int, default=32)
    b.add_argument("--grad_accum", type=int, default=1)
    b.add_argument("--loss", choices=["online_contrastive", "cosine"], default="online_contrastive")
    b.add_argument("--margin", type=float, default=0.5)
    b.set_defaults(func=run_bi)

    pr = sub.add_parser("predict", help="score a CSV with a trained cross-encoder (sliding window for long pairs)")
    pr.add_argument("--model_dir", required=True)
    pr.add_argument("--csv", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--col_a", default="text_a")
    pr.add_argument("--col_b", default="text_b")
    pr.add_argument("--max_length", type=int, default=512)
    pr.add_argument("--eval_batch_size", type=int, default=64)
    pr.set_defaults(func=run_predict)

    ag = sub.add_parser("aggregate", help="mean +- std across seeds for one run family")
    ag.add_argument("--family", required=True, help="e.g. cross_roberta-base_L512_temperatureT2")
    ag.add_argument("--out_root", default=DEFAULT_OUT)
    ag.set_defaults(func=run_aggregate)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
