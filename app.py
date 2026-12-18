"""
app.py
======
DePlag Plagiarism Detection — Inference Pipeline

Decision model: the fine-tuned DeBERTa-v3-base cross-encoder (Phase 1 run cross_deberta-v3-base_L512_natural,
seed 42). Pairs longer than 512 tokens are scored with the same chunk-pair max-pooling used in the paper's
evaluation (experiments/kaggle/deplag_phase1.score_pairs). The decision threshold is the one that run selected
on the validation split (results.json next to the model folder).

The fine-tuned SBERT bi-encoder (all-MiniLM-L6-v2, same split) supplies the cosine similarity shown in the UI
and used by the plagiarism sub-type heuristic. It plays no part in the verdict or in the explanations, which
are computed on the cross-encoder (explainability/cross_encoder_xai.py).

Paths (override with environment variables):
  DEPLAG_CE_DIR      cross-encoder folder (config, weights, tokenizer)  default models/deberta_v3_seed42/best_model
  DEPLAG_RESULTS     Phase 1 results.json holding the threshold          default <DEPLAG_CE_DIR>/../results.json
  DEPLAG_SBERT_DIR   fine-tuned SBERT folder                              default models/sbert_minilm_ft_seed42/best_model
"""

import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "kaggle"))
from nlp.preprocess import normalize
from deplag_phase1 import score_pairs  # identical long-pair handling to the paper's evaluation

CROSS_ENCODER_PATH = os.environ.get("DEPLAG_CE_DIR", os.path.join(ROOT, "models", "deberta_v3_seed42", "best_model"))
RESULTS_PATH = os.environ.get("DEPLAG_RESULTS", os.path.join(os.path.dirname(CROSS_ENCODER_PATH), "results.json"))
SBERT_PATH = os.environ.get("DEPLAG_SBERT_DIR", os.path.join(ROOT, "models", "sbert_minilm_ft_seed42", "best_model"))
MAX_LENGTH = 512  # must match training (Phase 1)

_model = None      # cross-encoder
_tokenizer = None
_threshold = None  # validation-selected decision threshold
_sbert = None      # fine-tuned bi-encoder (UI cosine + sub-type heuristic)
_device = None


def _load_models():
    global _model, _tokenizer, _threshold, _sbert, _device
    for p in (CROSS_ENCODER_PATH, RESULTS_PATH, SBERT_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(f"[DePlag] missing {p} (see the path settings at the top of app.py)")

    if _model is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[DePlag] Loading cross-encoder from '{CROSS_ENCODER_PATH}' on {_device} ...")
        _tokenizer = AutoTokenizer.from_pretrained(CROSS_ENCODER_PATH, use_fast=True)
        _model = AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER_PATH, dtype=torch.float32)
        _model.to(_device).eval()
        print(f"[DePlag] Cross-encoder loaded ({_model.config.model_type}, "
              f"{sum(p.numel() for p in _model.parameters()) / 1e6:.0f}M params, mask token {_tokenizer.mask_token!r})")

    if _threshold is None:
        with open(RESULTS_PATH, encoding="utf-8") as f:
            _threshold = float(json.load(f)["threshold"])
        print(f"[DePlag] Decision threshold: {_threshold:.4f} (selected on the validation split)")

    if _sbert is None:
        from sentence_transformers import SentenceTransformer
        print(f"[DePlag] Loading fine-tuned SBERT from '{SBERT_PATH}' ...")
        _sbert = SentenceTransformer(SBERT_PATH, device=str(_device))


def _predict_batch(pairs: list[tuple[str, str]]) -> np.ndarray:
    """P(plagiarism) per pair; pairs over MAX_LENGTH tokens are max-pooled over chunk pairs."""
    proba, _ = score_pairs(_model, _tokenizer, [a for a, _ in pairs], [b for _, b in pairs], MAX_LENGTH,
                           batch_size=32, device=_device)
    return proba


def _cosines(pairs_n: list[tuple[str, str]]) -> np.ndarray:
    flat = [t for pair in pairs_n for t in pair]
    emb = _sbert.encode(flat, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return (emb[0::2] * emb[1::2]).sum(1)


def _result(proba: float, cosine_sim: float, jaccard: float) -> dict:
    is_plag = bool(proba >= _threshold)
    return {
        "is_plagiarism": is_plag,
        "confidence": round(float(proba), 4),
        "label": "Plagiarism" if is_plag else "Not Plagiarism",
        "plagiarism_type": _classify_type(is_plag, cosine_sim, jaccard),
        "cosine_similarity": round(float(cosine_sim), 4),
        "word_overlap": round(jaccard, 4),
    }


def detect_plagiarism(text_a: str, text_b: str) -> dict:
    """Verdict for one pair: is_plagiarism, confidence (P_theta), label, plagiarism_type, cosine_similarity, word_overlap."""
    return detect_batch([(text_a, text_b)])[0]


def detect_batch(pairs: list[tuple[str, str]]) -> list[dict]:
    _load_models()
    pairs_n = [(normalize(a), normalize(b)) for a, b in pairs]
    probas = _predict_batch(pairs_n)
    cos = _cosines(pairs_n)
    return [_result(float(p), float(c), _jaccard(a, b)) for p, c, (a, b) in zip(probas, cos, pairs_n)]


def _jaccard(text_a: str, text_b: str) -> float:
    """Jaccard similarity on word sets."""
    a_words, b_words = set(text_a.lower().split()), set(text_b.lower().split())
    union = len(a_words | b_words)
    return len(a_words & b_words) / union if union else 0.0


def _classify_type(is_plag: bool, cosine_sim: float, jaccard: float) -> str:
    """Heuristic plagiarism sub-type based on similarity signals."""
    if not is_plag:
        return "None"
    if jaccard > 0.7:
        return "Verbatim Copy"
    if jaccard > 0.3:
        return "Patchwriting"
    if cosine_sim > 0.85:
        return "Structural Plagiarism"
    return "Paraphrase Plagiarism"


if __name__ == "__main__":
    examples = [
        ("The quick brown fox jumps over the lazy dog.", "A fast auburn fox leaps across a sleepy canine."),
        ("Climate change is accelerating due to greenhouse gas emissions.",
         "Global warming is speeding up because of carbon dioxide in the atmosphere."),
        ("I love eating pizza on Friday nights.", "Quantum mechanics describes the behavior of subatomic particles."),
    ]
    print("\n" + "=" * 60 + "\nDePlag — Plagiarism Detection Demo (DeBERTa-v3 cross-encoder)\n" + "=" * 60)
    for i, (a, b) in enumerate(examples, 1):
        r = detect_plagiarism(a, b)
        print(f"\nPair {i}:\n  A: {a}\n  B: {b}\n  -> {r['label']} ({r['confidence']:.1%})\n     Type: {r['plagiarism_type']}"
              f"\n     Cosine sim: {r['cosine_similarity']}  |  Word overlap: {r['word_overlap']}")
