# DePlag: Explainable Paraphrase-Plagiarism Detection

DePlag decides whether a suspicious text is a paraphrase of a source text, and shows which words
drive that decision. A fine-tuned DeBERTa-v3 cross-encoder makes the verdict, and the explanations
are computed on that same model.

The system compares **pairs of texts**. It does not search for the source.

## How it works

```
source text A, suspicious text B
        |
   normalize()
        |
 DeBERTa-v3 cross-encoder -> P(plagiarism)  --> verdict = P >= threshold
        |
 fine-tuned SBERT cosine(A, B);  word-set Jaccard(A, B)  --> sub-type label
        |
 if flagged:
     Integrated Gradients on the cross-encoder  --> word heat-map
     counterfactual search by word deletion     --> words whose removal flips the verdict
        |
 JSON response + web UI (also lists shared words and spaCy entities)
```

- **Verdict:** `microsoft/deberta-v3-base` (184M parameters), fine-tuned on 120,000 pairs from
  MRPC, PAWS, QQP and STS-B: 3 epochs, learning rate 2e-5, effective batch size 32, label
  smoothing 0.05, maximum length 512. Longer pairs are scored in overlapping windows and
  max-pooled. The threshold is the one with the best validation accuracy (0.455 for seed 42).
- **Sub-type label** (heuristic, not validated against annotated data): Jaccard > 0.7 is
  "Verbatim Copy", > 0.3 is "Patchwriting", otherwise cosine > 0.85 is "Structural Plagiarism",
  else "Paraphrase Plagiarism". It does not affect the verdict.
- **Counterfactual search:** deletes content words from the suspicious text until P falls below
  the threshold, or until 10 words are deleted, then restores words that were not needed. With at
  most 10 candidate words left it scores all of them; with more, it scores a seeded random
  shortlist of ceil(sqrt(n)). The server runs it for suspicious texts of at most 80 words.

## Results

Held-out test set (n = 10,000), mean ± standard deviation over training seeds 42, 100 and 2026:

| Metric | Test |
|---|---|
| Accuracy | 91.43 ± 0.07% |
| Precision / Recall | 89.77 ± 0.75% / 93.53 ± 0.82% |
| F1 | 91.60 ± 0.03% |
| MCC | 0.829 ± 0.001 |
| ROC-AUC | 0.969 ± 0.001 |

| Source | n | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| QQP | 6,825 | 90.56% | 90.31% | 0.965 |
| PAWS | 2,737 | 93.95% | 94.58% | 0.978 |
| STS-B | 355 | 91.46% | 91.74% | 0.972 |
| MRPC | 83 | 79.52% | 87.40% | 0.801 |

On the same test set, a RoBERTa-base cross-encoder trained the same way reaches 89.99 ± 0.03%
accuracy, and fine-tuned SBERT cosine similarity reaches 84.26%.

Limits:

- MRPC has only 83 test pairs, so treat that row as indicative.
- On external corpora, without retraining, the detector leads the baselines on short adversarial
  pairs (APT, PADBen) but misses many cases in long passages: 57.9% accuracy on Clough-Stevenson,
  where TF-IDF reaches 91.6%. On Webis-CPC-11 its ROC-AUC is 0.403, below chance.
- In the counterfactual benchmark, a random shortlist did as well as or better than
  gradient-guided shortlists. The search therefore does not use gradients; Integrated Gradients
  only draws the heat-map.

## Setup

```bash
git clone https://github.com/Darsh-14/DePlag--A-Web-Based-Explainable-NLP-System-for-Detecting-Paraphrased-Plagiarism.git
cd DePlag--A-Web-Based-Explainable-NLP-System-for-Detecting-Paraphrased-Plagiarism
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**The DeBERTa and fine-tuned SBERT weights are not in this repository.** Train them with the
commands below (a GPU with 16 GB is enough; DeBERTa took about two hours per seed on Kaggle).

```bash
pip install datasets accelerate
python experiments/reproducibility/01_rebuild_splits.py

# decision model (repeat with --seed 100 and --seed 2026 for the reported mean)
python experiments/kaggle/deplag_phase1.py cross --model microsoft/deberta-v3-base \
    --sampling natural --lr 2e-5 --per_device_batch_size 8 --grad_accum 4 --seed 42

# SBERT used for the similarity display and the sub-type label
python experiments/kaggle/deplag_phase1.py bi --sampling natural --seed 42
```

Then point the app at the two `best_model` folders and start it:

```bash
export DEPLAG_CE_DIR=outputs/phase1/cross_deberta-v3-base_L512_natural/seed42/best_model
export DEPLAG_SBERT_DIR=outputs/phase1/bi_minilm-l6-v2_L256_online_contrastive_natural/seed42/best_model
python server.py                   # then open http://localhost:5000
```

`python app.py` runs a short command-line demo. `tests/test_app_smoke.py` lists the paths its
checks need.

## Reproducing the results

| Script | What it produces |
|---|---|
| `experiments/reproducibility/01_rebuild_splits.py` | The 120k / 10k / 10k splits (data seed 42) |
| `experiments/kaggle/deplag_phase1.py` | Training, per-seed metrics and test predictions; `aggregate` gives mean ± std |
| `experiments/kaggle/deplag_phase2.py` | `ablation`: component ablation, text length, calibration; `external`: zero-shot evaluation on six external corpora |
| `experiments/reproducibility/00_webis_sample.py` | The Webis-CPC-11 sample used by the explanation experiments |
| `experiments/reproducibility/17_deberta_xai.py` | Deletion test and counterfactual search |
| `experiments/kaggle/make_kernel*.py` | Package the runs above as Kaggle notebooks (change the account name in the metadata to your own) |

Released outputs are in `experiments/kaggle/results/`: `deplag_phase1/` (training runs),
`deplag_phase2/` (ablation and external corpora) and `deplag_xai/` (`mask/` holds the deletion
test, `delete/` the counterfactual search). External corpora must be downloaded from their
authors; their texts are not redistributed here.

## Repository layout

| Path | Purpose |
|---|---|
| `app.py` | Cross-encoder inference, SBERT similarity, sub-type heuristic |
| `server.py`, `templates/`, `static/` | Flask app and UI (`/predict`) |
| `explainability/cross_encoder_xai.py` | Integrated Gradients and counterfactual search on the cross-encoder |
| `nlp/preprocess.py` | Text normalisation |
| `experiments/kaggle/` | Training and evaluation pipeline, and its results |
| `experiments/reproducibility/` | Split and sample builders, explanation experiments |
| `tests/` | Smoke and consistency tests for the app |

Everything else is earlier work kept for reference and is not used by the current system:
the weights and reports in `models/` and `evaluation/`, scripts `02`-`15` in
`experiments/reproducibility/` with their `results/`, `train_*.py`, the root notebooks and
`archive/legacy/`.

## Intended use

DePlag is a writing aid for learning attribution, not a punitive tool. A flag needs human
review. False positives are possible (shared topic or boilerplate phrasing), and the system has
not been evaluated in a real classroom.
