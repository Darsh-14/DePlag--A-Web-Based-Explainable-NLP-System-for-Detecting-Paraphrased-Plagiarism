"""Regenerate deplag_phase1_kaggle.ipynb from deplag_phase1.py (single source of truth)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "deplag_phase1.py"), encoding="utf-8").read()
P = "/kaggle/working/deplag_phase1.py"


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


cells = [
    md("# DePlag Phase 1 - Kaggle driver\n\nGenerated from `experiments/kaggle/deplag_phase1.py` by `experiments/kaggle/build_notebook.py`; edit the .py, not this notebook.\n\n"
       "**Setup:** GPU T4/P100, Internet ON, attach the dataset holding `train_pairs.csv`, `val_pairs.csv`, `test_pairs.csv` (from `experiments/reproducibility/data`; content hashes are checked).\n\n"
       "Run cells 1-2, then **one** training cell per session. Each run writes to `/kaggle/working/deplag_phase1/<family>/seed<N>/`. Finished runs are skipped; an interrupted run resumes from its last epoch checkpoint (pass `--import_from /kaggle/input/<saved-output>/...` in a new session)."),
    code("!pip install -q -U transformers datasets accelerate sentence-transformers sentencepiece scikit-learn\n!nvidia-smi"),
    code("%%writefile " + P + "\n" + src),
    md("## Primary: RoBERTa-base cross-encoder, 512 tokens, natural sampling"),
    code(f"!python {P} cross --model roberta-base --seed 42 --lr 2e-5 --sampling natural"),
    code(f"!python {P} cross --model roberta-base --seed 100 --lr 2e-5 --sampling natural"),
    code(f"!python {P} cross --model roberta-base --seed 2026 --lr 2e-5 --sampling natural"),
    code(f"!python {P} aggregate --family cross_roberta-base_L512_natural"),
    md("## Sampling ablation (temperature T=2, seed 42)"),
    code(f"!python {P} cross --model roberta-base --seed 42 --sampling temperature --temperature 2 --lr 2e-5"),
    md("## Modern baseline: DeBERTa-v3-base, same split"),
    code(f"!python {P} cross --model microsoft/deberta-v3-base --seed 42 --lr 2e-5 --sampling natural --per_device_batch_size 8 --grad_accum 4"),
    md("## SBERT bi-encoder baseline (all-MiniLM-L6-v2), same split and sampler"),
    code(f"!python {P} bi --seed 42 --sampling natural"),
    code(f"!python {P} bi --seed 100 --sampling natural"),
    code(f"!python {P} bi --seed 2026 --sampling natural"),
    code(f"!python {P} aggregate --family bi_minilm-l6-v2_L256_online_contrastive_natural"),
    md("## Package outputs for download (models excluded)"),
    code("!cd /kaggle/working && zip -qr phase1_results.zip deplag_phase1 -x '*/best_model/*' '*/checkpoint-*/*' && ls -lh phase1_results.zip"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(HERE, "deplag_phase1_kaggle.ipynb"), "w", encoding="utf-8"), indent=1)
print("wrote deplag_phase1_kaggle.ipynb,", len(cells), "cells")
