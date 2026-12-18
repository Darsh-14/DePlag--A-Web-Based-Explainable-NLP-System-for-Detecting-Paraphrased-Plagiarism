"""Smoke and consistency tests for the DePlag prototype (app.py + server.py + cross-encoder XAI).

Needs the Phase 1 DeBERTa-v3 seed-42 run (best_model/ + results.json + test_predictions.csv), the fine-tuned SBERT
best_model, and the split CSVs; paths come from DEPLAG_CE_DIR, DEPLAG_SBERT_DIR and DEPLAG_TEST_CSV.
The parity tests also need the offline delete-erasure run (DEPLAG_XAI_RUN: cf_runs.csv, short_pairs_deberta.csv,
webis_paragraphs_deberta.csv) and webis_fresh.csv (DEPLAG_WEBIS_CSV).
Run: python -m pytest -x -q -s tests/test_app_smoke.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app as deplag_app  # noqa: E402

deplag_app._load_models()


@pytest.fixture(scope="module")
def client():
    import server
    server.flask_app.config["TESTING"] = True
    return server.flask_app.test_client(), server


def test_weights_reproduce_saved_test_predictions():
    test = pd.read_csv(os.environ["DEPLAG_TEST_CSV"], keep_default_na=False)
    saved = pd.read_csv(os.path.join(os.path.dirname(deplag_app.CROSS_ENCODER_PATH), "test_predictions.csv"))
    assert len(test) == len(saved) == 10000
    assert (test.label.values == saved.label.values).all() and (test.source.values == saved.source.values).all()
    pairs = [(deplag_app.normalize(a), deplag_app.normalize(b)) for a, b in zip(test.text_a, test.text_b)]
    p = deplag_app._predict_batch(pairs)
    diff = np.abs(p - saved.proba.values)
    thr = deplag_app._threshold
    flips = int(((p >= thr) != (saved.proba.values >= thr)).sum())
    acc = float(((p >= thr).astype(int) == test.label.values).mean())
    print(f"\nREPRODUCE n={len(p)} max|dP|={diff.max():.2e} mean|dP|={diff.mean():.2e} decision_flips={flips} "
          f"accuracy={acc:.4f} saved_accuracy={float((saved.pred.values == saved.label.values).mean()):.4f}")
    # saved scores came from fp16 autocast on a T4; small numeric differences are expected, corrupted weights are not
    assert diff.max() < 0.02, "weights do not reproduce the Phase 1 test predictions"


EXAMPLES = [
    ("The committee approved the new budget after a long debate about funding for public schools.",
     "After lengthy discussion over money for state schools, the panel signed off on the fresh budget."),
    ("Climate change is accelerating due to greenhouse gas emissions from burning fossil fuels.",
     "Global warming is speeding up because burning coal, oil and gas releases greenhouse gases."),
    ("I love eating pizza on Friday nights.", "Quantum mechanics describes the behavior of subatomic particles."),
]


@pytest.mark.parametrize("a,b", EXAMPLES)
def test_predict_endpoint(client, a, b):
    c, server = client
    r = c.post("/predict", json={"text1": a, "text2": b})
    assert r.status_code == 200, r.get_data(as_text=True)
    d = r.get_json()
    print("\nRESPONSE", {k: d[k] for k in ("is_plagiarism", "confidence")}, d["explanation"]["plag_type"],
          "| pivots", d["counterfactual"]["pivot_words"], "| P", d["counterfactual"]["initial_probability"], "->",
          d["counterfactual"]["final_probability"], "| converged", d["counterfactual"]["converged"])
    assert 0 <= d["confidence"] <= 100
    if not d["is_plagiarism"]:
        assert d["attribution"] == [] and d["counterfactual"]["pivot_words"] == []
        return
    words = deplag_app.normalize(b).split()
    assert [x["word"] for x in d["attribution"]] == words
    assert all(0.0 <= x["score"] <= 1.0 for x in d["attribution"])
    cf = d["counterfactual"]
    assert cf["erasure"] == "delete"
    toks = cf["counterfactual_tokens"]
    assert [t["word"] for t in toks] == words
    assert [t["word"] for t in toks if t["erased"]] == cf["pivot_words"]
    assert " ".join(t["word"] for t in toks if not t["erased"]) == cf["counterfactual_text"]
    assert len(cf["pivot_words"]) <= 10
    p_check = float(server._xai.prob(deplag_app.normalize(a), [cf["counterfactual_text"]])[0])
    assert abs(p_check - cf["final_probability"]) < 1e-3
    if cf["converged"]:
        assert cf["final_probability"] < cf["threshold"]


def test_switching_rule(client):
    _, server = client
    a = ("Researchers at the university discovered that regular physical exercise significantly improves memory, "
         "concentration and overall cognitive performance in elderly adults living independently.")
    b = ("Scientists from the college found that frequent bodily workouts markedly boost recall, focus and general "
         "mental functioning among older people who live on their own without assistance.")
    out = server._xai.counterfactual(deplag_app.normalize(a), deplag_app.normalize(b))
    print("\nSWITCH steps", out["steps"], "| candidates", out["candidates"])
    assert out["candidates"] > 10 and out["steps"][0]["rule"] == "random-shortlist"
    assert server._xai.counterfactual(deplag_app.normalize(a), deplag_app.normalize(b)) == out, "not deterministic"
    for s in out["steps"]:
        if s["candidates"] <= 10:
            assert s["rule"] == "best-first" and s["scored"] == s["candidates"]
        else:
            assert s["rule"] == "random-shortlist" and s["scored"] == math.ceil(math.sqrt(s["candidates"]))


N_PARITY = 20


@pytest.mark.parametrize("setting,method,switch,k_max", [("long-word", "random shortlist", 0, 10),
                                                          ("short-word", "best-first", 10 ** 6, 6)])
def test_search_matches_offline_benchmark(client, monkeypatch, setting, method, switch, k_max):
    """With the switch forced to one rule, the prototype must give the offline run's result (17_deberta_xai.py)."""
    _, server = client
    import explainability.cross_encoder_xai as X
    monkeypatch.setattr(X, "BEST_FIRST_MAX", switch)
    run = os.environ["DEPLAG_XAI_RUN"]
    D = pd.read_csv(os.path.join(run, "cf_runs.csv"), keep_default_na=False)
    D = D[(D.setting == setting) & (D.method == method)].set_index("idx").head(N_PARITY)
    if setting == "long-word":
        ids = pd.read_csv(os.path.join(run, "webis_paragraphs_deberta.csv")).webis_id
        src = pd.read_csv(os.environ["DEPLAG_WEBIS_CSV"], keep_default_na=False).set_index("webis_id")
    else:
        ids = pd.read_csv(os.path.join(run, "short_pairs_deberta.csv")).test_row
        src = pd.read_csv(os.environ["DEPLAG_TEST_CSV"], keep_default_na=False)
    assert len(D) == N_PARITY
    bad = []
    for i, r in D.iterrows():
        row = src.loc[ids[i]]
        out = server._xai.counterfactual(row.text_a, row.text_b, k_max=k_max)
        got = (out["converged"], sorted(out["counterfactual_set"]), out["forward_passes"], out["candidates"])
        want = (str(r.converged) == "True", sorted(r.evidence.split(" | ")) if r.evidence else [], int(r.cost_total), int(r.n_units))
        if got != want:
            bad.append((i, got, want))
    print(f"\nPARITY {setting} / {method}: {len(D) - len(bad)} of {len(D)} identical", *bad, sep="\n")
    assert not bad


def test_long_pair_is_windowed():
    sent = "The quick development of renewable energy technology has changed how nations plan their power grids. "
    a, b = sent * 40, sent.replace("quick", "rapid") * 40
    _, n_chunks = deplag_app.score_pairs(deplag_app._model, deplag_app._tokenizer, [a], [b], deplag_app.MAX_LENGTH,
                                         device=deplag_app._device)
    r = deplag_app.detect_plagiarism(a, b)
    print(f"\nLONG chunks={int(n_chunks[0])} confidence={r['confidence']}")
    assert n_chunks[0] > 1 and 0.0 <= r["confidence"] <= 1.0
