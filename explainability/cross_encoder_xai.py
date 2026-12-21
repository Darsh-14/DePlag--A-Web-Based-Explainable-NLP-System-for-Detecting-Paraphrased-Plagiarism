"""
cross_encoder_xai.py
====================
Word-level explanations computed directly on the DePlag decision model (the cross-encoder), using the
same mechanics as the offline experiments (experiments/reproducibility/17_deberta_xai.py, ERASURE=delete):

  * Erasure deletes a suspicious-text word. P_theta = softmax(logits)[1] of the cross-encoder on
    (source, suspicious). Deletion flipped fewer verdicts than '[MASK]' when random words were erased.
  * Attribution heat-map: Integrated Gradients of P_theta w.r.t. the suspicious-text token embeddings, with the
    mask-token embedding as baseline, summed per whitespace word. It is not used by the search.
  * Counterfactual search over content words (cap K words), switching rule:
        <= BEST_FIRST_MAX candidates remain  -> best-first: score every remaining candidate, erase the best
        otherwise                            -> random shortlist-and-verify: draw r = ceil(sqrt(n)) candidates at
                                                random (seeded by the text and step, so the same input always gives
                                                the same result), score each with one forward pass, erase the best
    Offline, the two rules were benchmarked separately, not this combination of them.
    The search stops when P_theta < tau (converged) or K words are erased; a converged set is then pruned
    of words whose removal keeps P_theta < tau.
Words beyond the model's max_length (after truncation) are not candidates, as offline.
"""
import bisect
import math
import re
import zlib

import numpy as np
import torch

BEST_FIRST_MAX = 10   # switch point between best-first and shortlist-and-verify
SHORTLIST_SEED = 42   # seed of the random shortlist, as offline
DISPLAY_IG_STEPS = 16 # IG steps for the attribution heat-map
IG_BATCH = 4          # IG steps per backward pass; limits memory only, the steps are the same
K_MAX = 10            # maximum words erased in a counterfactual

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "been", "being",
    "but", "by", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "hers", "him", "his", "i", "if", "in", "into", "is",
    "it", "its", "itself", "me", "might", "my", "no", "not", "of", "on", "or",
    "our", "ours", "she", "should", "since", "so", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "to", "too", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "why", "will", "with", "would",
    "you", "your", "yours",
}


def _canonical_word(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", word.lower())


def _content(word: str) -> bool:
    k = _canonical_word(word)
    return bool(k) and k not in STOPWORDS and len(k) > 2 and k not in ("erased", "mask")


class _Pair:
    """One (source, suspicious) pair; caches the probability of every erased variant scored."""

    def __init__(self, xai, a: str, b: str):
        self.x, self.a, self.words = xai, a, b.split()
        self.cache, self.forward_passes = {}, 0
        starts, pos = [], 0
        for w in self.words:
            starts.append(pos)
            pos += len(w) + 1
        self.starts = starts
        enc = xai.tok(a, " ".join(self.words), truncation=True, max_length=xai.max_length, return_offsets_mapping=True)
        self.visible = sorted(set(self._word_index(enc.sequence_ids(), enc["offset_mapping"]).values()))

    def _word_index(self, seq, offs):
        """token position -> whitespace-word index, for suspicious-text tokens. Uses the token's last character,
        which lies inside its word for both byte-level BPE (RoBERTa) and SentencePiece (DeBERTa) offsets."""
        out = {}
        for i, s in enumerate(seq):
            if s == 1 and offs[i][1] > offs[i][0]:
                out[i] = bisect.bisect_right(self.starts, offs[i][1] - 1) - 1
        return out

    def text(self, S) -> str:
        return " ".join(w for i, w in enumerate(self.words) if i not in S)

    def random_shortlist(self, rest: list[int], step: int) -> list[int]:
        """ceil(sqrt(n)) of the remaining candidates, drawn as in 17_deberta_xai.py (rank_random)."""
        rng = np.random.default_rng(zlib.crc32(" ".join(self.words).encode()) + SHORTLIST_SEED + 1000 * step)
        return [rest[j] for j in rng.permutation(len(rest))][:max(1, math.ceil(math.sqrt(len(rest))))]

    def p(self, sets) -> np.ndarray:
        texts = [self.text(S) for S in sets]
        new = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if new:
            for t, v in zip(new, self.x.prob(self.a, new)):
                self.cache[t] = float(v)
            self.forward_passes += len(new)
        return np.array([self.cache[t] for t in texts])

    def ig(self, steps: int) -> np.ndarray:
        x_ = self.x
        enc = x_.tok(self.a, self.text(frozenset()), truncation=True, max_length=x_.max_length, return_offsets_mapping=True,
                     return_tensors="pt")
        seq = enc.sequence_ids(0)
        offs = enc.pop("offset_mapping")[0].tolist()
        enc = enc.to(x_.device)
        bm = torch.tensor([s == 1 for s in seq], device=x_.device)
        with torch.no_grad():
            emb = x_.emb(enc["input_ids"])
            base = emb.clone()
            base[0, bm] = x_.emb(torch.tensor([x_.tok.mask_token_id], device=x_.device))[0]
        extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        g = torch.zeros_like(emb[0])
        al = (torch.arange(1, steps + 1, device=x_.device, dtype=emb.dtype) / steps).view(-1, 1, 1)
        for i in range(0, steps, IG_BATCH):
            z = (base + al[i:i + IG_BATCH] * (emb - base)).detach().requires_grad_(True)
            n = len(z)
            out = x_.model(inputs_embeds=z, attention_mask=enc["attention_mask"].expand(n, -1),
                           **{k: v.expand(n, -1) for k, v in extra.items()})
            torch.softmax(out.logits.float(), -1)[:, 1].sum().backward()
            g += z.grad.sum(0)
        attr = ((emb[0] - base[0]) * g / steps).sum(-1).detach().cpu().numpy()
        sc = np.zeros(len(self.words))
        for t, w in self._word_index(seq, offs).items():
            sc[w] += attr[t]
        return sc


class CrossEncoderExplainer:
    def __init__(self, model, tokenizer, threshold: float, max_length: int = 512, device=None):
        self.model, self.tok, self.tau, self.max_length = model, tokenizer, float(threshold), max_length
        self.device = device or next(model.parameters()).device
        self.emb = model.get_input_embeddings()
        model.requires_grad_(False)   # inference only: IG needs input gradients, not weight gradients
        if tokenizer.mask_token is None:
            raise ValueError("tokenizer has no mask token; the IG baseline needs one")

    @torch.no_grad()
    def prob(self, a: str, texts: list[str], bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), bs):
            chunk = texts[i:i + bs]
            enc = self.tok([a] * len(chunk), chunk, truncation=True, max_length=self.max_length, padding=True,
                           return_tensors="pt").to(self.device)
            out.append(torch.softmax(self.model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def attribution(self, a: str, b: str, steps: int = DISPLAY_IG_STEPS) -> list[dict]:
        """IG word scores for the suspicious text. 'raw' is the IG value (contribution to P_theta);
        'score' is the positive part scaled to [0, 1] for the heat-map."""
        P = _Pair(self, a, b)
        sc = P.ig(steps)
        top = max(float(sc.max()), 1e-12)
        return [{"word": w, "score": round(max(float(s), 0.0) / top, 3), "raw": round(float(s), 5)}
                for w, s in zip(P.words, sc)]

    def counterfactual(self, a: str, b: str, k_max: int = K_MAX) -> dict:
        P = _Pair(self, a, b)
        cands = [i for i in P.visible if _content(P.words[i])]
        S, chosen, steps_log = set(), [], []
        p0 = float(P.p([frozenset()])[0])
        converged = False
        for _ in range(k_max + 1):
            if P.p([frozenset(S)])[0] < self.tau:
                converged = True
                break
            rest = [i for i in cands if i not in S]
            if len(chosen) == k_max or not rest:
                break
            if len(rest) <= BEST_FIRST_MAX:
                rule, short = "best-first", rest
            else:
                rule, short = "random-shortlist", P.random_shortlist(rest, len(chosen))
            ps = P.p([frozenset(S | {i}) for i in short])
            best = short[int(np.argmin(ps))]
            chosen.append(best)
            S.add(best)
            steps_log.append({"word": P.words[best], "rule": rule, "candidates": len(rest), "scored": len(short),
                              "p_after": round(float(ps.min()), 4)})
        if converged:  # prune words not needed to stay below tau
            kept = list(chosen)
            for i in chosen:
                c = [j for j in kept if j != i]
                if c and P.p([frozenset(c)])[0] < self.tau:
                    kept = c
            chosen = kept
        S_final = frozenset(chosen)
        return {
            "counterfactual_set": [P.words[i] for i in sorted(chosen)],
            "counterfactual_text": P.text(S_final),
            "counterfactual_tokens": [{"word": w, "erased": i in S_final} for i, w in enumerate(P.words)],
            "initial_probability": round(p0, 4),
            "final_probability": round(float(P.p([S_final])[0]), 4),
            "converged": converged,
            "threshold": self.tau,
            "erasure": "delete",
            "candidates": len(cands),
            "forward_passes": P.forward_passes,
            "steps": steps_log,
        }
