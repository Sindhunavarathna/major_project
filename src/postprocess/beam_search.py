"""CTC Beam Search Decoder with Character N-gram Language Model scoring.

Provides higher transcription accuracy over greedy decoding by exploring
the top-K prefix paths and integrating character transition likelihoods.
"""

from collections import defaultdict
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.recognizer.charsets import OCRCharset


class CharNGramLM:
    """Lightweight Character N-Gram Language Model."""

    def __init__(self, n: int = 3):
        self.n = n
        self.counts: Dict[str, int] = defaultdict(int)
        self.context_counts: Dict[str, int] = defaultdict(int)
        self.vocab: set = set()

    def train_on_corpus(self, texts: List[str]) -> None:
        """Accumulate n-gram counts from training text lines."""
        for text in texts:
            padded = "^" * (self.n - 1) + text + "$"
            for ch in padded:
                self.vocab.add(ch)
            for i in range(len(padded) - self.n + 1):
                ngram = padded[i : i + self.n]
                context = ngram[:-1]
                self.counts[ngram] += 1
                self.context_counts[context] += 1

    def score_ngram(self, ngram: str) -> float:
        """Compute Laplace smoothed log-probability of n-gram."""
        context = ngram[:-1]
        c_ngram = self.counts.get(ngram, 0)
        c_context = self.context_counts.get(context, 0)
        vocab_size = max(1, len(self.vocab))
        # Laplace add-1 smoothing
        prob = (c_ngram + 1.0) / (c_context + vocab_size)
        return math.log(prob)

    def score_text(self, text: str) -> float:
        """Compute cumulative character log-probability of string."""
        if not text:
            return -10.0
        padded = "^" * (self.n - 1) + text + "$"
        log_prob = 0.0
        for i in range(len(padded) - self.n + 1):
            ngram = padded[i : i + self.n]
            log_prob += self.score_ngram(ngram)
        return log_prob


def ctc_beam_search_decode(
    probs: np.ndarray,
    charset: OCRCharset,
    beam_width: int = 10,
    lm: Optional[CharNGramLM] = None,
    lm_weight: float = 0.3,
) -> Tuple[str, float]:
    """Perform CTC Beam Search Decoding.

    Args:
        probs: Array of shape (T, num_classes) containing probabilities.
        charset: OCRCharset instance.
        beam_width: Maximum number of hypotheses tracked per timestep.
        lm: Optional Character N-gram LM.
        lm_weight: Weight of LM score relative to acoustic score.
    Returns:
        (best_text, best_confidence)
    """
    T, C = probs.shape
    blank_idx = charset.BLANK_INDEX

    # Beams store: prefix -> (p_blank, p_non_blank)
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (1.0, 0.0)}

    for t in range(T):
        next_beams = defaultdict(lambda: (0.0, 0.0))
        p_t = probs[t]

        # Top candidates at step t to limit complexity
        top_indices = np.argsort(p_t)[::-1][:min(beam_width * 2, C)]

        for prefix, (p_b, p_nb) in beams.items():
            p_total = p_b + p_nb

            for c in top_indices:
                p_char = float(p_t[c])
                if p_char < 1e-6:
                    continue

                if c == blank_idx:
                    # Extending with blank
                    curr_b, curr_nb = next_beams[prefix]
                    next_beams[prefix] = (curr_b + p_total * p_char, curr_nb)
                else:
                    end_char = prefix[-1] if prefix else None
                    if c == end_char:
                        # Same character as previous non-blank:
                        # 1. Without blank between: stays same prefix, updates non-blank
                        curr_b, curr_nb = next_beams[prefix]
                        next_beams[prefix] = (curr_b, curr_nb + p_nb * p_char)
                        # 2. With blank between: extends prefix
                        new_prefix = prefix + (c,)
                        n_b, n_nb = next_beams[new_prefix]
                        next_beams[new_prefix] = (n_b, n_nb + p_b * p_char)
                    else:
                        new_prefix = prefix + (c,)
                        n_b, n_nb = next_beams[new_prefix]
                        next_beams[new_prefix] = (n_b, n_nb + p_total * p_char)

        # Prune beams to top-K
        def beam_score(item):
            pref, (pb, pnb) = item
            acoustic_prob = pb + pnb
            if lm and pref:
                decoded_str = "".join([charset.idx_to_char.get(i, "") for i in pref])
                lm_score = lm.score_text(decoded_str)
                return math.log(max(acoustic_prob, 1e-12)) + lm_weight * lm_score
            return math.log(max(acoustic_prob, 1e-12))

        sorted_beams = sorted(next_beams.items(), key=beam_score, reverse=True)
        beams = dict(sorted_beams[:beam_width])

    if not beams:
        return "", 0.0

    best_prefix, (best_pb, best_pnb) = max(beams.items(), key=lambda item: item[1][0] + item[1][1])
    decoded_chars = [charset.idx_to_char.get(i, "") for i in best_prefix if i != blank_idx]
    best_text = "".join(decoded_chars)
    confidence = min(1.0, max(0.0, best_pb + best_pnb))

    return best_text.strip(), round(confidence, 4)
