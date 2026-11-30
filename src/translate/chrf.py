"""Character n-gram F-score (chrF) metric for translation meaning-drift verification.

Implements Popović (2015) chrF metric comparing source text against back-translation:
chrF = (1 + beta^2) * (chrP * chrR) / (beta^2 * chrP + chrR)
"""

from collections import Counter
from typing import Dict, List, Tuple


def extract_char_ngrams(text: str, n: int) -> Counter:
    """Extract character n-grams from string (ignoring whitespace differences)."""
    clean_text = "".join(text.split())
    if len(clean_text) < n:
        return Counter()
    return Counter(clean_text[i : i + n] for i in range(len(clean_text) - n + 1))


def compute_chrf(
    hypothesis: str,
    reference: str,
    max_order: int = 6,
    beta: float = 2.0,
) -> float:
    """Compute character n-gram F-score between hypothesis and reference.

    Args:
        hypothesis: Back-translated sentence.
        reference: Original recognized source sentence.
        max_order: Maximum character n-gram order (default 6).
        beta: Weight of recall relative to precision (default 2.0).
    Returns:
        chrF score between 0.0 and 1.0.
    """
    if not hypothesis or not reference:
        return 0.0
    if hypothesis == reference:
        return 1.0

    precisions: List[float] = []
    recalls: List[float] = []

    for n in range(1, max_order + 1):
        hyp_ngrams = extract_char_ngrams(hypothesis, n)
        ref_ngrams = extract_char_ngrams(reference, n)

        total_hyp = sum(hyp_ngrams.values())
        total_ref = sum(ref_ngrams.values())

        if total_hyp == 0 or total_ref == 0:
            continue

        # Overlapping n-grams
        overlap = sum((hyp_ngrams & ref_ngrams).values())

        p_n = overlap / float(total_hyp) if total_hyp > 0 else 0.0
        r_n = overlap / float(total_ref) if total_ref > 0 else 0.0
        precisions.append(p_n)
        recalls.append(r_n)

    if not precisions or not recalls:
        return 0.0

    avg_p = sum(precisions) / float(len(precisions))
    avg_r = sum(recalls) / float(len(recalls))

    if avg_p + avg_r == 0:
        return 0.0

    beta_sq = beta ** 2
    f_score = (1.0 + beta_sq) * (avg_p * avg_r) / (beta_sq * avg_p + avg_r)
    return round(float(f_score), 4)
