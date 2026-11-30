"""Lexicon-based error correction with script-aware grapheme clustering.

Features:
- Word-frequency lexicons for Kannada, Tamil, Telugu, German, and Arabic.
- Indic conjunct/virama-aware edit distance (treats Consonant + Halant + Consonant as atomic cluster).
- Arabic diacritic and normalization handling.
- Threshold gating: keeps original transcription if no candidate within distance threshold.
"""

import re
from typing import Dict, List, Optional, Set, Tuple
import unicodedata

from src.data.generator import CORPORA

# Virama (Halant) code points
INDIC_VIRAMAS = {
    "kannada": "\u0CCD",
    "tamil": "\u0BCD",
    "telugu": "\u0C4D",
}

# Arabic Tashkeel diacritics regex
ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")


def split_indic_graphemes(text: str, virama_char: str) -> List[str]:
    """Split Indic text into phonological grapheme clusters (preserving virama conjuncts)."""
    clusters: List[str] = []
    curr = ""
    for ch in text:
        if ch == virama_char:
            curr += ch
        elif curr and curr.endswith(virama_char):
            curr += ch
        else:
            if curr:
                clusters.append(curr)
            curr = ch
    if curr:
        clusters.append(curr)
    return clusters


def grapheme_levenshtein(s1: str, s2: str, language: str) -> int:
    """Compute Levenshtein distance on grapheme clusters for Indic, or chars for other scripts."""
    lang = language.lower()
    if lang in INDIC_VIRAMAS:
        virama = INDIC_VIRAMAS[lang]
        tokens1 = split_indic_graphemes(s1, virama)
        tokens2 = split_indic_graphemes(s2, virama)
    elif lang == "arabic":
        # Strip diacritics before computing distance
        t1 = ARABIC_DIACRITICS_RE.sub("", s1)
        t2 = ARABIC_DIACRITICS_RE.sub("", s2)
        tokens1 = list(t1)
        tokens2 = list(t2)
    else:
        tokens1 = list(s1)
        tokens2 = list(s2)

    # Standard dynamic programming
    if len(tokens1) < len(tokens2):
        return grapheme_levenshtein(s2, s1, language)
    if len(tokens2) == 0:
        return len(tokens1)

    previous_row = range(len(tokens2) + 1)
    for i, c1 in enumerate(tokens1):
        current_row = [i + 1]
        for j, c2 in enumerate(tokens2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


class LexiconCorrector:
    """Corrects OCR output words using script-aware lexicon lookups."""

    def __init__(self, language: str, custom_words: Optional[List[str]] = None):
        self.language = language.lower()
        self.lexicon: Set[str] = set()

        # Load default authentic corpus
        default_words = CORPORA.get(self.language, [])
        for w in default_words:
            self.lexicon.add(unicodedata.normalize("NFC", w.strip()))

        if custom_words:
            for w in custom_words:
                self.lexicon.add(unicodedata.normalize("NFC", w.strip()))

    def add_words(self, words: List[str]) -> None:
        for w in words:
            self.lexicon.add(unicodedata.normalize("NFC", w.strip()))

    def correct_word(self, word: str, max_distance: int = 2) -> Tuple[str, bool]:
        """Find closest lexicon word within max_distance; returns (word, was_corrected)."""
        norm_word = unicodedata.normalize("NFC", word.strip())
        if not norm_word or norm_word in self.lexicon:
            return norm_word, False

        # Short words should have stricter distance
        allowed_dist = 1 if len(norm_word) <= 4 else max_distance

        best_match = norm_word
        min_dist = allowed_dist + 1

        for candidate in self.lexicon:
            # Length difference heuristic filter
            if abs(len(candidate) - len(norm_word)) > allowed_dist:
                continue

            dist = grapheme_levenshtein(norm_word, candidate, self.language)
            if dist < min_dist:
                min_dist = dist
                best_match = candidate
                if min_dist == 1:
                    break

        if min_dist <= allowed_dist:
            return best_match, True
        return norm_word, False

    def correct_text(self, text: str, max_distance: int = 2) -> Tuple[str, int]:
        """Correct all words in text string, returning (corrected_text, num_corrections)."""
        lines = text.split("\n")
        corrected_lines = []
        total_corrections = 0

        for line in lines:
            words = line.split()
            c_words = []
            for w in words:
                c_w, changed = self.correct_word(w, max_distance=max_distance)
                c_words.append(c_w)
                if changed:
                    total_corrections += 1
            corrected_lines.append(" ".join(c_words))

        return "\n".join(corrected_lines), total_corrections
