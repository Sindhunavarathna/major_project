"""Unit tests for Task 3: Post-processing, Beam Search, Lexicon Correction, and LangID Fusion."""

import numpy as np
import pytest

from src.postprocess.beam_search import CharNGramLM, ctc_beam_search_decode
from src.postprocess.langid_fusion import FusedLanguageID, LanguageIDFuser
from src.postprocess.lexicon_correction import LexiconCorrector, grapheme_levenshtein
from src.postprocess.line_cleanup import (
    clean_text_whitespace_and_punct,
    format_arabic_rtl_line,
    process_lines_with_confidence,
)
from src.recognizer.charsets import build_german_charset


def test_char_ngram_lm_and_beam_search():
    """Verify character n-gram scoring and CTC beam search decoding."""
    lm = CharNGramLM(n=3)
    corpus = ["Hallo Welt", "Handschrift und Wissen", "Wahrheit"]
    lm.train_on_corpus(corpus)

    score_valid = lm.score_text("Wissen")
    score_invalid = lm.score_text("Xqzjk9")
    assert score_valid > score_invalid

    # Test beam search on a synthetic probability matrix
    charset = build_german_charset()
    # Emitting 'H', 'a', 'l', 'l', 'o'
    word = "Hallo"
    indices = [charset.char_to_idx[c] for c in word]
    T = len(indices) * 2
    probs = np.full((T, len(charset)), 0.001)
    for i, idx in enumerate(indices):
        probs[i * 2, idx] = 0.90
        probs[i * 2 + 1, charset.BLANK_INDEX] = 0.90

    # Normalize rows
    probs = probs / probs.sum(axis=1, keepdims=True)
    decoded, conf = ctc_beam_search_decode(probs, charset, beam_width=5, lm=lm)
    assert decoded == "Hallo"
    assert conf > 0.20


def test_lexicon_correction_indic_and_german():
    """Verify script-aware lexicon correction respecting threshold."""
    # Kannada corrector
    corrector_kn = LexiconCorrector(language="kannada")
    # 'ಕನ್ನಡ' with a single typo 'ಕನ್ನದ' (d -> da)
    corrected_kn, was_changed = corrector_kn.correct_word("ಕನ್ನದ", max_distance=1)
    assert corrected_kn == "ಕನ್ನಡ"
    assert was_changed is True

    # Unknown word beyond threshold is left alone
    unknown = "ಯಾವುದೋಅಪರಿಚಿತಪದ"
    res_kn, changed = corrector_kn.correct_word(unknown, max_distance=1)
    assert res_kn == unknown
    assert changed is False

    # German corrector
    corrector_de = LexiconCorrector(language="german")
    corrected_de, changed_de = corrector_de.correct_word("Handsshrift", max_distance=2)
    assert corrected_de == "Handschrift"
    assert changed_de is True


def test_line_cleanup_and_rtl_formatting():
    """Verify line cleaning, whitespace reduction, and Arabic RTL RLM insertion."""
    dirty_text = "  Alte    Handschrift..  bewahren   Wissen,,   "
    cleaned = clean_text_whitespace_and_punct(dirty_text)
    assert cleaned == "Alte Handschrift. bewahren Wissen,"

    arabic_line = "المخطوطات القديمة"
    rtl_line = format_arabic_rtl_line(arabic_line)
    assert rtl_line.startswith("\u200F")

    # Test confidence gating
    sample_lines = [
        {"line_num": 1, "text": "Alte Handschriften", "confidence": 0.85},
        {"line_num": 2, "text": "xyz noisy line", "confidence": 0.15},
    ]
    agg_text, evaluated, uncertain_count = process_lines_with_confidence(sample_lines, threshold=0.35, language="german")
    assert uncertain_count == 1
    assert "[uncertain]" in evaluated[1]["text"]
    assert "[uncertain]" not in evaluated[0]["text"]


def test_language_id_fusion():
    """Verify multi-modal fusion of visual script, text unicode blocks, and dialect notes."""
    fuser = LanguageIDFuser()

    # 1. German Latin fusion
    german_text = "Die alte Handschrift enthält wertvolles Wissen."
    res_de = fuser.fuse(visual_script="Latin", visual_confidence=0.75, recognized_text=german_text)
    assert res_de.language == "German"
    assert res_de.script == "Latin"
    assert res_de.confidence > 0.60

    # 2. Arabic script with Urdu markers
    urdu_text = "یہ ایک پرانی کتاب ہے اور بہت اہم ہے"
    res_ar = fuser.fuse(visual_script="Arabic", visual_confidence=0.80, recognized_text=urdu_text)
    assert "Urdu" in (res_ar.dialect_note or "") or "Urdu" in res_ar.language
    assert res_ar.script == "Arabic"

    # 3. Kannada Indic fusion
    kannada_text = "ಪ್ರಾಚೀನ ಹಸ್ತಪ್ರತಿಗಳು ಭಾರತದ ಇತಿಹಾಸವನ್ನು ತಿಳಿಸುತ್ತವೆ."
    res_kn = fuser.fuse(visual_script="Kannada", visual_confidence=0.85, recognized_text=kannada_text)
    assert res_kn.language == "Kannada"
    assert res_kn.script == "Kannada"


def test_indic_skeleton_and_split_word_recovery():
    """Verify Indic consonant-skeleton matching recovers vowel-dropped OCR words while keeping inflections intact."""
    corr = LexiconCorrector(language="kannada")
    noisy = "೧ಂದು\nಥವಮನ\nಯಂಬ\nಚಿನ ಗಿದಿ"
    fixed, n_corr = corr.correct_text(noisy, max_distance=1)
    assert fixed == "ಇಂದು\nಹವಾಮಾನ\nತುಂಬಾ\nಚೆನ್ನಾಗಿದೆ"
    assert n_corr == 4

    # Inflected forms of valid lexicon stems must stay preserved
    inflected, n_inf = corr.correct_word("ಭಾರತದ", max_distance=1)
    assert inflected == "ಭಾರತದ"
    assert n_inf is False

