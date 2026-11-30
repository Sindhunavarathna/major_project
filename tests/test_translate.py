"""Unit tests for Translation module (src/translate/)."""

import pytest
from src.translate.masking import EntityMasker
from src.translate.chrf import compute_chrf
from src.translate.engine import (
    ManuscriptTranslator,
    SentenceTranslation,
    TranslationDocumentReport,
    NLLB_CODES,
)


def test_entity_masker_dates_and_numbers():
    masker = EntityMasker()
    sample = "In 15.08.1947, 500 scholars met in Rome."
    masked, rep_map = masker.mask(sample)
    assert "__DATE_" in masked
    assert "__NUM_" in masked
    assert "15.08.1947" in rep_map.values()
    assert "500" in rep_map.values()

    # Restoration
    restored = masker.unmask(masked, rep_map)
    assert restored == sample


def test_entity_masker_anno_domini():
    masker = EntityMasker()
    sample = "Written in Anno Domini 1450 by monks."
    masked, rep_map = masker.mask(sample)
    assert "__DATE_" in masked
    restored = masker.unmask(masked, rep_map)
    assert restored == sample


def test_compute_chrf_identical():
    text = "Guten Morgen Welt"
    score = compute_chrf(hypothesis=text, reference=text)
    assert score == pytest.approx(1.0, 0.01)


def test_compute_chrf_divergent():
    hyp = "Totally different phrase altogether"
    ref = "Guten Morgen Welt und alles Gute"
    score = compute_chrf(hypothesis=hyp, reference=ref)
    assert score < 0.25


def test_manuscript_translator_with_mock_backend():
    def mock_backend(text: str, src_lang: str, tgt_lang: str) -> str:
        if src_lang == "german" and tgt_lang == "english":
            # MT model preserves entity tags
            return text.replace("Dies ist ein altes deutsches Manuskript in", "This is an ancient German manuscript in")
        elif src_lang == "english" and tgt_lang == "german":
            return text.replace("This is an ancient German manuscript in", "Dies ist ein altes deutsches Manuskript in")
        return text

    translator = ManuscriptTranslator(custom_backend=mock_backend)
    report = translator.translate_document(
        text="Dies ist ein altes deutsches Manuskript in 15.08.1947.",
        source_language="german",
        drift_check=True,
    )

    assert isinstance(report, TranslationDocumentReport)
    assert report.source_language == "german"
    assert report.nllb_src_code == "deu_Latn"
    assert len(report.sentences) >= 1
    assert "15.08.1947" in report.full_english_text


def test_manuscript_translator_meaning_drift_detection():
    # Simulate a translation backend that drifts drastically on back-translation
    def bad_backend(text: str, src_lang: str, tgt_lang: str) -> str:
        if tgt_lang == "english":
            return "Translated into something weird"
        else:
            return "Unrelated gibberish back translation"

    translator = ManuscriptTranslator(custom_backend=bad_backend)
    report = translator.translate_document(
        text="ಇದು ಒಂದು ಪ್ರಾಚೀನ ತಾಳೆಗರಿಯ ಹಸ್ತಪ್ರತಿಯಾಗಿದೆ.",
        source_language="kannada",
        drift_check=True,
        drift_threshold=0.50,
    )

    assert report.drift_flagged_count >= 1
    assert report.sentences[0].has_drift_warning is True
    assert "[potential meaning drift" in report.sentences[0].warning_notice
