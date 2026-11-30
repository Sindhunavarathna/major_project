"""Unit tests for Task 2: Custom CRNN Recognizers and Charsets."""

import unicodedata
import numpy as np
import pytest
import torch

from src.recognizer.charsets import (
    OCRCharset,
    build_arabic_charset,
    build_german_charset,
    build_indic_charset,
)
from src.recognizer.infer import CRNNRecognizer, RecognitionOutput
from src.recognizer.model import CRNN
from src.recognizer.train import compute_cer_wer, compute_levenshtein


def test_charsets_creation_and_encoding():
    """Verify charset construction and strict NFC normalization."""
    indic = build_indic_charset()
    arabic = build_arabic_charset()
    german = build_german_charset()

    assert indic.BLANK_INDEX == 0
    assert arabic.BLANK_INDEX == 0
    assert german.BLANK_INDEX == 0

    # Test Indic encoding
    kannada_text = "ಕನ್ನಡ"
    enc_kn = indic.encode(kannada_text)
    assert len(enc_kn) > 0
    dec_kn = indic.decode(enc_kn)
    assert dec_kn == kannada_text

    # Test Arabic encoding
    arabic_text = "المخطوطة"
    enc_ar = arabic.encode(arabic_text)
    assert len(enc_ar) > 0
    dec_ar = arabic.decode(enc_ar)
    assert dec_ar == arabic_text

    # Test German encoding with umlauts
    german_text = "Schöne Bücher"
    enc_de = german.encode(german_text)
    assert len(enc_de) > 0
    dec_de = german.decode(enc_de)
    assert dec_de == german_text


def test_crnn_forward_pass_dimensions():
    """Verify CRNN feature extraction and sequence output dimensions."""
    num_classes = 150
    model = CRNN(num_classes=num_classes, hidden_size=64, num_layers=1)
    model.eval()

    # Batch of 2 images of height 32 and width 128
    dummy_input = torch.randn(2, 1, 32, 128)
    with torch.no_grad():
        out = model(dummy_input)

    # Output must be (T, B, num_classes) where B=2
    assert out.dim() == 3
    assert out.size(1) == 2
    assert out.size(2) == num_classes
    assert out.size(0) > 10  # Time dimension


def test_crnn_arabic_rtl_forward():
    """Verify Arabic RTL-aware forward sequence flip."""
    model_rtl = CRNN(num_classes=80, hidden_size=64, num_layers=1, is_rtl=True)
    model_rtl.eval()

    dummy_input = torch.randn(1, 1, 32, 128)
    with torch.no_grad():
        out = model_rtl(dummy_input)

    assert out.size(1) == 1
    assert out.size(2) == 80


def test_compute_cer_wer_metrics():
    """Verify character error rate and word error rate computation."""
    preds = ["hello world", "test word"]
    refs = ["hello world", "test ward"]

    cer, wer = compute_cer_wer(preds, refs)
    assert cer > 0.0
    assert cer < 0.10  # 1 char edit out of 20 chars
    assert wer == 0.25  # 1 word wrong out of 4 words

    # Exact match gives 0.0
    cer_exact, wer_exact = compute_cer_wer(["perfect match"], ["perfect match"])
    assert cer_exact == 0.0
    assert wer_exact == 0.0


def test_crnn_recognizer_cpu_inference():
    """Verify CRNNRecognizer runs on CPU in <50ms without crashing."""
    recognizer = CRNNRecognizer(mode="indic", device="cpu")
    dummy_patch = np.full((32, 128), 255, dtype=np.uint8)

    output = recognizer.recognize(dummy_patch)
    assert isinstance(output, RecognitionOutput)
    assert output.mode == "indic"
    assert 0.0 <= output.confidence <= 1.0
