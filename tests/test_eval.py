"""Unit tests for Evaluation module (src/eval/)."""

import numpy as np
import pytest

from src.eval.metrics import (
    compute_char_levenshtein,
    compute_word_levenshtein,
    compute_cer,
    compute_wer,
    compute_confusion_matrix,
    format_confusion_matrix_markdown,
    format_ablation_markdown,
)
from src.eval.evaluate import evaluate_language_identification, run_ablation_study, run_full_evaluation
from src.data.loader import TextSample


def test_levenshtein_distance():
    assert compute_char_levenshtein("kitten", "sitting") == 3
    assert compute_char_levenshtein("", "test") == 4
    assert compute_char_levenshtein("equal", "equal") == 0


def test_word_levenshtein_distance():
    w1 = ["hello", "world"]
    w2 = ["hello", "brave", "new", "world"]
    assert compute_word_levenshtein(w1, w2) == 2


def test_cer_and_wer_metrics():
    preds = ["guten morgan welt", "hello world"]
    refs = ["guten morgen welt", "hello world"]
    cer = compute_cer(preds, refs)
    wer = compute_wer(preds, refs)

    assert 0.0 < cer < 0.10
    assert 0.0 < wer < 0.30


def test_confusion_matrix():
    y_true = ["kannada", "tamil", "kannada", "german", "arabic"]
    y_pred = ["kannada", "telugu", "kannada", "german", "arabic"]
    labels = ["kannada", "tamil", "telugu", "german", "arabic"]

    matrix = compute_confusion_matrix(y_true, y_pred, labels)
    assert matrix["kannada"]["kannada"] == 2
    assert matrix["tamil"]["telugu"] == 1
    assert matrix["german"]["german"] == 1

    md = format_confusion_matrix_markdown(matrix, labels)
    assert "| True \\ Pred |" in md
    assert "**kannada**" in md


def test_format_ablation_markdown():
    records = [
        {"configuration": "Raw CTC", "cer": 0.25, "wer": 0.40, "runtime_ms": 32.5},
        {"configuration": "+ Lexicon", "cer": 0.18, "wer": 0.28, "runtime_ms": 35.1},
    ]
    md = format_ablation_markdown(records)
    assert "Raw CTC" in md
    assert "0.2500" in md
    assert "35.1 ms" in md


def test_run_full_evaluation_execution(tmp_path):
    report = run_full_evaluation(real_test_dir="data/real_test", output_dir=str(tmp_path))
    assert "language_identification" in report
    assert "per_language_ocr" in report
    assert "ablation_study" in report
    assert (tmp_path / "evaluation_report.md").exists()
    assert (tmp_path / "evaluation_metrics.json").exists()
