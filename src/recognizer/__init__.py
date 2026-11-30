"""Custom handwriting recognizer models, training pipeline, and inference engines."""

from src.recognizer.charsets import (
    OCRCharset,
    build_arabic_charset,
    build_german_charset,
    build_indic_charset,
)
from src.recognizer.model import CRNN
from src.recognizer.infer import CRNNRecognizer, RecognitionOutput
from src.recognizer.train import compute_cer_wer, compute_levenshtein, train_recognizer
from src.recognizer.baseline import BaselineEvaluator

__all__ = [
    "OCRCharset",
    "build_arabic_charset",
    "build_german_charset",
    "build_indic_charset",
    "CRNN",
    "CRNNRecognizer",
    "RecognitionOutput",
    "compute_cer_wer",
    "compute_levenshtein",
    "train_recognizer",
    "BaselineEvaluator",
]
