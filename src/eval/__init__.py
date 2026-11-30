"""Evaluation package for manuscript OCR and translation pipeline."""

from src.eval.metrics import (
    compute_cer,
    compute_wer,
    compute_confusion_matrix,
    format_confusion_matrix_markdown,
    format_ablation_markdown,
)
from src.eval.evaluate import (
    evaluate_language_identification,
    evaluate_ocr_on_real_samples,
    run_ablation_study,
    run_full_evaluation,
)

__all__ = [
    "compute_cer",
    "compute_wer",
    "compute_confusion_matrix",
    "format_confusion_matrix_markdown",
    "format_ablation_markdown",
    "evaluate_language_identification",
    "evaluate_ocr_on_real_samples",
    "run_ablation_study",
    "run_full_evaluation",
]
