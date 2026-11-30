"""Pretrained baseline evaluation for comparison against custom trained CRNNs.

Provides zero-shot benchmark scores on data/real_test/ using:
- TrOCR (microsoft/trocr-base-handwritten) for German/Latin
- EasyOCR baseline for Indic and Arabic handwriting
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.recognizer.train import compute_cer_wer
from src.utils import get_logger

LOGGER = get_logger("recognizer_baseline")


class BaselineEvaluator:
    """Runs evaluation using pretrained standard models on the real evaluation test set."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._trocr = None
        self._easyocr = None

    def evaluate_trocr_german(self, images: List[np.ndarray], references: List[str]) -> Tuple[float, float, List[str]]:
        """Evaluate pretrained TrOCR baseline on German handwritten samples."""
        from src.ocr.trocr_engine import TrOCREngine
        if self._trocr is None:
            self._trocr = TrOCREngine(device=self.device)

        preds = []
        for img in images:
            res = self._trocr.recognize(img, model_key="latin_handwritten")
            preds.append(res.text.strip())

        cer, wer = compute_cer_wer(preds, references)
        return cer, wer, preds

    def evaluate_easyocr_baseline(
        self,
        images: List[np.ndarray],
        references: List[str],
        lang_code: str,
    ) -> Tuple[float, float, List[str]]:
        """Evaluate EasyOCR baseline on real evaluation samples."""
        from src.ocr.easyocr_engine import EasyOCREngine
        if self._easyocr is None:
            self._easyocr = EasyOCREngine(gpu=False)

        preds = []
        for img in images:
            res = self._easyocr.recognize(img, lang=lang_code)
            preds.append(res.text.strip())

        cer, wer = compute_cer_wer(preds, references)
        return cer, wer, preds
