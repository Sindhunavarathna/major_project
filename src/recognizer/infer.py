"""Fast CPU inference module for custom CRNN handwriting recognizers.

Provides low-latency (<50ms) inference on manuscript word and line crops across:
- Shared Indic (Kannada, Tamil, Telugu)
- Arabic (RTL-aware)
- German / Latin
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import torch

from src.recognizer.charsets import (
    OCRCharset,
    build_arabic_charset,
    build_german_charset,
    build_indic_charset,
)
from src.recognizer.model import CRNN
from src.utils import get_logger, load_image

LOGGER = get_logger("recognizer_infer")


@dataclass
class RecognitionOutput:
    """Result of handwriting recognition."""
    text: str
    confidence: float
    mode: str
    raw_indices: List[int]
    probabilities: Optional[List[float]] = None
    raw_probs: Optional[np.ndarray] = None


class CRNNRecognizer:
    """Inference engine running trained PyTorch CRNN models on CPU or GPU."""

    def __init__(
        self,
        mode: str = "indic",
        checkpoint_path: Optional[str] = None,
        charset_path: Optional[str] = None,
        device: str = "cpu",
    ):
        self.mode = mode.lower()
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path or f"models/recognizers/best_{self.mode}_crnn.pth"
        self.charset_path = charset_path or f"models/recognizers/{self.mode}_charset.json"

        self.charset: OCRCharset = self._load_charset()
        self.model: Optional[CRNN] = None
        self._load_model()

    def _load_charset(self) -> OCRCharset:
        if os.path.exists(self.charset_path):
            try:
                return OCRCharset.load(self.charset_path)
            except Exception as e:
                LOGGER.warning("Could not load charset file %s: %s", self.charset_path, e)

        # Fallback to standard builders
        if self.mode == "arabic":
            return build_arabic_charset()
        elif self.mode == "german":
            return build_german_charset()
        else:
            return build_indic_charset()

    def _load_model(self) -> None:
        is_rtl = (self.mode == "arabic")
        model = CRNN(
            num_classes=len(self.charset),
            hidden_size=256,
            num_layers=2,
            is_rtl=is_rtl,
        )

        if os.path.exists(self.checkpoint_path):
            try:
                ckpt = torch.load(self.checkpoint_path, map_location=self.device)
                model.load_state_dict(ckpt["model_state_dict"])
                LOGGER.info("Successfully loaded %s CRNN checkpoint from %s", self.mode, self.checkpoint_path)
            except Exception as e:
                LOGGER.warning("Could not load checkpoint weights from %s: %s", self.checkpoint_path, e)
        else:
            LOGGER.info("Checkpoint not found at %s. Initialized model structure.", self.checkpoint_path)

        model.to(self.device)
        model.eval()
        self.model = model

    def preprocess(self, image_input: Union[np.ndarray, str, Path], target_height: int = 32, max_width: int = 384) -> torch.Tensor:
        """Normalize line image crop to (1, 1, 32, W) float tensor."""
        img = load_image(image_input)
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        h, w = gray.shape[:2]
        if h != target_height:
            new_w = max(16, int(w * (target_height / float(h))))
            gray = cv2.resize(gray, (new_w, target_height), interpolation=cv2.INTER_AREA)

        h, w = gray.shape[:2]
        if w > max_width:
            gray = cv2.resize(gray, (max_width, target_height), interpolation=cv2.INTER_AREA)
            w = max_width

        canvas = np.full((target_height, max_width), 255, dtype=np.uint8)
        canvas[:, :w] = gray

        norm = (canvas.astype(np.float32) / 127.5) - 1.0
        tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 32, max_width)
        return tensor.to(self.device)

    def recognize(self, image_input: Union[np.ndarray, str, Path]) -> RecognitionOutput:
        """Run handwriting recognition on a line/word crop."""
        tensor = self.preprocess(image_input)

        with torch.no_grad():
            log_probs = self.model(tensor)  # (T, 1, num_classes)
            probs = torch.exp(log_probs).squeeze(1)  # (T, num_classes)
            max_probs, max_indices = torch.max(probs, dim=-1)

        indices = max_indices.cpu().tolist()
        decoded_text = self.charset.decode(indices, collapse_repeats=True, remove_blanks=True)

        # Average probability across non-blank emissions
        non_blank_mask = max_indices != self.charset.BLANK_INDEX
        if non_blank_mask.sum() > 0:
            confidence = float(max_probs[non_blank_mask].mean().item())
        else:
            confidence = float(max_probs.mean().item())

        return RecognitionOutput(
            text=decoded_text.strip(),
            confidence=round(confidence, 4),
            mode=self.mode,
            raw_indices=indices,
            probabilities=max_probs.cpu().tolist(),
            raw_probs=probs.cpu().numpy(),
        )
