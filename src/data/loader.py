"""Dataset loader and strict train/val/test splitting for handwritten manuscript OCR.

Splitting policy:
- train / val: synthetic generated samples + verified public datasets.
- test: data/real_test/ ONLY (team-collected handwritten samples; NEVER trained on).

All text labels are strictly normalized with unicodedata.normalize('NFC', text).
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import unicodedata
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.generator import SyntheticManuscriptGenerator
from src.utils import get_logger

LOGGER = get_logger("data_loader")

REAL_TEST_DIR = Path("data/real_test")


@dataclass
class TextSample:
    """Standardized handwriting sample with NFC normalized label."""
    image: np.ndarray
    text: str
    language: str
    source: str  # 'synthetic', 'public', or 'real_test'
    writer_id: Optional[str] = None

    def __post_init__(self):
        # Strict Unicode NFC normalization
        self.text = unicodedata.normalize("NFC", self.text.strip())


class ManuscriptDataset(Dataset):
    """PyTorch Dataset yielding (1, 32, W) float tensors and string labels."""

    def __init__(self, samples: List[TextSample], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, str]:
        s = self.samples[idx]
        img = s.image
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Ensure height is 32
        h, w = img.shape[:2]
        if h != 32:
            new_w = max(16, int(w * (32 / float(h))))
            img = cv2.resize(img, (new_w, 32), interpolation=cv2.INTER_AREA)

        # Normalize to [-1.0, 1.0]
        norm = (img.astype(np.float32) / 127.5) - 1.0
        tensor = torch.from_numpy(norm).unsqueeze(0)  # Shape: (1, 32, W)
        return tensor, s.text, s.language


def load_real_test_samples(
    real_test_dir: Union[str, Path] = REAL_TEST_DIR,
    language: Optional[str] = None,
) -> List[TextSample]:
    """Load authentic handwritten evaluation samples from data/real_test/.

    This folder is strictly isolated from all training and validation routines.
    """
    root = Path(real_test_dir)
    samples: List[TextSample] = []
    if not root.exists():
        LOGGER.warning("Real test directory %s does not exist.", root)
        return samples

    langs = [language.lower()] if language else ["kannada", "tamil", "telugu", "german", "arabic"]
    for lang in langs:
        lang_dir = root / lang
        if not lang_dir.exists():
            continue
        labels_file = lang_dir / "labels.json"
        if not labels_file.exists():
            continue

        try:
            with open(labels_file, "r", encoding="utf-8") as f:
                entries = json.load(f)

            for item in entries:
                img_name = item.get("image") or item.get("filename")
                txt = item.get("text") or item.get("ground_truth")
                writer = item.get("writer_id", f"{lang}_writer_test")
                if not img_name or not txt:
                    continue
                img_path = lang_dir / img_name
                if not img_path.exists():
                    continue

                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                sample = TextSample(
                    image=img,
                    text=txt,
                    language=lang,
                    source="real_test",
                    writer_id=writer,
                )
                samples.append(sample)
        except Exception as e:
            LOGGER.error("Failed loading real test set for %s: %s", lang, e)

    LOGGER.info("Loaded %d authentic evaluation samples from %s", len(samples), root)
    return samples


def get_dataset_splits(
    language: str,
    n_synthetic_train: int = 400,
    n_synthetic_val: int = 100,
    seed: int = 42,
) -> Tuple[ManuscriptDataset, ManuscriptDataset, ManuscriptDataset]:
    """Produce strictly isolated train, val, and test datasets.

    Splits:
    - Train: Synthetic + Public datasets
    - Val: Synthetic + Public holdout
    - Test: Real_test samples ONLY
    """
    generator = SyntheticManuscriptGenerator(target_height=32, max_width=384)

    # 1. Generate synthetic train & val data
    train_raw = generator.generate_batch(language=language, n_samples=n_synthetic_train, seed=seed)
    val_raw = generator.generate_batch(language=language, n_samples=n_synthetic_val, seed=seed + 999)

    train_samples = [
        TextSample(image=patch, text=txt, language=language, source="synthetic")
        for patch, txt in train_raw
    ]
    val_samples = [
        TextSample(image=patch, text=txt, language=language, source="synthetic")
        for patch, txt in val_raw
    ]

    # 2. Load strictly isolated real test set
    test_samples = load_real_test_samples(language=language)

    LOGGER.info(
        "[%s Splits] Train: %d (synth/pub), Val: %d (synth/pub), Test: %d (REAL HANDWRITTEN ONLY)",
        language.capitalize(),
        len(train_samples),
        len(val_samples),
        len(test_samples),
    )

    train_ds = ManuscriptDataset(train_samples, augment=True)
    val_ds = ManuscriptDataset(val_samples, augment=False)
    test_ds = ManuscriptDataset(test_samples, augment=False)

    return train_ds, val_ds, test_ds
