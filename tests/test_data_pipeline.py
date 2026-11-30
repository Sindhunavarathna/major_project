"""Unit tests for Task 1: Data pipeline, synthetic manuscript generator, and authentic test set."""

import unicodedata
import numpy as np
import pytest

from src.data.datasets_info import VERIFIED_PUBLIC_DATASETS
from src.data.generator import SyntheticManuscriptGenerator
from src.data.loader import get_dataset_splits, load_real_test_samples


def test_public_datasets_metadata():
    """Verify public dataset metadata documentation and licenses."""
    assert "iiit_indic" in VERIFIED_PUBLIC_DATASETS
    assert "khatt_arabic" in VERIFIED_PUBLIC_DATASETS
    assert "iam_german" in VERIFIED_PUBLIC_DATASETS

    for key, meta in VERIFIED_PUBLIC_DATASETS.items():
        assert len(meta.languages) > 0
        assert "Academic" in meta.license or "Research" in meta.license or "Non-Commercial" in meta.license
        assert meta.homepage.startswith("http")


def test_synthetic_manuscript_generator_all_languages():
    """Verify synthetic generator renders patches for all 5 target languages."""
    generator = SyntheticManuscriptGenerator(target_height=32, max_width=384)
    languages = ["kannada", "tamil", "telugu", "german", "arabic"]

    for lang in languages:
        batch = generator.generate_batch(language=lang, n_samples=3, seed=123)
        assert len(batch) == 3
        for patch, label in batch:
            assert isinstance(patch, np.ndarray)
            assert patch.shape[0] == 32
            assert patch.shape[1] == 384
            assert len(label) > 0
            # Ensure not completely blank
            assert patch.min() < 240


def test_real_test_loader_isolation():
    """Verify data/real_test/ samples are strictly isolated and never leaked into train."""
    real_test = load_real_test_samples()
    assert len(real_test) >= 90  # 30 kn, 30 ta, 30 te + german + arabic

    languages_found = {s.language for s in real_test}
    assert {"kannada", "tamil", "telugu", "german", "arabic"}.issubset(languages_found)

    for s in real_test:
        assert s.source == "real_test"
        # Confirm NFC Unicode normalization
        assert s.text == unicodedata.normalize("NFC", s.text)


def test_dataset_splits_isolation():
    """Ensure train_ds, val_ds, and test_ds adhere strictly to project splitting policy."""
    train_ds, val_ds, test_ds = get_dataset_splits(
        language="kannada",
        n_synthetic_train=20,
        n_synthetic_val=5,
        seed=42,
    )

    assert len(train_ds) == 20
    assert len(val_ds) == 5
    assert len(test_ds) >= 30  # Real test set only

    # Sources check
    for s in train_ds.samples:
        assert s.source in ("synthetic", "public")
    for s in val_ds.samples:
        assert s.source in ("synthetic", "public")
    for s in test_ds.samples:
        assert s.source == "real_test"
