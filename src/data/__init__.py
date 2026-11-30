"""Data pipeline, synthetic manuscript generator, and authentic test set loader."""

from src.data.datasets_info import VERIFIED_PUBLIC_DATASETS, DatasetMetadata
from src.data.generator import SyntheticManuscriptGenerator, get_fonts_for_language
from src.data.loader import (
    ManuscriptDataset,
    TextSample,
    get_dataset_splits,
    load_real_test_samples,
)

__all__ = [
    "VERIFIED_PUBLIC_DATASETS",
    "DatasetMetadata",
    "SyntheticManuscriptGenerator",
    "get_fonts_for_language",
    "ManuscriptDataset",
    "TextSample",
    "get_dataset_splits",
    "load_real_test_samples",
]
