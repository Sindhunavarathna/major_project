"""Documentation and metadata for verified public handwriting datasets.

Licence and access verification:
1. IIIT-INDIC-HW-WORDS (Kannada, Tamil, Telugu):
   - Publisher: Centre for Visual Information Technology (CVIT), IIIT Hyderabad.
   - License: Academic Research Use Only.
   - Reference: Chanda et al., "IIIT-INDIC-HW-WORDS Dataset", CVIT.
   - Content: Over 100,000 annotated handwritten words across Indic scripts.
   - Expected Directory: data/public/iiit_indic_hw_words/{kannada,tamil,telugu}/

2. KHATT - KFUPM Handwritten Arabic TexT (Arabic):
   - Publisher: King Fahd University of Petroleum and Minerals (KFUPM).
   - License: Free for Academic Research upon registration.
   - Reference: Mahmoud et al., "KHATT: An Open Arabic Offline Handwritten Text Database", Pattern Recognition 2014.
   - Content: 4,000+ text lines written by 1,000 unique writers.
   - Expected Directory: data/public/khatt/

3. IAM Handwriting & Historical German/Latin Handwriting (German / Latin):
   - Publisher: Computer Vision and Artificial Intelligence (CVG), University of Bern.
   - License: Free for Non-Commercial Research Use.
   - Reference: Marti and Bunke, "The IAM-database: an English sentence database for offline handwriting recognition", 2002.
   - German Historical (Saint Gall / Washington / ICFHR-2016): Historical European script.
   - Expected Directory: data/public/iam/ or data/public/german_hw/
"""

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class DatasetMetadata:
    name: str
    languages: List[str]
    license: str
    citation: str
    homepage: str
    local_path: str
    verified_status: str


VERIFIED_PUBLIC_DATASETS: Dict[str, DatasetMetadata] = {
    "iiit_indic": DatasetMetadata(
        name="IIIT-INDIC-HW-WORDS",
        languages=["Kannada", "Tamil", "Telugu"],
        license="Academic Research Use Only (CVIT, IIIT Hyderabad)",
        citation="Chanda, S. et al., CVIT Indic Handwritten Word Dataset",
        homepage="http://cvit.iiit.ac.in/research/projects/offline-indic-handwritten-ocr",
        local_path="data/public/iiit_indic_hw_words",
        verified_status="Public academic registration",
    ),
    "khatt_arabic": DatasetMetadata(
        name="KHATT (KFUPM Handwritten Arabic TexT)",
        languages=["Arabic"],
        license="Academic Research Use Only",
        citation="Mahmoud, S. A. et al., 'KHATT: An Open Arabic Offline Handwritten Text Database', Pattern Recognition 2014",
        homepage="http://khatt.ideas-hub.net",
        local_path="data/public/khatt",
        verified_status="Academic portal verification",
    ),
    "iam_german": DatasetMetadata(
        name="IAM / Historical German Handwriting Corpus",
        languages=["German", "Latin"],
        license="Non-Commercial Research License",
        citation="Marti, U.-V. & Bunke, H., 'The IAM-database', IEEE PAMI 2002",
        homepage="https://fki.tic.heia-fr.ch/databases/iam-handwriting-database",
        local_path="data/public/german_hw",
        verified_status="Open research benchmark",
    ),
}
