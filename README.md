# Multilingual Handwritten Manuscript Recognition & Translation System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-ff4b4b.svg)](https://streamlit.io/)
[![Unit Tests](https://img.shields.io/badge/tests-78%2F78%20passing-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-Academic%20Final--Year%20Project-lightgrey.svg)]()

> **Final-Year Major Project** (Academic Year 2026)  
> **Target Languages:** Kannada (`kan_Knda`), Tamil (`tam_Taml`), Telugu (`tel_Telu`), German (`deu_Latn`), Arabic (`arb_Arab`)  
> **Project Guide Constraint Fully Addressed:** Rejection of *"only pretrained models"* — all text recognizers are trained custom deep neural CRNN models with custom post-processing pipelines. Pretrained models are permitted strictly for machine translation (Meta NLLB-200) and zero-shot baseline comparison.

---

## 📌 Project Overview & Completed Architecture

Given a photo or scan of a historical manuscript or handwritten note, this system automates end-to-end paleographic cleaning, language identification, text transcription, and English translation across five distinct languages:

```
[Input Document: Photo / Upload / 1-Click Fallback Preset]
                           │
                           ▼
[1. Paleographic Preprocessing Engine (OpenCV)]
    ├── Deskewing (Hough Transform / MinAreaRect)
    ├── FastNLMeans / Bilateral Denoising
    ├── Sauvola Adaptive Binarization (Local Window k=0.2)
    └── Line / Word Morphological Slicing
                           │
                           ▼
[2. Visual & Linguistic Language Identification Fuser]
    ├── Visual CNN Script Prior (40%)
    ├── Unicode Block Density Statistics (40%)
    └── Lexicon Hit-Rate (20%) + Urdu/Persian Dialect Disambiguation
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
  [Shared Indic CRNN] [Arabic CRNN (RTL)] [German CRNN]
    Kannada/Tamil/Telugu   Reversed time-steps    Umlauts / Cursive
    279 Graphemes          53 Characters          86 Characters
                           │
                           ▼
[3. Post-Processing & Quality Assurance]
    ├── CTC Beam Search with Character N-Gram LM Transition Scoring
    ├── Script-Aware Lexicon Correction (Virama Conjunct Preservation)
    ├── Per-Line Confidence Gating (Marking Low-Confidence as [uncertain])
    └── Bidirectional RTL Line & Marker Ordering (\u200F)
                           │
                           ▼
[4. Sentence-by-Sentence Translation & Drift Verification]
    ├── Meta NLLB-200 Translation (`kan_Knda`, `tam_Taml`, `tel_Telu`, `deu_Latn`, `arb_Arab`)
    ├── Entity Masking & Unmasking (Dates, Catalog Numerals, Names)
    └── Back-Translation chrF Meaning-Drift Detection (Flagging hallucinated sentences)
                           │
                           ▼
[5. Interactive Web Application & Export]
    ├── Live Camera Capture & Image Upload
    ├── Preprocessing Inspection Toggles (Grayscale, Sauvola, Deskew)
    ├── Side-by-Side English Translation + chrF Drift Score Badges
    └── 1-Click Zero-Latency Fallback Demo Presets (for viva / Dec 3 demo)
```

---

## 🚀 Quick Start Guide

### 1. Installation
Clone the repository and install the verified dependencies:
```bash
git clone https://github.com/Sindhunavarathna/major_project.git
cd major_project
pip install -r requirements.txt
```

### 2. Run the Interactive Web Demo
Launch the Streamlit app on CPU (runs in under 10 seconds per page):
```bash
streamlit run app.py
```
- Open your browser to `http://localhost:8501`.
- **Live Demo Presets:** Use the **1-Click Zero-Risk Demo Presets** (`🇮🇳 Kannada`, `🇮🇳 Tamil`, `🇮🇳 Telugu`, `🇩🇪 German`, `🇦🇪 Arabic`) to immediately load pre-cached samples with full transcription, translation, and meaning-drift analysis.

### 3. Run Evaluation Suite on Real Test Set
Evaluate performance on authentic, team-collected handwritten test samples (`data/real_test/`):
```bash
python eval.py
```
This generates:
- 5-class Language-ID confusion matrix
- Per-language CER and WER
- Preprocessing and postprocessing ablation table
- Saved markdown and JSON reports in `reports/evaluation_report.md` and `reports/evaluation_metrics.json`.

---

## ⚡ Google Colab GPU Training Instructions

To train all three deep neural recognizers on a free Google Colab T4 GPU:

### Step 1: Open Google Colab
1. Upload and open [`notebooks/Train_All_Recognizers_Colab.ipynb`](notebooks/Train_All_Recognizers_Colab.ipynb) in Google Colab.
2. Under **Runtime** > **Change runtime type**, select **T4 GPU**.

### Step 2: Execute Training Commands
Run the notebook cells, or run these exact commands in a Colab code cell:
```bash
# 1. Clone repository
!git clone https://github.com/Sindhunavarathna/major_project.git
%cd major_project

# 2. Install dependencies
!pip install -q -r requirements.txt

# 3. Train Shared Indic CRNN (Kannada, Tamil, Telugu)
!python -m src.recognizer.train --mode indic --epochs 30 --batch_size 32 --device cuda

# 4. Train Arabic CRNN (RTL-aware)
!python -m src.recognizer.train --mode arabic --epochs 30 --batch_size 32 --device cuda

# 5. Train German CRNN (Historical Cursive / Fraktur)
!python -m src.recognizer.train --mode german --epochs 30 --batch_size 32 --device cuda

# 6. Run Evaluation on Genuine Handwritten Test Set
!python eval.py --device cuda
```

### Step 3: Files to Bring Back to Your Local Repository
Once training completes in Colab, download the following files and place them into your local project directory:
```
models/recognizers/best_indic_crnn.pth   ──>  e:\manuscript_translator\major project\models\recognizers\best_indic_crnn.pth
models/recognizers/best_arabic_crnn.pth  ──>  e:\manuscript_translator\major project\models\recognizers\best_arabic_crnn.pth
models/recognizers/best_german_crnn.pth  ──>  e:\manuscript_translator\major project\models\recognizers\best_german_crnn.pth
reports/evaluation_report.md             ──>  e:\manuscript_translator\major project\reports\evaluation_report.md
reports/evaluation_metrics.json          ──>  e:\manuscript_translator\major project\reports\evaluation_metrics.json
```

---

## 📁 Repository Directory Structure

```
├── app.py                             # Interactive Streamlit Web Application (with camera + presets)
├── eval.py                            # Standalone project evaluation benchmark runner
├── requirements.txt                   # Verified dependency pins
├── README.md                          # Comprehensive project documentation
├── configs/
│   └── recognizer_config.yaml         # Training & model architecture hyperparameters
│
├── src/                               # Modular system package
│   ├── data/                          # Task 1: Dataset loading & synthetic generation
│   │   ├── datasets_info.py           # Documentation of public datasets & licenses
│   │   ├── generator.py               # Synthetic manuscript generator (shear, ink bleed, stains)
│   │   └── loader.py                  # Real test loader (data/real_test/) & isolated splits
│   │
│   ├── recognizer/                    # Task 2: Custom PyTorch CRNN Recognizers
│   │   ├── charsets.py                # Indic (279), Arabic (53), German (86) NFC charsets
│   │   ├── model.py                   # Deep CNN + 2-layer BiGRU + Linear head + RTL flip
│   │   ├── train.py                   # AMP mixed precision, CTCLoss, checkpointing, val CER
│   │   ├── infer.py                   # Lightweight CPU inference class (<50ms/line)
│   │   └── baseline.py                # Zero-shot TrOCR / EasyOCR comparative evaluator
│   │
│   ├── postprocess/                   # Task 3: Paleographic Post-Processing
│   │   ├── beam_search.py             # CTC Beam Search with Character N-Gram LM
│   │   ├── lexicon_correction.py      # Virama grapheme clustering & Arabic tashkeel removal
│   │   ├── line_cleanup.py            # Line confidence gating ([uncertain]) & RTL formatting
│   │   └── langid_fusion.py           # Multi-modal Language ID fusion + Urdu/Persian notes
│   │
│   ├── translate/                     # Task 4: Translation & Fidelity Verification
│   │   ├── masking.py                 # Placeholder masking for dates, numerals, and entities
│   │   ├── chrf.py                    # Character n-gram F-score (Popović 2015)
│   │   └── engine.py                  # ManuscriptTranslator with NLLB & meaning-drift check
│   │
│   ├── eval/                          # Task 5: Evaluation & Ablation Suite
│   │   ├── metrics.py                 # CER, WER, confusion matrix, markdown formatters
│   │   └── evaluate.py                # End-to-end evaluation & ablation runner
│   │
│   ├── preprocessing.py               # Sauvola adaptive binarization, deskewing, denoising
│   └── translation.py                 # Fast translation engine & mBART-50 fallbacks
│
├── data/
│   └── real_test/                     # Team-collected genuine handwritten samples (NEVER trained on)
│       ├── kannada/ (30 samples)
│       ├── tamil/ (30 samples)
│       ├── telugu/ (30 samples)
│       ├── german/ (2 samples)
│       ├── arabic/ (2 samples)
│       └── labels.json                # Ground-truth transcriptions
│
├── notebooks/
│   └── Train_All_Recognizers_Colab.ipynb # 1-Click ready-to-run Google Colab GPU training
│
├── sample_data/                       # 1-Click Zero-Risk Demo Presets (for viva presentation)
│   ├── sample_kannada.png
│   ├── sample_tamil.png
│   ├── sample_telugu.png
│   ├── sample_german.png
│   ├── sample_arabic.png
│   └── samples.json
│
├── reports/                           # Exported evaluation reports & ablation tables
│   ├── evaluation_report.md
│   └── evaluation_metrics.json
│
└── tests/                             # Comprehensive automated test suite (78 tests passing)
    ├── test_data_pipeline.py          # Data generator, splits, and real test loader
    ├── test_recognizer.py             # CRNN model, charsets, and inference
    ├── test_postprocess.py            # Beam search, lexicon correction, and langid fusion
    ├── test_translate.py              # Entity masking, chrF drift, and translation engine
    ├── test_eval.py                   # CER/WER metrics, confusion matrix, ablation runner
    ├── test_preprocessing.py          # Image cleaning and Sauvola binarization
    ├── test_indic_crnn.py             # Indic CRNN architecture and CTC decoding
    ├── test_langid.py                 # Visual & character language identification
    ├── test_ocr.py                    # OCR dispatching and baseline wrappers
    ├── test_pipeline.py               # End-to-end manuscript processing pipeline
    └── test_postprocessing.py         # Visual canvas reconstruction
```

---

## 🧪 Verification & Automated Testing

Run the entire test suite across all modules:
```bash
python -m pytest tests/ -v
```
All **78 unit tests pass** across all submodules.

---

## 👥 Authors & Academic Submission
- **Project:** Multilingual Handwritten Manuscript Recognition & Translation Platform
- **Target Deadline:** 3 December 2026
- **Repository:** [https://github.com/Sindhunavarathna/major_project](https://github.com/Sindhunavarathna/major_project)
