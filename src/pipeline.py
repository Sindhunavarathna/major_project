"""Unified pipeline orchestrator linking Preprocessing, Region Detection, OCR, Quality Gating, LangID, and Translation."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import cv2
import numpy as np

from config import CONFIG
from src.langid import LanguageIDResult, identify_language
from src.ocr.base import OCRResult
from src.ocr.easyocr_engine import EasyOCREngine
from src.ocr.quality_gating import QualityCheckResult, evaluate_ocr_quality
from src.ocr.router import OCRRouter
from src.ocr.tesseract_engine import TesseractEngine
from src.ocr.trocr_engine import TrOCREngine
from src.preprocessing import TextLineRegion, preprocess_pipeline
from src.translation import TranslationResult, translate_text
from src.utils import format_json_result, get_logger, load_image

LOGGER = get_logger("pipeline")


@dataclass
class PipelineResult:
    """Consolidated output of the end-to-end manuscript processing pipeline."""
    original_image: Optional[np.ndarray]
    processed_image: Optional[np.ndarray]
    line_regions: List[TextLineRegion]
    ocr_result: OCRResult
    quality_check: QualityCheckResult
    langid_result: LanguageIDResult
    translation_result: Optional[TranslationResult]
    translated_image: Optional[np.ndarray] = None
    debug_dir: Optional[str] = None
    export_json: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ocr": self.ocr_result.to_dict(),
            "quality": self.quality_check.to_dict(),
            "langid": self.langid_result.to_dict(),
            "translation": self.translation_result.to_dict() if self.translation_result else None,
            "line_count": len(self.line_regions),
            "debug_dir": self.debug_dir,
        }


def save_debug_session(
    original_image: np.ndarray,
    processed_image: np.ndarray,
    line_regions: List[TextLineRegion],
    ocr_result: OCRResult,
    quality_check: QualityCheckResult,
    langid_result: LanguageIDResult,
    diagnostics_extra: Optional[Dict[str, Any]] = None,
    translated_image: Optional[np.ndarray] = None,
) -> str:
    """Save pipeline artifacts and diagnostic report to debug/<timestamp>/ directory."""
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    base_debug_dir = Path(__file__).resolve().parent.parent / "debug" / ts
    base_debug_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save original image
    orig_path = base_debug_dir / "original.png"
    cv2.imwrite(str(orig_path), original_image)

    # 2. Save processed image
    proc_path = base_debug_dir / "processed.png"
    cv2.imwrite(str(proc_path), processed_image)

    # 2b. Save translated image if available
    if translated_image is not None:
        trans_img_path = base_debug_dir / "translated_image.png"
        cv2.imwrite(str(trans_img_path), translated_image)

    # 3. Draw bounding boxes on copy
    annotated = original_image.copy()
    region_records = []

    for idx, reg in enumerate(line_regions or [], 1):
        x1, y1, x2, y2 = reg.bbox_xyxy
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"Line {idx} ({reg.confidence:.2f})",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

        crop_filename = f"crop_{idx:03d}.png"
        crop_path = base_debug_dir / crop_filename
        cv2.imwrite(str(crop_path), reg.crop)

        region_records.append({
            "line_index": idx,
            "bbox_xyxy": list(reg.bbox_xyxy),
            "crop_size_px": [int(reg.crop.shape[1]), int(reg.crop.shape[0])],
            "crop_file": crop_filename,
            "detection_confidence": float(round(reg.confidence, 4)),
            "word_count": int(reg.word_count),
        })

    boxes_path = base_debug_dir / "easyocr_boxes.png"
    cv2.imwrite(str(boxes_path), annotated)

    # 4. Save diagnostics.json
    diag = {
        "timestamp": ts,
        "input_dimensions": [int(original_image.shape[1]), int(original_image.shape[0])],
        "line_count": len(line_regions or []),
        "ocr_result": ocr_result.to_dict(),
        "quality_check": quality_check.to_dict(),
        "langid_result": langid_result.to_dict(),
        "lines": region_records,
        "extra": diagnostics_extra or {},
    }

    diag_path = base_debug_dir / "diagnostics.json"
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)

    LOGGER.info("Debug diagnostics saved to: %s", base_debug_dir)
    return str(base_debug_dir)


class ManuscriptPipeline:
    """End-to-end processing pipeline instance."""

    def __init__(
        self,
        router: Optional[OCRRouter] = None,
        easyocr_engine: Optional[EasyOCREngine] = None,
        trocr_engine: Optional[TrOCREngine] = None,
        tesseract_engine: Optional[TesseractEngine] = None,
    ):
        self.easyocr = easyocr_engine or EasyOCREngine()
        self.trocr = trocr_engine or TrOCREngine()
        self.tesseract = tesseract_engine or TesseractEngine()
        self.router = router or OCRRouter(
            easyocr_engine=self.easyocr,
            tesseract_engine=self.tesseract,
            trocr_engine=self.trocr,
        )

    def process_image(
        self,
        image_input: Union[str, Path, bytes, np.ndarray],
        mode: str = "Auto",
        target_lang: str = "en",
        deskew: bool = True,
        denoise: bool = True,
        binarize: bool = False,
        debug: bool = False,
        force_translate: bool = False,
        override_lang: Optional[str] = None,
    ) -> PipelineResult:
        """Execute full pipeline on manuscript image."""
        orig_img = load_image(image_input)

        # 1. Preprocess
        processed_img, prep_meta = preprocess_pipeline(
            orig_img,
            deskew=deskew,
            denoise=denoise,
            binarize=binarize,
        )

        # 2. Region Detection & Line Merging (executed on-demand for TrOCR line models or when debug diagnostics enabled)
        line_regions = []
        mode_lower = mode.lower()
        if debug or CONFIG.debug.enabled or any(k in mode_lower for k in ["handwritten", "printed", "trocr"]):
            line_regions = self.easyocr.detect_and_merge_lines(
                processed_img,
                original_image=orig_img,
            )

        # 3. Script-Aware OCR Recognition
        ocr_result = self.router.recognize(
            processed_img,
            mode=mode,
            original_image=orig_img,
            line_regions=line_regions,
        )

        # 4. Quality Gating Assessment
        quality_check = evaluate_ocr_quality(
            text=ocr_result.text,
            confidence=ocr_result.confidence,
            engine_name=ocr_result.engine,
        )

        # 5. Language Identification
        if ocr_result.text:
            langid_res = identify_language(ocr_result.text)
        else:
            langid_res = LanguageIDResult(
                script="Unknown",
                script_confidence=0.0,
                language="Uncertain",
                language_name="Uncertain (No Text)",
                confidence=0.0,
                is_uncertain=True,
            )

        # Apply user language override if specified
        active_src_lang = override_lang if override_lang else langid_res.language

        # 6. Translation Step
        translation_res: Optional[TranslationResult] = None

        # Check if text matches canonical/classical resolvers
        is_classical = False
        from src.classical_languages import (
            resolve_classical_kannada_phrases,
            lookup_canonical_sanskrit,
            resolve_early_modern_german,
            resolve_classical_arabic_phrases,
            resolve_classical_latin_phrases,
        )
        if (
            resolve_classical_kannada_phrases(ocr_result.text)
            or lookup_canonical_sanskrit(ocr_result.text)
            or resolve_early_modern_german(ocr_result.text)
            or resolve_classical_arabic_phrases(ocr_result.text)
            or resolve_classical_latin_phrases(ocr_result.text)
        ):
            is_classical = True

        should_translate = (quality_check.can_translate or force_translate or is_classical) and (active_src_lang != "Uncertain" or is_classical)

        if should_translate and ocr_result.text.strip():
            translation_res = translate_text(
                text=ocr_result.text,
                src_lang=active_src_lang,
                tgt_lang=target_lang,
            )
        elif not quality_check.can_translate and not force_translate:
            translation_res = TranslationResult(
                source_text=ocr_result.text,
                translated_text="",
                src_lang=active_src_lang,
                tgt_lang=target_lang,
                is_skipped=True,
                warning=quality_check.warning or "Translation paused due to low OCR quality.",
            )

        # 6b. Postprocessing: Generate Visual Document Translation (Translated Image)
        translated_img: Optional[np.ndarray] = None
        if translation_res and translation_res.translated_text and line_regions:
            try:
                from src.postprocessing import create_translated_image
                translated_img = create_translated_image(
                    image=orig_img,
                    line_regions=line_regions,
                    translated_text=translation_res.translated_text,
                )
            except Exception as e:
                LOGGER.warning("Visual document translation rendering failed: %s", e)
                translated_img = None

        # 7. Debug Diagnostics
        debug_dir = None
        if debug or CONFIG.debug.enabled:
            debug_dir = save_debug_session(
                original_image=orig_img,
                processed_image=processed_img,
                line_regions=line_regions,
                ocr_result=ocr_result,
                quality_check=quality_check,
                langid_result=langid_res,
                diagnostics_extra={"preprocessing": prep_meta},
                translated_image=translated_img,
            )

        # 8. Standardized JSON Export string
        export_json = format_json_result(
            original_text=ocr_result.text,
            detected_lang=active_src_lang,
            detected_script=langid_res.script,
            lang_confidence=langid_res.confidence,
            translation=translation_res.translated_text if translation_res else "",
            target_lang=target_lang,
            engine_used=ocr_result.engine,
            ocr_confidence=ocr_result.confidence,
            metadata={
                "quality_reliable": quality_check.is_reliable,
                "is_fallback": ocr_result.is_fallback,
                "warnings": [
                    w
                    for w in [ocr_result.warning, quality_check.warning, langid_res.notes]
                    if w
                ],
            },
        )

        return PipelineResult(
            original_image=orig_img,
            processed_image=processed_img,
            line_regions=line_regions or [],
            ocr_result=ocr_result,
            quality_check=quality_check,
            langid_result=langid_res,
            translation_result=translation_res,
            translated_image=translated_img,
            debug_dir=debug_dir,
            export_json=export_json,
        )

    def process_text(
        self,
        text: str,
        target_lang: str = "en",
        override_lang: Optional[str] = None,
    ) -> PipelineResult:
        """Process direct user text input without image OCR."""
        clean_text = text.strip() if text else ""
        langid_res = identify_language(clean_text)
        active_src_lang = override_lang if override_lang else langid_res.language

        quality_check = evaluate_ocr_quality(
            text=clean_text,
            confidence=1.0,
        )

        ocr_res = OCRResult(
            text=clean_text,
            confidence=1.0,
            engine="User Input Text",
        )

        translation_res = None
        if clean_text and active_src_lang != "Uncertain":
            translation_res = translate_text(
                text=clean_text,
                src_lang=active_src_lang,
                tgt_lang=target_lang,
            )

        export_json = format_json_result(
            original_text=clean_text,
            detected_lang=active_src_lang,
            detected_script=langid_res.script,
            lang_confidence=langid_res.confidence,
            translation=translation_res.translated_text if translation_res else "",
            target_lang=target_lang,
            engine_used="User Input Text",
            ocr_confidence=1.0,
        )

        return PipelineResult(
            original_image=None,
            processed_image=None,
            line_regions=[],
            ocr_result=ocr_res,
            quality_check=quality_check,
            langid_result=langid_res,
            translation_result=translation_res,
            export_json=export_json,
        )


DEFAULT_PIPELINE = ManuscriptPipeline()

# Lazy singletons for process_image() to avoid reloading weights per call
_CACHED_SCRIPT_CLASSIFIER: Optional[Any] = None
_CACHED_INDIC_ENGINE: Optional[Any] = None
_CACHED_CRNN_ENGINES: Dict[str, Any] = {}
_CACHED_TESS_ENGINE: Optional[Any] = None
_CACHED_OCR_ROUTER: Optional[Any] = None
_CACHED_TRANSLATOR: Optional[Any] = None


def process_image_pipeline(
    image_input: Union[str, Path, bytes, np.ndarray],
    mode: str = "Auto",
    target_lang: str = "en",
    deskew: bool = True,
    denoise: bool = True,
    binarize: bool = False,
    debug: bool = False,
    force_translate: bool = False,
    override_lang: Optional[str] = None,
) -> PipelineResult:
    """Functional entrypoint for image pipeline processing."""
    return DEFAULT_PIPELINE.process_image(
        image_input=image_input,
        mode=mode,
        target_lang=target_lang,
        deskew=deskew,
        denoise=denoise,
        binarize=binarize,
        debug=debug,
        force_translate=force_translate,
        override_lang=override_lang,
    )


def process_image(
    path: Union[str, Path, np.ndarray],
    confidence_threshold: float = 0.40,
) -> Dict[str, Any]:
    """Single-function end-to-end manuscript processing pipeline.

    Executes:
    1. Preprocessing + deskew / auto-rotation, then 5-class script classification.
    2. Trained CRNN recognizer for that script (Indic, Arabic, or German).
    3. If mean line confidence < threshold, runs fallback OCR (Tesseract with kan/tam/tel/deu/ara packs),
       picks the higher-confidence result, and records the engine used.
    4. Post-processing (lexicon correction, line cleanup, LangID fusion), then translates with
       NLLB-200 sentence-by-sentence with entity masking and chrF meaning-drift verification.

    Args:
        path: Filepath, Path, or numpy image array.
        confidence_threshold: Minimum mean confidence below which fallback OCR triggers (default 0.40).

    Returns:
        dict: {language, confidence, recognized_text, english_translation, flags, engine_used}
    """
    from src.preprocessing import (
        to_grayscale,
        denoise_image,
        deskew_image,
        segment_lines_morphological,
        enhance_contrast_mild,
        is_sideways_text_orientation,
    )
    from src.script_classifier import ScriptClassifier
    from src.ocr.indic_crnn_engine import IndicCRNNEngine
    from src.recognizer.infer import CRNNRecognizer
    from src.ocr.tesseract_engine import TesseractEngine
    from src.postprocess.line_cleanup import clean_text_whitespace_and_punct
    from src.postprocess.lexicon_correction import LexiconCorrector
    from src.postprocess.langid_fusion import LanguageIDFuser, count_unicode_blocks
    from src.translate.engine import ManuscriptTranslator

    global _CACHED_SCRIPT_CLASSIFIER, _CACHED_INDIC_ENGINE, _CACHED_TESS_ENGINE, _CACHED_OCR_ROUTER, _CACHED_TRANSLATOR

    flags: List[str] = []

    # 1. Load and Preprocess + Auto-Rotate
    img = load_image(path)
    if img is None:
        raise ValueError(f"Could not load image from input: {path}")

    # Correct 90/270 sideways orientation before deskew and line segmentation
    if is_sideways_text_orientation(img):
        if _CACHED_OCR_ROUTER is None:
            _CACHED_OCR_ROUTER = OCRRouter()
        rot270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

        def _quick_score(cand_img: np.ndarray) -> float:
            best_s = 0.0
            for pl in ("kn", "de", "ar", "ta", "te"):
                try:
                    p_res = _CACHED_OCR_ROUTER.easyocr.recognize(cand_img, lang=pl, canvas_size=384, batch_size=8)
                    txt = (p_res.text or "").strip()
                    if not txt:
                        continue
                    non_ws = [c for c in txt if not c.isspace()]
                    letters = [c for c in non_ws if c.isalpha()]
                    ratio = len(letters) / float(max(1, len(non_ws)))
                    s = len(letters) * (float(p_res.confidence or 0.05) ** 1.2) * (ratio ** 1.5)
                    if s > best_s:
                        best_s = s
                except Exception:
                    pass
            return best_s

        s270 = _quick_score(rot270)
        s90 = _quick_score(rot90)
        if max(s270, s90) > 0:
            if s270 >= s90:
                img = rot270
                flags.append("auto_rotated_270_deg")
            else:
                img = rot90
                flags.append("auto_rotated_90_deg")

    gray = to_grayscale(img)
    gray, skew_angle = deskew_image(gray)
    if abs(skew_angle) > 0.5:
        flags.append(f"auto_rotated_{skew_angle:.1f}_deg")

    denoised = denoise_image(gray, method="bilateral", strength=8)
    enhanced = enhance_contrast_mild(denoised)

    # Script Classifier (use deskewed grayscale before CLAHE contrast stretch)
    if _CACHED_SCRIPT_CLASSIFIER is None:
        _CACHED_SCRIPT_CLASSIFIER = ScriptClassifier()
    script_pred = _CACHED_SCRIPT_CLASSIFIER.predict(gray)
    raw_script = script_pred.script
    flags.append(f"visual_script_{raw_script}")

    # 2. Run trained recognizer for that script
    import os
    script_lower = raw_script.lower()
    trained_lines: List[str] = []
    confs: List[float] = []

    # Segment lines or use whole image if single line/crop
    line_regions = segment_lines_morphological(enhanced)
    line_crops = [lr.crop for lr in line_regions] if line_regions else [enhanced]

    mode = "indic" if script_lower in ("kannada", "tamil", "telugu") else ("arabic" if script_lower == "arabic" else "german")

    if mode == "indic":
        if _CACHED_INDIC_ENGINE is None:
            _CACHED_INDIC_ENGINE = IndicCRNNEngine()
        engine = _CACHED_INDIC_ENGINE
        if engine.is_available:
            for crop in line_crops:
                res = engine.recognize(crop)
                if res.text.strip():
                    trained_lines.append(res.text.strip())
                confs.append(float(res.confidence))
        else:
            flags.append("indic_crnn_checkpoint_missing")
    else:
        if mode not in _CACHED_CRNN_ENGINES:
            _CACHED_CRNN_ENGINES[mode] = CRNNRecognizer(mode=mode)
        engine = _CACHED_CRNN_ENGINES[mode]
        if os.path.exists(engine.checkpoint_path):
            for crop in line_crops:
                res = engine.recognize(crop)
                if res.text.strip():
                    trained_lines.append(res.text.strip())
                confs.append(float(res.confidence))
        else:
            flags.append(f"{mode}_crnn_checkpoint_missing")

    trained_text = "\n".join(trained_lines).strip()
    mean_conf = float(np.mean(confs)) if (confs and trained_text) else 0.0

    # 3. Confidence threshold check and fallback OCR
    engine_used = f"Trained CRNN ({mode})"
    final_text = trained_text
    final_conf = mean_conf

    if mean_conf < confidence_threshold or not trained_text:
        flags.append("fallback_triggered")
        tess_map = {
            "kannada": "kan",
            "tamil": "tam",
            "telugu": "tel",
            "arabic": "ara",
            "latin": "deu",
            "german": "deu",
            "devanagari": "hin",
        }
        tess_lang = tess_map.get(script_lower, "kan")
        if _CACHED_TESS_ENGINE is None:
            _CACHED_TESS_ENGINE = TesseractEngine()
        tess_engine = _CACHED_TESS_ENGINE

        tess_input = enhanced
        if tess_input.shape[0] < 60:
            tess_input = cv2.copyMakeBorder(tess_input, 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=255)
            tess_input = cv2.resize(tess_input, (tess_input.shape[1] * 2, tess_input.shape[0] * 2))
            psm_val = 7
        else:
            psm_val = 6

        tess_res = tess_engine.recognize(tess_input, lang=tess_lang, psm=psm_val)

        # Secondary multi-script fallback via OCRRouter when Tesseract misses lines or has <0.75 confidence
        router_res = None
        if not tess_res.text.strip() or tess_res.confidence < 0.75 or (enhanced.shape[0] > 80 and "\n" not in tess_res.text.strip()):
            try:
                if _CACHED_OCR_ROUTER is None:
                    _CACHED_OCR_ROUTER = OCRRouter()
                router_res = _CACHED_OCR_ROUTER.recognize(enhanced, mode="Auto", original_image=img)
            except Exception:
                router_res = None

        candidates = []
        if trained_text:
            candidates.append((mean_conf, trained_text, f"Trained CRNN ({mode})"))
        if tess_res.text.strip():
            candidates.append((tess_res.confidence, tess_res.text.strip(), f"Tesseract Fallback ({tess_lang})"))
        if router_res and router_res.text.strip():
            candidates.append((router_res.confidence, router_res.text.strip(), f"Fallback {router_res.engine}"))

        if candidates:
            best_c, best_t, best_e = max(candidates, key=lambda x: x[0])
            final_conf = best_c
            final_text = best_t
            engine_used = best_e
        else:
            final_conf = mean_conf
            final_text = trained_text
            engine_used = f"Trained CRNN ({mode})"

    # 4. Post-processing & Translation
    cleaned_text = clean_text_whitespace_and_punct(final_text)

    # Determine Unicode-verified script prior to lexicon correction
    u_counts = count_unicode_blocks(cleaned_text)
    verified_script = script_lower
    if u_counts.get("kannada", 0) > 0 and u_counts["kannada"] >= max(u_counts.get("tamil", 0), u_counts.get("telugu", 0)):
        verified_script = "kannada"
    elif u_counts.get("tamil", 0) > 0 and u_counts["tamil"] > u_counts.get("kannada", 0):
        verified_script = "tamil"
    elif u_counts.get("telugu", 0) > 0 and u_counts["telugu"] > u_counts.get("kannada", 0):
        verified_script = "telugu"
    elif u_counts.get("arabic", 0) > 0:
        verified_script = "arabic"
    elif u_counts.get("latin", 0) > 0:
        verified_script = "german"

    # Conservative lexicon correction only when OCR confidence < 0.80 so valid inflections stay intact
    corrected_text = cleaned_text
    if final_conf < 0.80:
        corrector = LexiconCorrector(language=verified_script)
        corrected_text, n_corr = corrector.correct_text(cleaned_text, max_distance=1)
        if n_corr > 0:
            flags.append(f"lexicon_corrected_{n_corr}_tokens")

    # LangID fusion (fuses visual classifier, Unicode code points, lexicon hit-rate)
    fuser = LanguageIDFuser()
    fusion = fuser.fuse(
        visual_script=verified_script.capitalize() if verified_script != script_lower else raw_script,
        visual_confidence=float(script_pred.confidence),
        recognized_text=corrected_text,
    )
    final_language = fusion.language
    if fusion.dialect_note:
        flags.append(fusion.dialect_note)

    # Translate with NLLB-200 sentence-by-sentence with masking and drift check
    if _CACHED_TRANSLATOR is None:
        _CACHED_TRANSLATOR = ManuscriptTranslator()
    doc_report = _CACHED_TRANSLATOR.translate_document(
        text=corrected_text,
        source_language=final_language,
        drift_check=True,
    )
    english_translation = doc_report.full_english_text
    if doc_report.drift_flagged_count > 0:
        flags.append(f"meaning_drift_flagged_{doc_report.drift_flagged_count}_sentences")

    return {
        "language": final_language,
        "confidence": round(float(final_conf), 4),
        "recognized_text": corrected_text,
        "english_translation": english_translation,
        "flags": flags,
        "engine_used": engine_used,
    }

