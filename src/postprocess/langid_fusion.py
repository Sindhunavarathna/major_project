"""Multi-modal Language Identification Fusion.

Fuses:
1. Visual Script Classifier prediction and confidence
2. Unicode block character distributions from recognized text
3. Lexicon hit-rates from authentic language corpora
4. Specific dialect/script disambiguation (Urdu/Persian caveat for Arabic script; German vs English)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import unicodedata

from src.data.generator import CORPORA

# Specific Persian and Urdu character sets in Arabic Unicode block
PERSIAN_CHARS = {"پ", "چ", "ژ", "گ"}
URDU_CHARS = {"ٹ", "ڈ", "ڑ", "ے", "ں", "ھ"}
GERMAN_CHARS = {"ä", "ö", "ü", "Ä", "Ö", "Ü", "ß"}


@dataclass
class FusedLanguageID:
    """Final decision of multi-modal language identification."""
    language: str
    script: str
    confidence: float
    visual_script: str
    visual_confidence: float
    unicode_stats: Dict[str, float]
    lexicon_hit_rate: float
    dialect_note: Optional[str] = None


def count_unicode_blocks(text: str) -> Dict[str, int]:
    """Count character frequencies across script Unicode ranges."""
    counts = {
        "kannada": 0,
        "tamil": 0,
        "telugu": 0,
        "arabic": 0,
        "latin": 0,
        "devanagari": 0,
    }
    for ch in text:
        code = ord(ch)
        if 0x0C80 <= code <= 0x0CFF:
            counts["kannada"] += 1
        elif 0x0B80 <= code <= 0x0BFF:
            counts["tamil"] += 1
        elif 0x0C00 <= code <= 0x0C7F:
            counts["telugu"] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["arabic"] += 1
        elif 0x0900 <= code <= 0x097F:
            counts["devanagari"] += 1
        elif ('a' <= ch.lower() <= 'z') or ch in GERMAN_CHARS:
            counts["latin"] += 1

    return counts


def compute_lexicon_hit_rate(text: str, language: str) -> float:
    """Compute the fraction of transcribed tokens present in the target language lexicon."""
    lang = language.lower()
    lex = set(CORPORA.get(lang, []))
    if not lex:
        return 0.0

    words = text.split()
    if not words:
        return 0.0

    hits = sum(1 for w in words if unicodedata.normalize("NFC", w.strip()) in lex)
    return round(hits / float(len(words)), 4)


class LanguageIDFuser:
    """Fuses visual script classification with textual and linguistic evidence."""

    def fuse(
        self,
        visual_script: str,
        visual_confidence: float,
        recognized_text: str,
    ) -> FusedLanguageID:
        """Execute multi-modal language identification fusion."""
        text_clean = recognized_text.strip()
        u_counts = count_unicode_blocks(text_clean)
        total_chars = sum(u_counts.values())

        u_stats = {
            k: round(v / float(total_chars), 3) if total_chars > 0 else 0.0
            for k, v in u_counts.items()
        }

        # Determine dominant Unicode script
        dominant_unicode = max(u_counts.items(), key=lambda x: x[1])[0] if total_chars > 0 else visual_script.lower()
        dom_ratio = u_stats.get(dominant_unicode, 0.0)

        dialect_note = None
        target_lang = "Uncertain"
        final_script = visual_script

        if dominant_unicode == "arabic" or (total_chars > 0 and u_counts["arabic"] > 0):
            final_script = "Arabic"
            has_urdu = any(c in text_clean for c in URDU_CHARS)
            has_persian = any(c in text_clean for c in PERSIAN_CHARS)
            if has_urdu and has_persian:
                dialect_note = "Arabic script with both Urdu and Persian character markers"
                target_lang = "Arabic (Urdu/Persian script overlap)"
            elif has_urdu:
                dialect_note = "Arabic script with Urdu character markers"
                target_lang = "Arabic (Urdu characters detected)"
            elif has_persian:
                dialect_note = "Arabic script with Persian character markers"
                target_lang = "Arabic (Persian characters detected)"
            else:
                dialect_note = "Standard Arabic script"
                target_lang = "Arabic"

        elif dominant_unicode in ("kannada", "tamil", "telugu"):
            final_script = dominant_unicode.capitalize()
            target_lang = dominant_unicode.capitalize()

        elif dominant_unicode == "latin" or visual_script.lower() == "latin":
            final_script = "Latin"
            # Distinguish German vs English
            has_german_letters = any(c in text_clean for c in GERMAN_CHARS)
            german_hit = compute_lexicon_hit_rate(text_clean, "german")
            if has_german_letters or german_hit > 0.15:
                target_lang = "German"
            else:
                target_lang = "English"

        else:
            final_script = visual_script
            target_lang = visual_script

        # Lexicon hit rate for resolved language
        lex_hit = compute_lexicon_hit_rate(text_clean, target_lang)

        # Fused confidence score
        # 40% visual + 40% text unicode match + 20% lexicon
        fused_conf = 0.40 * visual_confidence + 0.40 * dom_ratio + 0.20 * min(1.0, lex_hit * 2.0)
        fused_conf = min(0.99, max(0.10, fused_conf))

        return FusedLanguageID(
            language=target_lang,
            script=final_script,
            confidence=round(fused_conf, 4),
            visual_script=visual_script,
            visual_confidence=visual_confidence,
            unicode_stats=u_stats,
            lexicon_hit_rate=lex_hit,
            dialect_note=dialect_note,
        )
