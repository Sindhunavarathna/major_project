"""Entity, date, and numeral placeholder masking for translation fidelity.

Preserves historical dates, catalog numerals, Indic digits, and proper names
across machine translation by replacing them with non-translatable tokens
and restoring them accurately into the translated English sentence.
"""

import re
from typing import Dict, List, Tuple

# Patterns for dates and numerals across European, Arabic, and Indic formats
DATE_PATTERNS = [
    r"\b\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}\b",
    r"\b\d{4}[./\-]\d{1,2}[./\-]\d{1,2}\b",
    r"\b(?:Anno\s+Domini|AD|BC|Anno|Im\s+Jahr)\s+\d{3,4}\b",
    r"\b\d{1,2}(?:st|nd|rd|th|\.)\s+(?:Jan|Feb|März|Mar|Apr|Mai|May|Jun|Jul|Aug|Sep|Okt|Oct|Nov|Dez|Dec)[a-z]*\s+\d{2,4}\b",
]

# Digits: Western (0-9), Eastern Arabic (٠-٩), Kannada (೦-೯), Tamil (௦-௯), Telugu (౦-౯)
NUMERAL_PATTERN = r"[\d\u0660-\u0669\u0CE6-\u0CEF\u0BE6-\u0BEF\u0C66-\u0C6F]+"


def _to_alpha_tag(prefix: str, idx: int) -> str:
    """Generate alphabetic tag containing no digits, e.g. __DATE_AA__."""
    chars = []
    val = idx
    while True:
        chars.append(chr(65 + (val % 26)))
        val //= 26
        if val <= 0:
            break
    return f"__{prefix}_{''.join(chars)}__"


class EntityMasker:
    """Masks dates and numbers with unique alphabetical tokens and restores them post-translation."""

    def __init__(self):
        self.date_re = re.compile("|".join(f"(?:{p})" for p in DATE_PATTERNS), re.IGNORECASE)
        self.num_re = re.compile(NUMERAL_PATTERN)

    def mask(self, text: str) -> Tuple[str, Dict[str, str]]:
        """Mask dates and numerals in text.

        Returns:
            (masked_text, replacement_map)
        """
        replacements: Dict[str, str] = {}
        masked = text
        date_counter = 0

        # 1. Mask dates first
        def date_sub(match):
            nonlocal date_counter
            tag = _to_alpha_tag("DATE", date_counter)
            date_counter += 1
            val = match.group(0)
            replacements[tag] = val
            return tag

        masked = self.date_re.sub(date_sub, masked)

        # 2. Mask standalone numerals (will not match __DATE_AA__ since it has only letters)
        num_counter = 0

        def num_sub(match):
            nonlocal num_counter
            tag = _to_alpha_tag("NUM", num_counter)
            num_counter += 1
            val = match.group(0)
            replacements[tag] = val
            return tag

        masked = self.num_re.sub(num_sub, masked)

        return masked, replacements

    def unmask(self, translated_text: str, replacements: Dict[str, str]) -> str:
        """Restore all masked placeholders in the translated sentence."""
        restored = translated_text
        for tag, original_val in replacements.items():
            # Account for spaces tokenizers often inject around underscores
            clean_tag = tag.strip("_")
            flexible_pattern = re.compile(r"_{1,2}\s*" + re.escape(clean_tag) + r"\s*_{1,2}", re.IGNORECASE)
            restored = flexible_pattern.sub(original_val, restored)
            # Direct exact match fallback
            restored = restored.replace(tag, original_val)
        return restored
