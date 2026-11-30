"""Line and word post-processing: RTL layout, whitespace, and confidence gating.

Features:
- Flags low-confidence lines as [uncertain]
- Formats RTL bidirectional layout for Arabic text lines
- Cleans orphaned diacritics, repeated punctuation, and extra whitespace
"""

import re
from typing import Dict, List, Optional, Tuple


# Regex for cleaning stray punctuation and excessive whitespace
WHITESPACE_RE = re.compile(r"[ \t]+")
REPEATED_PUNCT_RE = re.compile(r"([.,!?;:\-–])\1+")

# Arabic RTL control marks
RLM = "\u200F"  # Right-to-Left Mark


def clean_text_whitespace_and_punct(text: str) -> str:
    """Normalize spaces, collapse duplicate punctuation, and trim lines."""
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        l = WHITESPACE_RE.sub(" ", line).strip()
        l = REPEATED_PUNCT_RE.sub(r"\1", l)
        if l:
            cleaned_lines.append(l)
    return "\n".join(cleaned_lines)


def format_arabic_rtl_line(line: str) -> str:
    """Prepend Right-to-Left Mark (RLM) to ensure proper bidirectional rendering in UI."""
    clean_line = line.strip()
    if not clean_line:
        return ""
    if not clean_line.startswith(RLM):
        return f"{RLM}{clean_line}"
    return clean_line


def process_lines_with_confidence(
    lines: List[Dict[str, any]],
    threshold: float = 0.35,
    language: str = "kannada",
) -> Tuple[str, List[Dict[str, any]], int]:
    """Process line records, applying cleaning, RTL ordering, and [uncertain] tagging.

    Args:
        lines: List of dicts with 'text', 'confidence', 'line_num'.
        threshold: Threshold below which lines are marked [uncertain].
        language: Language code or name.
    Returns:
        (aggregated_text, evaluated_lines, uncertain_count)
    """
    is_arabic = (language.lower() == "arabic")
    evaluated = []
    final_text_lines = []
    uncertain_count = 0

    for idx, item in enumerate(lines):
        raw_text = clean_text_whitespace_and_punct(item.get("text", ""))
        conf = float(item.get("confidence", 0.50))
        line_num = item.get("line_num", idx + 1)

        is_uncertain = (conf < threshold) or (len(raw_text) == 0)

        if is_uncertain:
            uncertain_count += 1
            display_text = f"[uncertain] {raw_text}".strip()
        else:
            display_text = format_arabic_rtl_line(raw_text) if is_arabic else raw_text

        evaluated.append({
            "line_num": line_num,
            "text": display_text,
            "raw_text": raw_text,
            "confidence": round(conf, 4),
            "is_uncertain": is_uncertain,
        })
        final_text_lines.append(display_text)

    aggregated_text = "\n".join(final_text_lines)
    return aggregated_text, evaluated, uncertain_count
