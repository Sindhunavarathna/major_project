"""Character sets and CTC encoding/decoding for Indic, Arabic, and German.

All strings and characters are strictly NFC-normalized (unicodedata.normalize('NFC', text)).
Token 0 is reserved for CTC blank (<blank>).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union
import unicodedata
import torch


class OCRCharset:
    """Character vocabulary mapping characters to indices and decoding CTC sequences."""

    BLANK_TOKEN = "<blank>"
    BLANK_INDEX = 0

    def __init__(self, chars: Sequence[str], name: str = "custom"):
        self.name = name
        # Ensure NFC normalization and uniqueness
        norm_chars = []
        for c in chars:
            nc = unicodedata.normalize("NFC", c)
            if nc and nc not in norm_chars:
                norm_chars.append(nc)

        if self.BLANK_TOKEN not in norm_chars:
            norm_chars.insert(0, self.BLANK_TOKEN)
        elif norm_chars[0] != self.BLANK_TOKEN:
            norm_chars.remove(self.BLANK_TOKEN)
            norm_chars.insert(0, self.BLANK_TOKEN)

        self._chars = norm_chars
        self.char_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self._chars)}
        self.idx_to_char: Dict[int, str] = {i: c for i, c in enumerate(self._chars)}

    def __len__(self) -> int:
        return len(self._chars)

    @property
    def characters(self) -> List[str]:
        return list(self._chars)

    def encode(self, text: str) -> List[int]:
        """Convert string to list of integer token indices."""
        norm_text = unicodedata.normalize("NFC", text)
        return [self.char_to_idx[c] for c in norm_text if c in self.char_to_idx]

    def decode(self, indices: Sequence[int], collapse_repeats: bool = True, remove_blanks: bool = True) -> str:
        """Decode integer sequence into NFC-normalized text."""
        result: List[str] = []
        prev_idx = -1
        for idx in indices:
            if idx == prev_idx and collapse_repeats:
                continue
            prev_idx = idx
            if idx == self.BLANK_INDEX and remove_blanks:
                continue
            char = self.idx_to_char.get(idx, "")
            if char and char != self.BLANK_TOKEN:
                result.append(char)

        decoded = "".join(result)
        return unicodedata.normalize("NFC", decoded)

    def save(self, file_path: Union[str, Path]) -> None:
        """Persist charset JSON definition."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({
                "name": self.name,
                "blank_token": self.BLANK_TOKEN,
                "characters": self._chars,
            }, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> OCRCharset:
        """Load charset JSON definition."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(chars=data["characters"], name=data.get("name", "loaded"))


def build_indic_charset() -> OCRCharset:
    """Shared Indic Character Set covering Kannada, Tamil, and Telugu Unicode blocks."""
    chars = [OCRCharset.BLANK_TOKEN]
    # Punctuation & ASCII
    punct = [" ", ".", ",", "!", "?", "-", ":", ";", "'", '"', "(", ")", "/", "\\", "|"]
    chars.extend(punct)
    chars.extend([str(i) for i in range(10)])

    # Kannada (U+0C80 - U+0CFF)
    for code in range(0x0C80, 0x0D00):
        ch = chr(code)
        if ch.isprintable() and ch not in chars:
            chars.append(ch)

    # Tamil (U+0B80 - U+0BFF)
    for code in range(0x0B80, 0x0C00):
        ch = chr(code)
        if ch.isprintable() and ch not in chars:
            chars.append(ch)

    # Telugu (U+0C00 - U+0C7F)
    for code in range(0x0C00, 0x0C80):
        ch = chr(code)
        if ch.isprintable() and ch not in chars:
            chars.append(ch)

    return OCRCharset(chars=chars, name="indic_shared")


def build_arabic_charset() -> OCRCharset:
    """Arabic Character Set covering Arabic alphabet, numerals, and joining forms."""
    chars = [OCRCharset.BLANK_TOKEN]
    punct = [" ", ".", ",", "!", "?", "-", ":", ";", "،", "؛", "؟", "«", "»", "(", ")"]
    chars.extend(punct)

    # Arabic and Eastern Arabic digits
    chars.extend([str(i) for i in range(10)])
    chars.extend([chr(0x0660 + i) for i in range(10)])

    # Arabic main block (U+0600 - U+06FF)
    for code in range(0x0600, 0x0700):
        ch = chr(code)
        if ch.isprintable() and ch not in chars:
            chars.append(ch)

    return OCRCharset(chars=chars, name="arabic")


def build_german_charset() -> OCRCharset:
    """German/Latin Character Set with standard alphabet, umlauts, Eszett, and punctuation."""
    chars = [OCRCharset.BLANK_TOKEN]
    # ASCII printable
    for code in range(32, 127):
        chars.append(chr(code))

    # German Umlauts and Eszett (both uppercase and lowercase)
    german_specials = ["Ä", "Ö", "Ü", "ä", "ö", "ü", "ß", "«", "»", "„", "“", "”", "’"]
    for ch in german_specials:
        if ch not in chars:
            chars.append(ch)

    return OCRCharset(chars=chars, name="german_latin")
