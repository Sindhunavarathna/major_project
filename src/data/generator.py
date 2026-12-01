"""Synthetic handwriting generator with realistic manuscript artifacts.

Generates realistic manuscript word and line image patches for:
- Kannada, Tamil, Telugu, German (Latin), and Arabic
Augmentations:
- Affine rotation (-12 to +12 deg) and elastic shearing
- Morphological ink bleed / stroke thickening / thinning
- Parchment paper texture, grain, and fiber speckles
- Randomized water/ink stains and edge degradation
- 4-point perspective warp distortion
"""

import math
import os
import random
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


# Authentic high-frequency vocabulary per language
CORPORA: Dict[str, List[str]] = {
    "kannada": [
        "ಕನ್ನಡ", "ನಮಸ್ಕಾರ", "ಪುಸ್ತಕ", "ಶಾಲೆ", "ಇತಿಹಾಸ", "ವಿದ್ಯಾರ್ಥಿ", "ಭಾರತ",
        "ಮನುಷ್ಯ", "ಧರ್ಮ", "ಶಾಂತಿ", "ಸಾಹಿತ್ಯ", "ಕಲೆ", "ಪ್ರೀತಿ", "ಜೀವನ", "ಜ್ಞಾನ",
        "ಕೃಪೆ", "ಬರಹ", "ಲಿಪಿ", "ಹಸ್ತಪ್ರತಿ", "ಸಂಸ್ಕೃತಿ", "ಭಾಷೆ", "ರಾಜ್ಯ", "ಜನರು",
        "ದೇಶ", "ಲೋಕ", "ದೇವ", "ಗುರು", "ಸತ್ಯ", "ಕಾವ್ಯ", "ಕವನ", "ಕಥೆ", "ಹಾಡು",
        "ಬೆಳಕು", "ಗಾಳಿ", "ನೀರು", "ಭೂಮಿ", "ಆಕಾಶ", "ಕಣ್ಣು", "ಮನಸ್ಸು", "ಹೃದಯ",
        "ಇಂದು", "ನಾಳೆ", "ನಿನ್ನೆ", "ಹವಾಮಾನ", "ತುಂಬಾ", "ಚೆನ್ನಾಗಿದೆ", "ಒಳ್ಳೆಯದು", "ಬಹಳ",
        "ದಿನ", "ರಾತ್ರಿ", "ಬೆಳಗ್ಗೆ", "ಸಂಜೆ", "ಮಳೆ", "ಬಿಸಿಲು", "ಸಂತೋಷ", "ಧನ್ಯವಾದ",
        "ಹೌದು", "ಇಲ್ಲ", "ನಾನು", "ನೀವು", "ನಮ್ಮ", "ನಿಮ್ಮ", "ಇದು", "ಅದು", "ಇಲ್ಲಿ", "ಅಲ್ಲಿ",
        "ಮನೆ", "ಕೆಲಸ", "ಸಮಯ", "ಊರು", "ನಗರ", "ಗ್ರಾಮ", "ಹೆಸರು", "ಮಾತು", "ವಿಷಯ",
        "ದಯವಿಟ್ಟು", "ನನಗೆ", "ಕೊಡಿ", "ತೆಗೆದುಕೊಳ್ಳಿ", "ಬನ್ನಿ", "ಹೋಗಿ", "ತಿನ್ನಿ", "ಕುಡಿಯಿರಿ",
    ],
    "tamil": [
        "தமிழ்", "வணக்கம்", "புத்தகம்", "பள்ளி", "வரலாறு", "மாணவன்", "பாரதம்",
        "மனிதன்", "அறம்", "அமைதி", "இலக்கியம்", "கலை", "அன்பு", "வாழ்க்கை", "அறிவு",
        "எழுத்து", "சுவடி", "பண்பாடு", "மொழி", "நாடு", "மக்கள்", "உலகம்", "இறைவன்",
        "ஆசான்", "உண்மை", "கவிதை", "பாடல்", "கதை", "ஒளி", "காற்று", "நீர்",
        "நிலம்", "வானம்", "கண்", "மனம்", "இதயம்", "வெற்றி", "நம்பிக்கை", "காலம்",
        "இன்று", "நாளை", "நேற்று", "வானிலை", "மிகவும்", "நன்றாக", "மகிழ்ச்சி", "நன்றி",
        "நான்", "நீங்கள்", "இது", "அது", "இங்கே", "அங்கே", "வீடு", "வேலை", "நேரம்",
        "தயவுசெய்து", "எனக்கு", "தண்ணீர்", "கொடுங்கள்",
    ],
    "telugu": [
        "తెలుగు", "నమస్కారం", "పుస్తకం", "పాఠశాల", "చరిత్ర", "విద్యార్థి", "భారతం",
        "మానవుడు", "ధర్మం", "శాంతి", "సాహిత్యం", "కళ", "ప్రేమ", "జీవితం", "జ్ఞానం",
        "రాత", "లిపి", "తాళపత్రం", "సంస్కృతి", "భాష", "రాష్ట్రం", "ప్రజలు", "దేశం",
        "లోకం", "దేవుడు", "గురువు", "సత్యం", "కావ్యం", "కవిత", "కథ", "పాట",
        "వెలుగు", "గాలి", "నీరు", "భూమి", "ఆకాశం", "కన్ను", "మనస్సు", "హృదయం",
        "ఈరోజు", "రోజు", "రేపు", "నిన్న", "వాతావరణం", "చాలా", "బాగుంది", "మంచిది", "సంతోషం",
        "ధన్యవాదాలు", "నేను", "మీరు", "ఇది", "అది", "ఇక్కడ", "అక్కడ", "ఇల్లు", "పని",
        "దయచేసి", "నాకు", "నీళ్ళు", "ఇవ్వండి", "మంచి",
    ],
    "german": [
        "Handschrift", "Wahrheit", "Wissen", "Geschichte", "Menschheit", "Weisheit",
        "Jahrhundert", "Kaiser", "Koenig", "Reich", "Stadt", "Kloster", "Bibliothek",
        "Urkunde", "Schreiber", "Gedanke", "Freiheit", "Gerechtigkeit", "Frieden",
        "Morgen", "Abend", "Sonne", "Mond", "Erde", "Himmel", "Wasser", "Feuer",
        "Leben", "Liebe", "Hoffnung", "Glaube", "Gemuet", "Sprache", "Woerter",
        "Heute", "ist", "das", "Wetter", "sehr", "gut", "Bitte", "geben", "Sie", "mir",
        "und", "der", "die", "eine", "ein", "nicht", "auch", "wie", "mit", "für",
    ],
    "arabic": [
        "المخطوطات", "التاريخ", "الحكمة", "العلم", "العدل", "السلام", "الكتاب",
        "القلم", "المعرفة", "الإنسان", "الحياة", "الأدب", "الشعر", "البلاد",
        "الشعب", "الزمان", "النور", "القلب", "الأمل", "الوفاء", "الصدق", "الرحمة",
        "القرآن", "المدرسة", "الأستاذ", "الجمال", "الفكر", "الصبر", "الإيمان",
    ],
    "english": [
        "please", "give", "me", "water", "today", "weather", "very", "good", "nice",
        "hello", "thank", "you", "name", "ancient", "manuscript", "history", "book",
        "house", "work", "time", "morning", "evening", "night", "happy", "peace",
        "knowledge", "wisdom", "truth", "library", "school", "language", "letter",
    ],
}


def get_fonts_for_language(language: str, size: int = 32) -> List[ImageFont.ImageFont]:
    """Return available authentic fonts for the given language across Windows and Linux/Colab."""
    import glob
    lang_lower = language.lower()
    candidate_paths: List[str] = []

    if lang_lower == "kannada":
        candidate_paths.extend([
            r"C:\Windows\Fonts\Nirmala.ttc",
            r"C:\Windows\Fonts\Tunga.ttf",
            r"C:\Windows\Fonts\ARIALUNI.ttf",
        ])
        candidate_paths.extend(sorted(glob.glob("/usr/share/fonts/**/*Kannada*.tt*", recursive=True)))
    elif lang_lower == "tamil":
        candidate_paths.extend([
            r"C:\Windows\Fonts\Nirmala.ttc",
            r"C:\Windows\Fonts\Latha.ttf",
            r"C:\Windows\Fonts\ARIALUNI.ttf",
        ])
        candidate_paths.extend(sorted(glob.glob("/usr/share/fonts/**/*Tamil*.tt*", recursive=True)))
    elif lang_lower == "telugu":
        candidate_paths.extend([
            r"C:\Windows\Fonts\Nirmala.ttc",
            r"C:\Windows\Fonts\Gautami.ttf",
            r"C:\Windows\Fonts\ARIALUNI.ttf",
        ])
        candidate_paths.extend(sorted(glob.glob("/usr/share/fonts/**/*Telugu*.tt*", recursive=True)))
    elif lang_lower == "arabic":
        candidate_paths.extend([
            r"C:\Windows\Fonts\tahoma.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
        ])
        candidate_paths.extend(sorted(glob.glob("/usr/share/fonts/**/*Arabic*.tt*", recursive=True)))
    else:  # german / latin / english
        candidate_paths.extend([
            r"C:\Windows\Fonts\segoepr.ttf",   # Segoe Print (cursive style)
            r"C:\Windows\Fonts\segoesc.ttf",   # Segoe Script
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\times.ttf",
        ])
        candidate_paths.extend(sorted(glob.glob("/usr/share/fonts/**/NotoSerif*.tt*", recursive=True)))
        candidate_paths.extend(sorted(glob.glob("/usr/share/fonts/**/NotoSans-Regular*.tt*", recursive=True)))
        candidate_paths.extend(sorted(glob.glob("/usr/share/fonts/**/DejaVuSans*.tt*", recursive=True)))

    fonts: List[ImageFont.ImageFont] = []
    seen = set()
    for cp in candidate_paths:
        if cp not in seen and os.path.exists(cp):
            seen.add(cp)
            try:
                fonts.append(ImageFont.truetype(cp, size))
            except Exception:
                continue

    if not fonts:
        fonts.append(ImageFont.load_default())
    return fonts


def generate_parchment_background(width: int, height: int) -> np.ndarray:
    """Create authentic historical parchment with fiber noise and color tint."""
    # Base warm antique tone (cream/yellowed parchment: H=25-35, S=20-50, V=220-250)
    base_color = np.array([
        random.randint(220, 248),  # B
        random.randint(235, 252),  # G
        random.randint(245, 255),  # R
    ], dtype=np.uint8)

    bg = np.full((height, width, 3), base_color, dtype=np.uint8)

    # 1. Subtle fiber noise
    noise = np.random.normal(0, random.uniform(3.0, 7.0), (height, width, 3))
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 2. Random vignette / aged edges
    y_coords, x_coords = np.ogrid[:height, :width]
    center_y, center_x = height / 2.0, width / 2.0
    dist_sq = ((x_coords - center_x) / (width / 2.0)) ** 2 + ((y_coords - center_y) / (height / 2.0)) ** 2
    vignette = np.clip(1.0 - 0.12 * dist_sq, 0.75, 1.0)[:, :, np.newaxis]
    bg = np.clip(bg.astype(np.float32) * vignette, 0, 255).astype(np.uint8)

    return bg


def apply_ink_bleed_and_aging(img_bgr: np.ndarray) -> np.ndarray:
    """Simulate physical ink bleed, variable pen pressure, and blur."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    # 1. Stroke width variation (dilations thicken ink, erosions thin it)
    stroke_op = random.random()
    if stroke_op < 0.25:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        out = cv2.erode(out, kernel, iterations=1)
    elif stroke_op < 0.45:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        out = cv2.dilate(out, kernel, iterations=1)

    # 2. Ink bleed / subtle blur
    if random.random() < 0.50:
        k = random.choice([3, 5])
        sigma = random.uniform(0.3, 0.8)
        out = cv2.GaussianBlur(out, (k, k), sigmaX=sigma)

    # 3. Random small stain or ink blotch (15% probability)
    if random.random() < 0.15:
        sx = random.randint(10, max(11, w - 10))
        sy = random.randint(5, max(6, h - 5))
        s_radius = random.randint(3, 8)
        color = (random.randint(160, 200), random.randint(180, 210), random.randint(190, 220))
        cv2.circle(out, (sx, sy), s_radius, color, -1)

    return out


def apply_perspective_and_affine(img_bgr: np.ndarray, max_angle: float = 8.0) -> np.ndarray:
    """Apply slight rotation, shear, and 4-point perspective warp."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    # 1. Rotation and shear
    angle = random.uniform(-max_angle, max_angle)
    shear = random.uniform(-0.06, 0.06)
    scale = random.uniform(0.96, 1.04)
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    m[0, 1] += shear
    out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 2. Gentle perspective distortion (30% probability)
    if random.random() < 0.30:
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        dx1, dy1 = random.uniform(-3, 3), random.uniform(-2, 2)
        dx2, dy2 = random.uniform(-3, 3), random.uniform(-2, 2)
        dx3, dy3 = random.uniform(-3, 3), random.uniform(-2, 2)
        dx4, dy4 = random.uniform(-3, 3), random.uniform(-2, 2)
        pts2 = np.float32([
            [dx1, dy1],
            [w + dx2, dy2],
            [dx3, h + dy3],
            [w + dx4, h + dy4],
        ])
        p_matrix = cv2.getPerspectiveTransform(pts1, pts2)
        out = cv2.warpPerspective(out, p_matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return out


class SyntheticManuscriptGenerator:
    """Generates synthetic word and line patches across all 5 target languages."""

    def __init__(self, target_height: int = 32, max_width: int = 384):
        self.target_height = target_height
        self.max_width = max_width

    def render_word_sample(
        self,
        text: str,
        language: str,
        font_size: int = 28,
    ) -> Tuple[np.ndarray, str]:
        """Render a single word or short phrase with realistic manuscript styling."""
        fonts = get_fonts_for_language(language, size=font_size)
        font = random.choice(fonts)

        # Estimate canvas size
        temp_img = Image.new("RGB", (10, 10))
        temp_draw = ImageDraw.Draw(temp_img)
        bbox = temp_draw.textbbox((0, 0), text, font=font)
        text_w = max(20, bbox[2] - bbox[0] + 30)
        text_h = max(24, bbox[3] - bbox[1] + 20)

        # Generate parchment background
        bg_np = generate_parchment_background(text_w, text_h)
        pil_img = Image.fromarray(bg_np)
        draw = ImageDraw.Draw(pil_img)

        # Antique ink color (brownish/black: R=20-60, G=15-50, B=10-45)
        ink_color = (
            random.randint(15, 60),
            random.randint(15, 55),
            random.randint(15, 60),
        )

        # Draw text with slight jitter
        ox = random.randint(10, 16)
        oy = random.randint(6, 12)
        draw.text((ox, oy), text, fill=ink_color, font=font)

        arr = np.array(pil_img)
        arr = apply_ink_bleed_and_aging(arr)
        arr = apply_perspective_and_affine(arr)

        # Resize to fixed target height preserving aspect ratio
        h, w = arr.shape[:2]
        new_w = max(16, int(w * (self.target_height / float(h))))
        if new_w > self.max_width:
            new_w = self.max_width
        resized = cv2.resize(arr, (new_w, self.target_height), interpolation=cv2.INTER_AREA)

        # Canvas padding to max_width
        canvas = np.full((self.target_height, self.max_width, 3), 245, dtype=np.uint8)
        canvas[:, :new_w] = resized

        # Return grayscale single-channel patch for CRNN and label
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        return gray, text

    def generate_batch(
        self,
        language: str,
        n_samples: int = 100,
        seed: int = 42,
    ) -> List[Tuple[np.ndarray, str]]:
        """Generate a reproducible batch of synthetic text line patches."""
        random.seed(seed)
        np.random.seed(seed)
        corpus = CORPORA.get(language.lower(), ["Sample"])
        batch: List[Tuple[np.ndarray, str]] = []

        for i in range(n_samples):
            # 70% single word, 30% two-word combination
            word = random.choice(corpus)
            if random.random() < 0.30 and len(corpus) > 1:
                word = f"{word} {random.choice(corpus)}"
            patch, label = self.render_word_sample(word, language=language)
            batch.append((patch, label))

        return batch
