"""
OCR module using Tesseract (via pytesseract + Pillow) to extract readable text
from uploaded PNG, JPG, and JPEG images prior to NLP sentiment classification.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

from PIL import Image, ImageOps, UnidentifiedImageError
import pytesseract

# Guard against decompression-bomb images
Image.MAX_IMAGE_PIXELS = 25_000_000


@dataclass
class OCRResult:
    extracted_text: str
    width: int
    height: int
    image_format: str
    mean_confidence: Optional[float]


def check_ocr_available() -> dict:
    """Verify Tesseract binary availability and version."""
    try:
        version = str(pytesseract.get_tesseract_version())
        return {"available": True, "engine": "tesseract", "version": version}
    except Exception as exc:
        return {
            "available": False,
            "engine": "tesseract",
            "version": None,
            "error": (
                "Tesseract OCR binary is not installed or not on PATH. "
                "Install with: sudo apt-get install tesseract-ocr (Linux) "
                "or brew install tesseract (macOS)."
            ),
            "detail": str(exc),
        }


def _clean_ocr_text(raw: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty).strip()


def extract_text_from_image(image_path: str) -> OCRResult:
    """
    Open an image safely, normalise orientation/contrast for OCR, and extract text.
    Raises ValueError if the image is invalid or contains no readable text.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError("Uploaded image file could not be found on disk.")

    try:
        with Image.open(image_path) as img:
            img_format = (img.format or "UNKNOWN").upper()
            if img_format not in {"PNG", "JPEG", "JPG"}:
                raise ValueError(
                    f"Unsupported image format '{img_format}'. Only PNG, JPG, and JPEG are accepted."
                )
            img = ImageOps.exif_transpose(img)
            width, height = img.size

            # Convert to RGB/grayscale and upscale very small text images for clearer OCR
            gray = img.convert("L")
            if min(width, height) < 400:
                scale = 2
                gray = gray.resize((width * scale, height * scale), Image.Resampling.LANCZOS)
            gray = ImageOps.autocontrast(gray)

            data = pytesseract.image_to_data(
                gray,
                lang="eng",
                config="--psm 6",
                output_type=pytesseract.Output.DICT,
            )
            words = [
                w.strip()
                for w, conf in zip(data.get("text", []), data.get("conf", []))
                if w and w.strip() and str(conf) != "-1"
            ]
            confs = [
                float(c)
                for w, c in zip(data.get("text", []), data.get("conf", []))
                if w and w.strip() and str(c) != "-1"
            ]
            raw_text = pytesseract.image_to_string(gray, lang="eng", config="--psm 6")
    except UnidentifiedImageError as exc:
        raise ValueError("Invalid or corrupted image file. Please upload a valid PNG or JPG image.") from exc
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR is not installed on the server. Install tesseract-ocr to enable image text extraction."
        ) from exc

    cleaned = _clean_ocr_text(raw_text)
    if not cleaned and words:
        cleaned = " ".join(words)

    # Require at least some alphabetic/alphanumeric readable content
    alpha_chars = re.findall(r"[A-Za-z]", cleaned)
    if len(alpha_chars) < 2:
        raise ValueError(
            "No readable English text was detected in this image. "
            "Upload a clearer image containing legible words or sentences."
        )

    mean_conf = round(sum(confs) / len(confs), 1) if confs else None
    return OCRResult(
        extracted_text=cleaned,
        width=width,
        height=height,
        image_format=img_format,
        mean_confidence=mean_conf,
    )
