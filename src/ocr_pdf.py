import re
from pathlib import Path
from PIL import Image
from pypdf import PdfReader

from state_store import PipelineStateStore

try:
    import pypdfium2 as pdfium
    import pytesseract

    HAS_OCR = True
except ImportError:
    HAS_OCR = False


def is_text_readable(text: str, min_alpha_chars: int = 25, max_weird_ratio: float = 0.25) -> bool:
    """Heuristically detect garbled encoding / broken font maps in extracted PDF text."""
    if not text:
        return False

    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < min_alpha_chars:
        return False

    # Replacement char or private-use Unicode glyphs are classic signs of broken PDF font maps
    if "\ufffd" in cleaned:
        return False
    private_use_count = sum(1 for ch in cleaned if "\ue000" <= ch <= "\uf8ff")
    if private_use_count > 0:
        return False

    letters = [ch for ch in cleaned if ch.isalpha()]
    if len(letters) < min_alpha_chars:
        return False

    # Count characters outside standard Latin, Cyrillic, digits, common punctuation, and spaces
    weird_chars = 0
    non_space = 0
    for ch in cleaned:
        if ch.isspace():
            continue
        non_space += 1
        code = ord(ch)
        is_latin = (0x0041 <= code <= 0x007A) or (0x00C0 <= code <= 0x024F)
        is_cyrillic = 0x0400 <= code <= 0x052F
        is_digit = ch.isdigit()
        is_common_punct = ch in ".,;:!?\"'()-–—/\\+*=<>[]{}%№@#&"
        if not (is_latin or is_cyrillic or is_digit or is_common_punct):
            weird_chars += 1

    if non_space == 0:
        return False

    if (weird_chars / non_space) > max_weird_ratio:
        return False

    # Check word lengths: broken spacing/encoding often produces giant runs or single-char spam
    words = re.findall(r"[A-Za-zА-Яа-яЁё]+", cleaned)
    if not words:
        return False
    avg_word_len = sum(len(w) for w in words) / len(words)
    if avg_word_len < 2.2 or avg_word_len > 18.0:
        return False

    return True


def extract_page_text(
    pdf_path: Path,
    reader: PdfReader,
    page_idx: int,
    store: PipelineStateStore,
    doc_key: str,
    max_chars: int = 4000,
    min_native_chars: int = 30,
    ocr_lang: str = "rus",  # rus+eng
    ocr_dpi: int = 200,
) -> str:
    """Return cached or native PDF text layer; run OCR when native text is missing/sparse."""
    cached = store.get_page_text_cached(doc_key, page_idx)
    if cached is not None:
        return cached[:max_chars]

    native_text = reader.pages[page_idx].extract_text() or ""
    cleaned_native = re.sub(r"\s+", " ", native_text).strip()
    if len(cleaned_native) >= min_native_chars and is_text_readable(native_text, min_alpha_chars=min_native_chars):
        normalized = re.sub(r"\n{3,}", "\n\n", native_text).strip()
        store.set_page_text_cached(doc_key, page_idx, normalized)
        return normalized[:max_chars]

    if not HAS_OCR:
        store.set_page_text_cached(doc_key, page_idx, "")
        return ""

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = doc[page_idx]
        bitmap = page.render(scale=ocr_dpi / 72.0)
        pil_image: Image.Image = bitmap.to_pil()
        ocr_text = pytesseract.image_to_string(pil_image, lang=ocr_lang) or ""
    finally:
        doc.close()

    normalized_ocr = re.sub(r"\n{3,}", "\n\n", ocr_text).strip()
    store.set_page_text_cached(doc_key, page_idx, normalized_ocr)
    return normalized_ocr[:max_chars]