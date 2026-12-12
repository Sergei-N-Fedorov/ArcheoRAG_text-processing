#!/usr/bin/env python3
"""Scanned PDF -> structured blocks.  Three independent stages:

  1. layout    : render PDF pages, detect typed regions (Docling layout model)
  2. ocr       : OCR every text region with Tesseract, symbol level (finds superscripts)
  3. structure : build final blocks (type, font size, bold/italic/caps, column, lines)

Usage (each stage reads the files written by the previous one):
  python doc_struct_pipeline.py layout    book.pdf --work out/book
  python doc_struct_pipeline.py ocr       --work out/book
  python doc_struct_pipeline.py structure --work out/book
  python doc_struct_pipeline.py all       book.pdf --work out/book

Colab setup:
!apt-get -qq install tesseract-ocr tesseract-ocr-rus libtesseract-dev libleptonica-dev
#!pip -q install docling docling-ibm-models 
!pip -q install tesserocr pypdfium2 opencv-python-headless

Check language data
!apt-get -qq install tesseract-ocr-rus
!find / -name "rus.traineddata" 2>/dev/null
"""
import argparse
import json
import re
import statistics as st
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------
# Shared definitions
# ----------------------------------------------------------------------------

# Docling layout labels (lower-cased) whose text we OCR
OCR_LABELS = {"text", "title", "section-header", "list-item",
              "page-header", "page-footer", "footnote", "caption"}

# Docling label -> output block type
TYPE_MAP = {
    "title": "title", 
    "section-header": "heading",
    "page-header": "header_footer", 
    "page-footer": "header_footer",
    "footnote": "footnote", 
    "text": "paragraph", 
    "list-item": "list_item",
    "caption": "caption", 
    "picture": "picture", 
    "table": "table",
    "formula": "formula",
}

SUP_UNICODE = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
SUP_CHARS = set("0123456789*†‡")          # characters allowed to be superscripts
PAGENUM_RE = re.compile(r"^[\s\-–—.]*\d{1,4}[\s\-–—.]*$")

ABSTRACT_RE = re.compile(r"^\s*(аннотация|резюме|abstract|summary)\b[\s.:—-]*", re.I)
KEYWORDS_RE = re.compile(r"^\s*(ключевые слова|keywords?)\b", re.I)

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def med(values, default=None):
    values = [v for v in values if v is not None]
    return st.median(values) if values else default


# ----------------------------------------------------------------------------
# Stage 1: layout detection
# ----------------------------------------------------------------------------

def stage_layout(pdf, work, dpi=200, threshold=0.4):
    import pypdfium2 as pdfium
    import torch
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

    # Docling layout model (DocLayNet classes incl. Section-header, Footnote...), loaded directly
    name = "docling-project/docling-layout-heron"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = RTDetrImageProcessor.from_pretrained(name)
    model = RTDetrV2ForObjectDetection.from_pretrained(name).to(device).eval()
    print("Model config: block labels: ", model.config.id2label)

    (work / "pages").mkdir(parents=True, exist_ok=True)
    (work / "layout").mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf))
    for i in range(len(doc)):
        img = doc[i].render(scale=dpi / 72).to_pil().convert("RGB")
        stem = f"{i + 1:05d}"
        img.save(work / "pages" / f"{stem}.png")

        with torch.no_grad():
            inputs = processor(images=[img], return_tensors="pt").to(device)
            outputs = model(**inputs)
        res = processor.post_process_object_detection(
            outputs, target_sizes=torch.tensor([img.size[::-1]]), threshold=threshold)[0]

        regions = [{
            "label": model.config.id2label[int(lab)].lower().replace(" ", "-"),
            "bbox": [round(float(v), 1) for v in box.tolist()],   # x0, y0, x1, y1
            "score": round(float(s), 3),
        } for s, lab, box in zip(res["scores"], res["labels"], res["boxes"])]

        write_json(work / "layout" / f"{stem}.json",
                   {"page": i + 1, "width": img.width, "height": img.height,
                    "dpi": dpi, "regions": regions})
        print(f"layout: page {i + 1}/{len(doc)}: {len(regions)} regions")


# ----------------------------------------------------------------------------
# Stage 2: OCR with symbol-level boxes
# ----------------------------------------------------------------------------

def slant_of(ink):
    """Dominant stroke slant (tan of angle) of a binary line image; italics ~0.2+."""
    h, w = ink.shape
    best, best_s = -1.0, 0.0
    for s in (0.0, 0.1, 0.2, 0.3):
        m = np.float32([[1, s, 0], [0, 1, 0]])      # x' = x + s*y (straightens right-leaning strokes)
        sheared = cv2.warpAffine(ink, m, (w + int(s * h) + 1, h))
        score = float((sheared.astype(np.float32).sum(axis=0) ** 2).sum())
        if score > best:
            best, best_s = score, s
    return best_s


def finish_line(syms, ink, off, dpi):
    """syms: list of (char, (l,t,r,b), conf, starts_word). Returns a line dict."""
    alpha = [s for s in syms if s[0].isalpha()] or syms
    heights = [s[1][3] - s[1][1] for s in alpha]
    ref_h = float(np.percentile(heights, 75))        # ~ascender/cap height of the line
    base = med([s[1][3] for s in alpha])             # baseline estimate (most letters have no descender)

    # Build text; mark superscript digits/symbols (small AND raised above baseline)
    text, in_sup = "", False
    for ch, (l, t, r, b), conf, new_word in syms:
        is_sup = (ch in "⁰¹²³⁴⁵⁶⁷⁸⁹" or
                  (ch in SUP_CHARS and (b - t) < 0.75 * ref_h and (base - b) > 0.15 * ref_h))
        ch = ch.translate(SUP_UNICODE)
        if in_sup and not is_sup:
            text += "</sup>"
        if is_sup and not in_sup:
            text += "<sup>"                          # superscript stays glued to the word
        elif new_word and text and not is_sup:
            text += " "
        text += ch
        in_sup = is_sup
    if in_sup:
        text += "</sup>"

    # Geometry and font evidence from the ink mask
    l = min(s[1][0] for s in syms); t = min(s[1][1] for s in syms)
    r = max(s[1][2] for s in syms); b = max(s[1][3] for s in syms)
    region = ink[t:b, l:r]
    stroke = slant = None
    if region.size and region.any():
        padded = cv2.copyMakeBorder(region, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dt = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
        stroke = float(4 * dt[padded > 0].mean() / ref_h)    # stroke width / char height
        if len(syms) >= 12:
            slant = slant_of(region)
    return {
        "bbox": [l + off[0], t + off[1], r + off[0], b + off[1]],
        "text": text,
        "ref_h": round(ref_h, 1),
        "size_pt": round(ref_h * 72 / dpi / 0.7, 1),         # rough: ascender height ~0.7 em
        "stroke": None if stroke is None else round(stroke, 3),
        "slant": slant,
        "conf": round(float(np.mean([s[2] for s in syms])), 1),
    }


def ocr_region(api, img, bbox, dpi, pad=4):
    from tesserocr import RIL
    l, t, r, b = [int(v) for v in bbox]
    l, t = max(l - pad, 0), max(t - pad, 0)
    r, b = min(r + pad, img.width), min(b + pad, img.height)
    crop = img.crop((l, t, r, b))
    gray = np.array(crop)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    api.SetImage(crop)
    api.Recognize()
    ri = api.GetIterator()
    if ri is None:
        return []
    lines, cur = [], []
    while True:
        try:
            ch = ri.GetUTF8Text(RIL.SYMBOL)
            box = ri.BoundingBox(RIL.SYMBOL)
        except RuntimeError:                      # symbol without text: skip it
            ch, box = None, None
        if ri.IsAtBeginningOf(RIL.TEXTLINE) and cur:
            lines.append(finish_line(cur, ink, (l, t), dpi))
            cur = []
        if ch and ch.strip() and box:
            cur.append((ch.strip(), box, ri.Confidence(RIL.SYMBOL), ri.IsAtBeginningOf(RIL.WORD)))
        if not ri.Next(RIL.SYMBOL):
            break
    if cur:
        lines.append(finish_line(cur, ink, (l, t), dpi))
    return lines


def find_tessdata(lang):
    """Locate the tessdata folder that contains the first requested language."""
    import glob, os
    first = lang.split("+")[0]
    env = os.environ.get("TESSDATA_PREFIX")
    # (in Colab: /usr/share/tesseract-ocr/5/tessdata/rus.traineddata)
    cands = ([env, os.path.join(env, "tessdata")] if env else []) \
        + glob.glob("/usr/share/tesseract-ocr/*/tessdata") \
        + ["/usr/share/tessdata", "/usr/local/share/tessdata"]
    for p in cands:
        if os.path.exists(os.path.join(p, first + ".traineddata")):
            return p
    raise RuntimeError(f"{first}.traineddata not found; install tesseract-ocr-{first} "
                       f"or pass the folder explicitly")


def stage_ocr(work, lang="rus", tessdata=None):
    from tesserocr import PyTessBaseAPI, PSM
    (work / "ocr").mkdir(exist_ok=True)
    tessdata = tessdata or find_tessdata(lang)
    print("tessdata:", tessdata)
    with PyTessBaseAPI(path=tessdata, lang=lang, psm=PSM.SINGLE_BLOCK) as api:
        for lp in sorted((work / "layout").glob("*.json")):
            out = work / "ocr" / lp.name
            if out.exists():                      # resume after an interrupted run
                continue
            page = read_json(lp)
            img = Image.open(work / "pages" / f"{lp.stem}.png").convert("L")
            for reg in page["regions"]:
                if reg["label"] in OCR_LABELS:
                    try:
                        reg["lines"] = ocr_region(api, img, reg["bbox"], page["dpi"])
                    except RuntimeError as e:
                        print(f"ocr: page {page['page']} region {reg['bbox']} failed: {e}")
                        reg["lines"] = []
            write_json(out, page)
            print(f"ocr: page {page['page']}")


# ----------------------------------------------------------------------------
# Stage 3: structure
# ----------------------------------------------------------------------------

def join_lines(texts):
    """Join OCR lines; glue words hyphenated at the line end."""
    out = texts[0]
    for t in texts[1:]:
        if re.search(r"\w-$", out) and t[:1].islower():
            out = out[:-1] + t
        else:
            out += " " + t
    return out


FN_START = re.compile(r"^(<sup>|[*†‡])")           # a footnote line starting with a marker
SHORT_FILL = 0.75                                  # last line shorter than 75% of the text width = "short"


def region_margins(pg, reg):
    """Left/right text margins from regions that overlap this one horizontally (same column).
    Left: regions with the same label. Right: same label or body text, whichever reaches further,
    so a short footnote block still gets the real column width."""
    l0, r0 = reg["bbox"][0], reg["bbox"][2]
    xs0, xs1, body1 = [], [], []
    for o in pg["regions"]:
        if o["label"] not in (reg["label"], "text") or not o.get("lines"):
            continue
        ov = min(r0, o["bbox"][2]) - max(l0, o["bbox"][0])
        if ov > 0.5 * min(r0 - l0, o["bbox"][2] - o["bbox"][0]):
            if o["label"] == reg["label"]:
                xs0 += [l["bbox"][0] for l in o["lines"]]
                xs1 += [l["bbox"][2] for l in o["lines"]]
            if o["label"] == "text":
                body1 += [l["bbox"][2] for l in o["lines"]]
    right = max(float(np.percentile(xs1, 90)), float(np.percentile(body1, 90)) if body1 else 0.0)
    return float(np.percentile(xs0, 10)), right


def split_paragraphs(lines, left, footnote=False):
    """Start a new paragraph (or footnote) at lines with a first-line indent
    (footnotes: also at lines starting with a marker)."""
    groups = [[lines[0]]]
    for l in lines[1:]:
        new = l["bbox"][0] - left > 0.8 * l["ref_h"] or (footnote and FN_START.match(l["text"]))
        if new:
            groups.append([l])
        else:
            groups[-1].append(l)
    return groups


def build_block(page, reg, btype, lines, body_stroke, margins=None):
    lines = [l for l in lines if l["text"].strip()]
    b = {"page": page["page"], "type": btype, "label": reg["label"], "score": reg["score"],
         "bbox": reg["bbox"], "text": "", "font_size_pt": None,
         "bold": None, "italic": None, "all_caps": None, "_ys": []}
    if not lines:
        return b                                    # picture / table / empty
    b["bbox"] = [min(l["bbox"][0] for l in lines), min(l["bbox"][1] for l in lines),
                 max(l["bbox"][2] for l in lines), max(l["bbox"][3] for l in lines)]
    b["text"] = join_lines([l["text"] for l in lines])
    if margins and btype in ("paragraph", "footnote", "list_item"):
            left, right = margins
            first, last = lines[0], lines[-1]
            b["indent"] = bool(first["bbox"][0] - left > 0.8 * first["ref_h"])     # red line
            b["last_line_fill"] = round(min((last["bbox"][2] - left) / max(right - left, 1), 1.0), 2)
            b["last_line_short"] = b["last_line_fill"] < SHORT_FILL
    b["font_size_pt"] = round(med([l["size_pt"] for l in lines]), 1)
    stroke = med([l["stroke"] for l in lines])
    b["bold"] = bool(stroke and body_stroke and stroke > 1.25 * body_stroke)
    slants = [l["slant"] for l in lines if l["slant"] is not None]
    b["italic"] = bool(slants and np.mean([s >= 0.2 for s in slants]) > 0.5)
    letters = [c for c in re.sub(r"<[^>]+>", "", b["text"]) if c.isalpha()]
    b["all_caps"] = len(letters) >= 3 and all(c.isupper() for c in letters)
    b["_ys"] = [(l["bbox"][1] + l["bbox"][3]) / 2 for l in lines]

    plain = re.sub(r"<[^>]+>", "", b["text"])
    if btype == "header_footer" and PAGENUM_RE.match(plain):
        b["type"] = "page_number"
    if btype == "footnote":                         # split marker from footnote text
        m = re.match(r"^\s*<sup>(.*?)</sup>\s*", b["text"]) or re.match(r"^\s*(\d{1,3}|[*†‡])\s+", b["text"])
        if m:
            b["marker"], b["text"] = m.group(1), b["text"][m.end():]
    else:
        refs = re.findall(r"<sup>(.*?)</sup>", b["text"])
        if refs:
            b["footnote_refs"] = refs
    return b


def assign_columns_and_lines(blocks, page_w):
    """Column number (0 = spanning/running), reading order, line ranges per column."""
    wide = lambda b: b["bbox"][2] - b["bbox"][0] >= 0.55 * page_w
    cx = lambda b: (b["bbox"][0] + b["bbox"][2]) / 2
    nl = sum(1 for b in blocks if not wide(b) and cx(b) < page_w / 2)
    nr = sum(1 for b in blocks if not wide(b) and cx(b) >= page_w / 2)
    two_cols = nl >= 2 and nr >= 2
    for b in blocks:
        if not two_cols:
            b["column"] = 1
        elif wide(b) or b["type"] in ("header_footer", "page_number"):
            b["column"] = 0
        else:
            b["column"] = 1 if cx(b) < page_w / 2 else 2

    # Reading order: spanning blocks split the page into bands; inside a band left col then right col
    group, keyed = 0, []
    for b in sorted(blocks, key=lambda b: b["bbox"][1]):
        if b["column"] == 0:
            group += 1
            keyed.append(((group, 0, b["bbox"][1]), b))
            group += 1
        else:
            keyed.append(((group, b["column"], b["bbox"][1]), b))
    blocks[:] = [b for _, b in sorted(keyed, key=lambda k: k[0])]

    # Line numbers: all text lines of a column sorted by y, numbered from 1
    for col in {b["column"] for b in blocks}:
        items = sorted((y, i) for i, b in enumerate(blocks) if b["column"] == col for y in b["_ys"])
        ranks = {}
        for n, (_, i) in enumerate(items, 1):
            ranks.setdefault(i, []).append(n)
        for i, rs in ranks.items():
            blocks[i]["line_from"], blocks[i]["line_to"] = min(rs), max(rs)


def stage_structure(work):
    pages = [read_json(p) for p in sorted((work / "ocr").glob("*.json"))]

    # Document-level body-text statistic: bold = noticeably thicker strokes than body text
    body = [l["stroke"] for pg in pages for r in pg["regions"] if r["label"] == "text"
            for l in r.get("lines", []) if l["stroke"]]
    body_stroke = med(body)

    all_blocks = []
    for pg in pages:
        blocks = []
        for reg in pg["regions"]:
            btype = TYPE_MAP.get(reg["label"], "other")
            lines = reg.get("lines", [])
            margins = region_margins(pg, reg) if lines else None
            if lines and btype in ("paragraph", "footnote"):
                groups = split_paragraphs(lines, margins[0], btype == "footnote")
            else:
                groups = [lines]
            for g in groups:
                blocks.append(build_block(pg, reg, btype, g, body_stroke, margins))
        assign_columns_and_lines(blocks, pg["width"])
        all_blocks.extend(blocks)

    # Identify abstracts
    
    in_abs = False
    for b in all_blocks:
        if b["type"] in ("heading", "title"):
            in_abs = bool(ABSTRACT_RE.match(b["text"]))
            if in_abs:
                b["type"] = "abstract_heading"      # also keeps it out of heading levels
        elif b["type"] == "paragraph":
            if KEYWORDS_RE.match(b["text"]):
                b["type"], in_abs = "keywords", False
            elif ABSTRACT_RE.match(b["text"]) or in_abs:
                b["type"], in_abs = "abstract", True

    # Heading levels: distinct (size, caps, bold) styles ranked from most to least prominent
    heads = [b for b in all_blocks if b["type"] == "heading"]
    style = lambda b: (round(b["font_size_pt"] or 0), bool(b["all_caps"]), bool(b["bold"]))
    ranked = sorted({style(b) for b in heads}, reverse=True)
    for b in heads:
        b["heading_level_by_style"] = ranked.index(style(b)) + 1
        m = re.match(r"^\s*(\d+(?:\.\d+)*)\.?\s", b["text"])
        if m:
            b["heading_level_by_numbering"] = m.group(1).count(".") + 1

    for b in all_blocks:
        b.pop("_ys", None)
    write_json(work / "blocks.json", all_blocks)
    print(f"structure: {len(all_blocks)} blocks -> {work / 'blocks.json'}")


# ----------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["layout", "ocr", "structure", "all"])
    ap.add_argument("pdf", nargs="?")
    ap.add_argument("--work", default="out")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--lang", default="rus")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)

    if a.stage in ("layout", "all"):
        stage_layout(a.pdf, work, a.dpi)
    if a.stage in ("ocr", "all"):
        stage_ocr(work, a.lang)
    if a.stage in ("structure", "all"):
        stage_structure(work)
