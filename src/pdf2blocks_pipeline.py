#!/usr/bin/env python3
"""pdf2blocks_pipeline.py -- scanned scientific PDFs -> structured blocks (JSON).

Stages (each can be run separately, see cfg["stages"]; all files live in one folder per document):
  profile   : stage 0. PDF metadata, table of contents, scan/digital nature, native resolution,
              text layer extraction + quality verdict (the text layer is used for CONTROL only).
  layout    : stage 1. Render pages, detect typed regions (Docling layout model), then CONTROL
              the detector with our own ink geometry (nothing printed may stay outside regions),
              resolve overlapping regions.
  ocr       : stage 2. Tesseract on every text region, symbol level (detects superscripts).
  structure : stage 3. Paragraphs, columns, line ranges, font features, block ids, links
              (footnotes, citations, bibliography), flags for ambiguous blocks, final JSON.

Run it through run_pipeline.py (all parameters are set there).
Requirements (Colab):
  !apt-get -qq install tesseract-ocr tesseract-ocr-rus libtesseract-dev libleptonica-dev
  !pip -q install transformers torch tesserocr pypdfium2 opencv-python-headless pillow
"""
import hashlib
import json
import re
import shutil
import statistics as st
import time
import traceback
from pathlib import Path

import cv2  # OpenCV (Open Source Computer Vision Library), for image processing
import numpy as np
from PIL import Image, ImageFilter

PIPELINE_VERSION = "1.0"

# ============================================================================
# 0. CONFIGURATION DEFAULTS (override in run_pipeline.py)
# ============================================================================
DEFAULTS = {
    "input": [],                     # PDF files and/or folders (searched recursively)
    "output_dir": "out",             # one sub-folder per document is created here
    "stages": ["profile", "layout", "ocr", "structure"],
    "reuse_existing": True,          # skip pages/stages whose result files already exist
    "pages": None,                   # None = all pages, or a list of 1-based page numbers
    # --- rendering
    "render_dpi": "auto",            # "auto" = native scan dpi clamped to [min_dpi, max_dpi]; or a number
    "min_dpi": 200, "max_dpi": 300, "default_dpi": 300,   # default_dpi: used when no native dpi (digital PDF)
    # --- layout detector
    "detector_threshold": 0.3,       # lower = more regions, more duplicates (cleaned afterwards)
    "detector_blur": 0.0,            # Gaussian blur of the detector input only (try 1.0 for 1-bit scans)
    "coverage_check": True,          # our own ink geometry vs. detector regions
    # --- OCR
    "ocr_lang": "rus+eng",           # rus first; "+eng" adds Latin terms/names. Use "rus" if it hurts
    "tessdata": None,                # folder with *.traineddata; None = auto-detect
    "ocr_pad": 4,                    # pixels added around a region before OCR
    # --- quality control
    "low_conf_threshold": 70,        # block flagged when mean Tesseract confidence is lower
    # --- cleanup after a successful run
    "cleanup": {"page_images": False, "layout_json": False, "ocr_json": False, "textlayer": False},
}


# ============================================================================
# 1. RULES AND HEURISTICS  (everything here is tunable; the rest of the code just calls it)
# ============================================================================

# ---- layout-stage rules ----------------------------------------------------
NMS_IOU = 0.7              # two regions with IoU above this are the same object: keep the better one
MERGE_OVERLAP = 0.3        # same-label regions overlapping by > 30% of the smaller one are merged...
MERGE_MAX_GROWTH = 1.3     # ...if the bounding box is at most 1.3 x the union area (else they stay apart)
OVERLAP_FLAG = 0.1         # remaining overlaps above 10% of the smaller region are flagged in JSON
LITTLE_INK = 0.002         # text region with less ink than this (fraction of area) is suspicious
SMEAR_W, SMEAR_H = 0.8, 0.7    # run-length smearing distances, in units of the line pitch
MIN_BLOB_INK = 0.06        # uncovered blob must hold >= this x pitch^2 ink pixels (ignores specks)
RECOVERY_MIN_COVER = 0.3   # a recovered detector region must cover >= 30% of the missing blob


def guess_label_for_own_region(box, W, H, rules):
    """Label for ink found by our geometry check that the detector missed even after a retry.
    Crude position rules; stage 3 may correct page numbers using the OCR text."""
    cy = (box[1] + box[3]) / 2
    if cy > 0.9 * H:
        return "page-footer"
    if cy < 0.1 * H:
        return "page-header"
    for r in rules:                                   # a short horizontal rule just above = footnote block
        if r[1] < box[1] and box[1] - r[3] < 0.06 * H and r[0] < box[2] and r[2] > box[0]:
            return "footnote"
    return "text"


# ---- paragraph rules (stage 3) ---------------------------------------------
INDENT_MIN, INDENT_MAX = 0.8, 4.0   # red line = first-line shift of 0.8..4 line heights from the column margin
SHORT_FILL = 0.75                   # last line shorter than 75% of the text width counts as "short"
WIDE_FRACTION = 0.55                # block wider than 55% of the page = spans all columns
FN_START = re.compile(r"^(<sup>|[*†‡])")        # a footnote line that starts with a marker
PAGENUM_RE = re.compile(r"^[\s\-–—.]*\d{1,4}[\s\-–—.]*$")


def is_indent(x0, left, h):
    """Red line: shifted right by INDENT_MIN..INDENT_MAX line heights. A larger shift usually means a
    wrong margin estimate or a block quote, so it is not treated as a paragraph start."""
    return INDENT_MIN * h < x0 - left < INDENT_MAX * h


def split_paragraphs(lines, left, footnote=False):
    """Paragraph borders inside one region: a new paragraph starts at an indented line
    (footnotes: also at a line that begins with a marker)."""
    groups = [[lines[0]]]
    for l in lines[1:]:
        new = is_indent(l["bbox"][0], left, l["ref_h"]) or (footnote and FN_START.match(l["text"]))
        if new:
            groups.append([l])
        else:
            groups[-1].append(l)
    return groups


def column_of_blocks(blocks, page_w):
    """Column number per block: 0 = spanning/running, 1 = left or only column, 2 = right column."""
    wide = lambda b: b["bbox"][2] - b["bbox"][0] >= WIDE_FRACTION * page_w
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
    return two_cols


def heading_levels(blocks):
    """Heading level from style (size, caps, bold ranking) and from numbering ('1.2.3' -> 3).
    Both are stored; a conflict between them is flagged for manual review."""
    heads = [b for b in blocks if b["type"] == "heading"]
    style = lambda b: (round(b["font_size_pt"] or 0), bool(b["all_caps"]), bool(b["bold"]))
    ranked = sorted({style(b) for b in heads}, reverse=True)
    for b in heads:
        b["heading_level_by_style"] = ranked.index(style(b)) + 1
        m = re.match(r"^\s*(\d+(?:\.\d+)*)\.?\s", b["text"])
        if m:
            b["heading_level_by_numbering"] = m.group(1).count(".") + 1
            if b["heading_level_by_numbering"] != b["heading_level_by_style"]:
                b["flags"].append("heading_level_conflict")


# ---- links: footnotes, citations, bibliography (stage 3) ---------------------
BIB_HEADING_RE = re.compile(r"^\W*(список\s+литературы|литература|библиографи\w+|список\s+источников|"
                            r"источники|references|bibliography)\W*$", re.I)
BIB_ENTRY_RE = re.compile(r"^\s*\[?(\d{1,3})[.\])]\s+\S")
CITE_RE = re.compile(r"\[(\d{1,3}(?:\s*[,;–\-]\s*\d{1,3})*)\]")


def parse_footnote_start(text):
    """Split a footnote block into (marker, rest). Marker is a superscript or a leading number/symbol."""
    m = re.match(r"^\s*<sup>(.*?)</sup>\s*", text) or re.match(r"^\s*(\d{1,3}|[*†‡])\s+", text)
    return (m.group(1).strip(), text[m.end():]) if m else (None, text)


def citation_numbers(text):
    """'[3]', '[1, 4]', '[5–7]' -> [3], [1, 4], [5, 6, 7] (bracketed numbers only)."""
    nums = []
    for g in CITE_RE.findall(re.sub(r"<[^>]+>", "", text)):
        for part in re.split(r"\s*[,;]\s*", g):
            rng = re.split(r"\s*[–\-]\s*", part)
            if len(rng) == 2 and rng[0].isdigit() and rng[1].isdigit() and 0 < int(rng[1]) - int(rng[0]) < 50:
                nums += list(range(int(rng[0]), int(rng[1]) + 1))
            elif rng[0].isdigit():
                nums.append(int(rng[0]))
    return nums


# ---- text layer quality (stage 0) -----------------------------------------------
TL_MIN_LETTERS = 200       # a page counts as "has text" with at least this many letters
TL_MIN_CYR = 0.5           # share of Cyrillic among letters for a Russian-language layer
TL_MAX_BAD = 0.03          # share of mojibake-like characters tolerated
TL_RECALL_MIN = 0.85       # OCR text must contain this share of the layer's words (page QC)


# ============================================================================
# 2. COMMON HELPERS: document ids, per-document folders, json io
# ============================================================================

class Doc:
    """One PDF + its private working folder. All file names inside contain the doc_id, and every
    json file stores the doc_id and is checked when loaded, so results of different documents can
    never be mixed."""

    def __init__(self, pdf, cfg):
        self.pdf = Path(pdf)
        self.cfg = cfg
        self.doc_id = make_doc_id(self.pdf)
        self.dir = Path(cfg["output_dir"]) / self.doc_id
        self.pages_dir = self.dir / "pages"
        self.layout_dir = self.dir / "layout"
        self.ocr_dir = self.dir / "ocr"
        self.profile_path = self.dir / f"{self.doc_id}.profile.json"
        self.textlayer_path = self.dir / f"{self.doc_id}.textlayer.json"
        self.final_path = self.dir / f"{self.doc_id}.blocks.json"

    def stem(self, page):
        return f"{self.doc_id}.p{page:05d}"

    def log(self, msg):
        print(f"[{self.doc_id}] {msg}", flush=True)


def make_doc_id(pdf):
    """Unique, readable id: sanitized file name + hash of size and first/last 4 MB of the file."""
    pdf = Path(pdf)
    size = pdf.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(pdf, "rb") as f:
        h.update(f.read(4 << 20))
        if size > (8 << 20):
            f.seek(size - (4 << 20))
            h.update(f.read())
    name = re.sub(r"[^\w]+", "_", pdf.stem, flags=re.UNICODE).strip("_").lower()[:40] or "doc"
    return f"{name}-{h.hexdigest()[:8]}"


def write_json(path, obj, doc):
    obj = dict(obj)
    obj["doc_id"] = doc.doc_id
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def read_json(path, doc):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    if obj.get("doc_id") != doc.doc_id:
        raise RuntimeError(f"{path}: belongs to document {obj.get('doc_id')}, expected {doc.doc_id}")
    return obj


def med(values, default=None):
    values = [v for v in values if v is not None]
    return st.median(values) if values else default


def params_guard(doc):
    """Intermediate files are valid only for the parameters they were made with. If render dpi,
    detector or OCR settings changed since the last run, old layout/ocr files are removed."""
    c = doc.cfg
    key = json.dumps([c["render_dpi"], c["min_dpi"], c["max_dpi"], c["default_dpi"], c["detector_threshold"],
                      c["detector_blur"], c["coverage_check"], c["ocr_lang"], PIPELINE_VERSION])
    marker = doc.dir / f"{doc.doc_id}.params.txt"
    if marker.exists() and marker.read_text() != key:
        doc.log("parameters changed since the previous run: removing old page images, layout and OCR files")
        for d in (doc.pages_dir, doc.layout_dir, doc.ocr_dir):
            shutil.rmtree(d, ignore_errors=True)
    doc.dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(key)


def selected_pages(doc, n_pages):
    want = doc.cfg["pages"]
    return [p for p in range(1, n_pages + 1) if not want or p in want]


# ============================================================================
# 3. STAGE 0: document profile
# ============================================================================

SERVICE_TOC_RE = re.compile(r"\.(indd|docx?|pdf|qxd|tex)\b|^microsoft word|^untitled|^без названия", re.I)


def read_toc(pdf, n_pages):
    """Outline (bookmarks) with page numbers. Entries that look like service junk are kept but
    marked suspicious, so the caller can decide."""
    items = []
    try:
        for it in pdf.get_toc():
            try:
                dest = it.get_dest()
                page = dest.get_index() + 1 if dest and dest.get_index() is not None else None
            except Exception:
                page = None
            items.append({"level": it.level + 1, "title": (it.get_title() or "").strip(), "page": page})
    except Exception as e:                                       # damaged outline etc.
        return {"items": [], "valid": False, "note": f"outline unreadable: {e}"}
    prev = 0
    for it in items:
        bad = (not it["title"] or len(it["title"]) < 2 or SERVICE_TOC_RE.search(it["title"])
               or it["page"] is None or not 1 <= it["page"] <= n_pages or it["page"] < prev)
        it["suspicious"] = bool(bad)
        prev = max(prev, it["page"] or 0)
    ok = sum(not it["suspicious"] for it in items)
    return {"items": items, "valid": len(items) >= 3 and ok / max(len(items), 1) >= 0.8}


def assess_textlayer(texts):
    """Is the embedded text layer usable for control? Looks at the share of pages with text, the
    share of Cyrillic and of mojibake-like characters (wrong encodings, private-use glyphs)."""
    stats = []
    for t in texts:
        letters = [c for c in t if c.isalpha()]
        cyr = sum("\u0400" <= c <= "\u04ff" for c in letters)
        bad = sum(c == "\ufffd" or "\u00c0" <= c <= "\u00ff" or "\ue000" <= c <= "\uf8ff" for c in t)
        stats.append((len(letters), cyr / len(letters) if letters else 0.0, bad / len(t) if t else 0.0))
    with_text = [s for s in stats if s[0] >= TL_MIN_LETTERS]
    share = len(with_text) / max(len(texts), 1)
    cyr = med([s[1] for s in with_text], 0.0)
    bad = med([s[2] for s in with_text], 0.0)
    if share < 0.1:
        verdict = "absent"
    elif share < 0.5 or cyr < TL_MIN_CYR or bad > TL_MAX_BAD:
        verdict = "poor"
    else:
        verdict = "good"
    return {"verdict": verdict, "pages_with_text": round(share, 2),
            "median_cyrillic_share": round(cyr, 2), "median_bad_char_share": round(bad, 3)}


def image_info(page):
    """Largest image object on a page: pixel size, effective dpi, bits per pixel, filters, page coverage."""
    import pypdfium2.raw as raw
    W, H = page.get_size()
    best = None
    for o in page.get_objects(filter=(raw.FPDF_PAGEOBJ_IMAGE,)):
        l, b, r, t = o.get_bounds()
        cover = max(r - l, 0) * max(t - b, 0) / (W * H)
        if best is None or cover > best["cover"]:
            px = o.get_px_size()
            try:
                bpp = int(o.get_metadata().bits_per_pixel)
            except Exception:
                bpp = None
            try:
                filters = list(o.get_filters())
            except Exception:
                filters = []
            best = {"cover": round(cover, 3), "px": list(px), "bpp": bpp, "filters": filters,
                    "dpi": round(px[0] / max((r - l) / 72, 1e-6)) if r > l else None}
    return best


def stage_profile(doc):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(doc.pdf))
    n = len(pdf)
    meta = {k: v for k, v in pdf.get_metadata_dict().items() if v}
    toc = read_toc(pdf, n)

    # Text layer of all pages (cheap): stored separately, used only for control in stage 3
    texts = []
    for i in range(n):
        page = pdf[i]
        tp = page.get_textpage()
        texts.append(tp.get_text_range())
        tp.close(), page.close()
    layer = assess_textlayer(texts)
    write_json(doc.textlayer_path, {"pages": texts}, doc)

    # Nature and native resolution from ~8 sample pages spread over the file
    sample = sorted({min(n - 1, int(n * q)) for q in (0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 0.97)})
    infos = []
    for i in sample:
        page = pdf[i]
        info = image_info(page) or {}
        info["page"] = i + 1
        infos.append(info)
        page.close()
    scanned = [x for x in infos if x.get("cover", 0) >= 0.85]
    dpis = [x["dpi"] for x in scanned if x.get("dpi")]
    native = int(med(dpis)) if dpis else None
    bpp = med([x["bpp"] for x in scanned if x.get("bpp")])
    mode = None if bpp is None else ("bilevel" if bpp <= 1 else "gray" if bpp <= 8 else "color")
    if len(scanned) >= len(infos) / 2:
        nature = "scan_with_text_layer" if layer["verdict"] != "absent" else "scan_no_text_layer"
    else:
        nature = "digital"
    cfg = doc.cfg
    if cfg["render_dpi"] != "auto":
        render = int(cfg["render_dpi"])
    elif native:
        render = max(cfg["min_dpi"], min(cfg["max_dpi"], native))      # never far above the native detail
    else:
        render = cfg["default_dpi"]
    warnings = []
    if any("JBIG2Decode" in x.get("filters", []) for x in scanned):
        warnings.append("JBIG2 compression: lossy symbol substitution is possible (6/8, 5/6 confusions)")
    if nature == "digital":
        warnings.append("born-digital PDF: text, fonts and sizes could be read from the PDF directly "
                        "(not implemented in this version; OCR is used)")
    profile = {"source_file": doc.pdf.name, "pipeline_version": PIPELINE_VERSION, "pages": n,
               "metadata": meta, "toc": toc, "nature": nature, "native_dpi": native, "color_mode": mode,
               "render_dpi": render, "textlayer": layer, "warnings": warnings, "sample_pages": infos,
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(doc.profile_path, profile, doc)
    doc.log(f"profile: {n} pages, {nature}, native dpi {native}, mode {mode}, render dpi {render}")
    doc.log(f"text layer: {layer['verdict'].upper()} (pages with text {layer['pages_with_text']}, "
            f"cyrillic {layer['median_cyrillic_share']}, bad chars {layer['median_bad_char_share']}); "
            f"{'used for control only' if layer['verdict'] == 'good' else 'will not be used for control'}")
    for w in warnings:
        doc.log("WARNING: " + w)
    if toc["items"]:
        doc.log(f"outline: {len(toc['items'])} entries, {'looks valid' if toc['valid'] else 'looks doubtful'}")
    return profile


# ============================================================================
# 4. STAGE 1: layout = Docling detector + our own geometry control
# ============================================================================

_MODEL = {}


def load_layout_model(name="docling-project/docling-layout-heron"):
    """Load the detector once per process (not per call or per document)."""
    if name not in _MODEL:
        import torch
        from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection
        device = "cuda" if torch.cuda.is_available() else "cpu"
        proc = RTDetrImageProcessor.from_pretrained(name)
        model = RTDetrV2ForObjectDetection.from_pretrained(name).to(device).eval()
        _MODEL[name] = (proc, model, device)
    return _MODEL[name]


def detect(img, threshold):
    """Detector on one RGB image -> [{label, bbox, score}] in image pixels. (Docling layout classes:
    Title, Section-header, Text, List-item, Footnote, Page-header, Page-footer, Caption, Table, ...)"""
    import torch
    proc, model, device = load_layout_model()
    with torch.no_grad():
        out = model(**proc(images=[img], return_tensors="pt").to(device))
    res = proc.post_process_object_detection(
        out, target_sizes=torch.tensor([img.size[::-1]]), threshold=threshold)[0]
    return [{"label": model.config.id2label[int(lab)].lower().replace(" ", "-"),
             "bbox": [round(float(v), 1) for v in box.tolist()], "score": round(float(s), 3),
             "source": "detector", "flags": []}
            for s, lab, box in zip(res["scores"], res["labels"], res["boxes"])]


def _area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def _inter(a, b):
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def resolve_overlaps(regions):
    """Detector output contains duplicates and overlaps (a known property of low thresholds).
    1) class-agnostic NMS for near-identical boxes (keep the higher score);
    2) same-label regions that overlap noticeably are MERGED into their bounding box, so no text
       is lost -- but only if the box is not much bigger than the union (otherwise it would swallow
       unrelated space, e.g. two regions in different columns);
    3) overlaps that remain (different labels) are kept and flagged."""
    for r in regions:                               # drop flags from a previous pass
        r["flags"] = [f for f in r["flags"] if f != "region_overlap"]
    kept = []
    for r in sorted(regions, key=lambda r: -r["score"]):
        if not any(_inter(r["bbox"], k["bbox"]) / (_area(r["bbox"]) + _area(k["bbox"]) -
                                                  _inter(r["bbox"], k["bbox"])) > NMS_IOU
                   for k in kept if _inter(r["bbox"], k["bbox"]) > 0):
            kept.append(r)
    regs, changed = kept, True
    while changed:
        changed = False
        for i in range(len(regs)):
            for j in range(i + 1, len(regs)):
                a, b = regs[i], regs[j]
                inter = _inter(a["bbox"], b["bbox"])
                if a["label"] != b["label"] or inter <= 0 or inter / min(_area(a["bbox"]), _area(b["bbox"])) < MERGE_OVERLAP:
                    continue
                box = [min(a["bbox"][0], b["bbox"][0]), min(a["bbox"][1], b["bbox"][1]),
                       max(a["bbox"][2], b["bbox"][2]), max(a["bbox"][3], b["bbox"][3])]
                if _area(box) <= MERGE_MAX_GROWTH * (_area(a["bbox"]) + _area(b["bbox"]) - inter):
                    top = a if a["score"] >= b["score"] else b
                    regs[i] = dict(top, bbox=box, flags=sorted(set(a["flags"] + b["flags"] + ["merged"])))
                    del regs[j]
                    changed = True
                    break
            if changed:
                break
    regs.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    for n, r in enumerate(regs, 1):
        r["id"] = f"r{n:02d}"
    for a in regs:                                  # remaining overlaps are only reported
        a["overlaps"] = [b["id"] for b in regs if b is not a and _inter(a["bbox"], b["bbox"]) > 0 and
                         _inter(a["bbox"], b["bbox"]) / min(_area(a["bbox"]), _area(b["bbox"])) > OVERLAP_FLAG]
        if a["overlaps"]:
            a["flags"].append("region_overlap")
    return regs


# ---- own geometry: where is the ink? ----------------------------------------------
def analyse_ink(gray):
    """Our independent estimate of where printed material is (used to control the detector):
    binarize at ~1200 px width, drop scan borders/frames and specks, find thin horizontal rules
    (footnote separators), estimate the line pitch by autocorrelation of the row profile.
    Returns the cleaned ink mask (working resolution), scale, pitch and rules."""
    H, W = gray.shape
    scale = min(1.0, 1200 / W)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros(n, bool)
    rules = []
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        if cw > 0.08 * w and ch <= max(3, 0.004 * h):           # thin horizontal rule: remember, not text
            rules.append([x / scale, y / scale, (x + cw) / scale, (y + ch) / scale])
        elif cw > 0.8 * w or ch > 0.8 * h or max(cw, ch) < 3:   # frame / scanner border / speck
            continue
        else:
            keep[i] = True
    ink = keep[lab].astype(np.uint8)
    prof = ink[:, int(0.1 * w):int(0.9 * w)].sum(axis=1).astype(float)
    prof -= prof.mean()
    ac = np.correlate(prof, prof, "full")[len(prof) - 1:]
    lo, hi = max(4, int(0.004 * h)), max(8, int(0.08 * h))
    pitch = lo + int(np.argmax(ac[lo:hi])) if ac[lo:hi].max() > 0 else int(0.015 * h)
    return {"ink": ink, "scale": scale, "pitch": pitch, "rules": rules}


def smear(mask, pitch):
    """Run-length smearing (closing): fills gaps shorter than ~a line pitch so letters, words and
    lines of one text block fuse into a single blob."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(SMEAR_W * pitch)), max(3, int(SMEAR_H * pitch))))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def uncovered_blobs(geo, regions):
    """Ink that lies outside every detector region (with a small margin): list of boxes in page pixels."""
    ink, s, pitch = geo["ink"], geo["scale"], geo["pitch"]
    mask = np.zeros_like(ink)
    pad = int(0.3 * pitch)
    for r in regions:
        x0, y0, x1, y1 = [int(v * s) for v in r["bbox"]]
        mask[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad] = 1
    rest = ink * (1 - mask)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(smear(rest, pitch), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        ink_px = int(rest[y:y + ch, x:x + cw].sum())
        if ink_px >= MIN_BLOB_INK * pitch ** 2 and cw >= 0.3 * pitch and ch >= 0.4 * pitch:
            out.append([x / s, y / s, (x + cw) / s, (y + ch) / s])
    return out


def blob_covered(blob, regions):
    """True if detector regions cover more than half of the blob area."""
    return sum(_inter(blob, r["bbox"]) for r in regions) / max(_area(blob), 1) > 0.5


def recover_blob(img, blob, threshold):
    """Retry the detector on a crop around a missed blob (full width, enough height): the object
    appears larger to the detector, which often finds small page numbers and footnote blocks."""
    W, H = img.size
    span = max(0.5 * (blob[3] - blob[1]), 0.06 * H)
    y0, y1 = blob[1] - span, blob[3] + span
    if y1 - y0 < 0.5 * W:                                         # avoid extreme aspect ratios
        mid = (y0 + y1) / 2
        y0, y1 = mid - 0.25 * W, mid + 0.25 * W
    y0, y1 = int(max(0, y0)), int(min(H, y1))
    found = []
    for r in detect(img.crop((0, y0, W, y1)), threshold):
        r["bbox"][1] = round(r["bbox"][1] + y0, 1)
        r["bbox"][3] = round(r["bbox"][3] + y0, 1)
        if _inter(r["bbox"], blob) / max(_area(blob), 1) >= RECOVERY_MIN_COVER:
            r["source"] = "detector_recovery"
            found.append(r)
    return found


def stage_layout(doc, profile):
    import pypdfium2 as pdfium
    cfg = doc.cfg
    dpi = profile["render_dpi"]
    doc.pages_dir.mkdir(parents=True, exist_ok=True)
    doc.layout_dir.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(doc.pdf))
    for p in selected_pages(doc, len(pdf)):
        out = doc.layout_dir / f"{doc.stem(p)}.layout.json"
        if cfg["reuse_existing"] and out.exists():
            continue
        img = pdf[p - 1].render(scale=dpi / 72).to_pil().convert("RGB")
        img.save(doc.pages_dir / f"{doc.stem(p)}.png")
        det_img = img.filter(ImageFilter.GaussianBlur(cfg["detector_blur"])) if cfg["detector_blur"] else img
        regions = detect(det_img, cfg["detector_threshold"])
        W, H = img.size
        geo = analyse_ink(np.array(img.convert("L")))
        recovered = added = 0
        if cfg["coverage_check"]:
            regions = resolve_overlaps(regions)                       # clean first, then check coverage
            for blob in uncovered_blobs(geo, regions):
                new = recover_blob(det_img, blob, cfg["detector_threshold"])   # 1) retry detector on a crop
                if new:
                    regions += new
                    recovered += 1
                if not blob_covered(blob, regions):                             # 2) last resort: own region
                    pad = 0.3 * geo["pitch"] / geo["scale"]
                    box = [max(blob[0] - pad, 0), max(blob[1] - pad, 0), min(blob[2] + pad, W), min(blob[3] + pad, H)]
                    regions.append({"label": guess_label_for_own_region(box, W, H, geo["rules"]), "bbox": box,
                                    "score": 0.0, "source": "geometry", "flags": ["added_by_geometry_check"]})
                    added += 1
        regions = resolve_overlaps(regions)
        s = geo["scale"]
        for r in regions:                                             # text region without ink: suspicious
            x0, y0, x1, y1 = [int(v * s) for v in r["bbox"]]
            part = geo["ink"][y0:y1, x0:x1]
            r["ink_ratio"] = round(float(part.mean()), 4) if part.size else 0.0
            if r["label"] in OCR_LABELS and r["ink_ratio"] < LITTLE_INK:
                r["flags"].append("little_ink")
            r["bbox"] = [round(v, 1) for v in r["bbox"]]
        write_json(out, {"page": p, "width": W, "height": H, "dpi": dpi, "line_pitch_px": round(geo["pitch"] / s, 1),
                         "rules": [[round(v, 1) for v in r] for r in geo["rules"]], "regions": regions,
                         "recovered_by_detector": recovered, "added_by_geometry": added}, doc)
        doc.log(f"layout: page {p}: {len(regions)} regions (recovered {recovered}, own {added})")


# ============================================================================
# 5. STAGE 2: OCR (Tesseract, symbol level)
# ============================================================================

# Labels whose text is recognised. Tables and pictures are NOT recognised: stage 3 still creates an
# (empty) block for each of them so they can be filled later by better tools.
OCR_LABELS = {"text", "title", "section-header", "list-item", "page-header", "page-footer",
              "footnote", "caption"}
SUP_UNICODE = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
SUP_CHARS = set("0123456789*†‡")          # characters that may be superscripts (footnote marks)


def find_tessdata(lang):
    """Locate the tessdata folder containing the first requested language."""
    import glob
    import os
    first = lang.split("+")[0]
    env = os.environ.get("TESSDATA_PREFIX")
    cands = ([env, os.path.join(env, "tessdata")] if env else []) \
        + glob.glob("/usr/share/tesseract-ocr/*/tessdata") + ["/usr/share/tessdata", "/usr/local/share/tessdata"]
    for p in cands:
        if os.path.exists(os.path.join(p, first + ".traineddata")):
            return p
    raise RuntimeError(f"{first}.traineddata not found: install tesseract-ocr-{first} or set cfg['tessdata']")


def slant_of(ink):
    """Dominant stroke slant (tan of angle) of a binary line image: shear the line and keep the
    angle that makes vertical strokes most column-aligned. Italics are ~0.2 and more."""
    h, w = ink.shape
    best, best_s = -1.0, 0.0
    for s in (0.0, 0.1, 0.2, 0.3):
        sheared = cv2.warpAffine(ink, np.float32([[1, s, 0], [0, 1, 0]]), (w + int(s * h) + 1, h))
        score = float((sheared.astype(np.float32).sum(axis=0) ** 2).sum())
        if score > best:
            best, best_s = score, s
    return best_s


def finish_line(syms, ink, off, dpi):
    """syms: [(char, (l,t,r,b), conf, starts_word)] of one text line -> line dict.
    A digit/footnote symbol that is both SMALL and RAISED above the baseline is a superscript and is
    written as <sup>..</sup> (so it never becomes a number inside the text)."""
    alpha = [s for s in syms if s[0].isalpha()] or syms
    ref_h = float(np.percentile([s[1][3] - s[1][1] for s in alpha], 75))    # ~ascender height
    base = med([s[1][3] for s in alpha])                                    # baseline estimate
    text, in_sup = "", False
    for ch, (l, t, r, b), conf, new_word in syms:
        is_sup = (ch in "⁰¹²³⁴⁵⁶⁷⁸⁹" or
                  (ch in SUP_CHARS and (b - t) < 0.75 * ref_h and (base - b) > 0.15 * ref_h))
        ch = ch.translate(SUP_UNICODE)
        if in_sup and not is_sup:
            text += "</sup>"
        if is_sup and not in_sup:
            text += "<sup>"
        elif new_word and text and not is_sup:
            text += " "
        text += ch
        in_sup = is_sup
    if in_sup:
        text += "</sup>"
    l = min(s[1][0] for s in syms); t = min(s[1][1] for s in syms)
    r = max(s[1][2] for s in syms); b = max(s[1][3] for s in syms)
    region = ink[t:b, l:r]
    stroke = slant = None
    if region.size and region.any():
        padded = cv2.copyMakeBorder(region, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dt = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
        stroke = float(4 * dt[padded > 0].mean() / ref_h)    # stroke width / char height -> bold evidence
        if len(syms) >= 12:
            slant = slant_of(region)                         # italic evidence
    return {"bbox": [l + off[0], t + off[1], r + off[0], b + off[1]], "text": text, "ref_h": round(ref_h, 1),
            "size_pt": round(ref_h * 72 / dpi / 0.7, 1), "stroke": None if stroke is None else round(stroke, 3),
            "slant": slant, "conf": round(float(np.mean([s[2] for s in syms])), 1)}


def ocr_region(api, img, bbox, dpi, pad):
    from tesserocr import RIL
    l, t, r, b = [int(v) for v in bbox]
    l, t = max(l - pad, 0), max(t - pad, 0)
    r, b = min(r + pad, img.width), min(b + pad, img.height)
    crop = img.crop((l, t, r, b))
    ink = cv2.threshold(np.array(crop), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    api.SetImage(crop)
    api.Recognize()
    ri = api.GetIterator()
    if ri is None:
        return []
    lines, cur = [], []
    while True:
        try:
            ch, box = ri.GetUTF8Text(RIL.SYMBOL), ri.BoundingBox(RIL.SYMBOL)
        except RuntimeError:                         # "No text returned" for an empty symbol: skip it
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


def stage_ocr(doc, profile):
    from tesserocr import PyTessBaseAPI, PSM
    cfg = doc.cfg
    doc.ocr_dir.mkdir(parents=True, exist_ok=True)
    tessdata = cfg["tessdata"] or find_tessdata(cfg["ocr_lang"])
    with PyTessBaseAPI(path=tessdata, lang=cfg["ocr_lang"], psm=PSM.SINGLE_BLOCK) as api:
        for lp in sorted(doc.layout_dir.glob(f"{doc.doc_id}.p*.layout.json")):
            page = read_json(lp, doc)
            if cfg["pages"] and page["page"] not in cfg["pages"]:
                continue
            out = doc.ocr_dir / lp.name.replace(".layout.", ".ocr.")
            if cfg["reuse_existing"] and out.exists():
                continue
            img = Image.open(doc.pages_dir / lp.name.replace(".layout.json", ".png")).convert("L")
            for reg in page["regions"]:
                label = reg["label"] if reg["label"] in OCR_LABELS else None
                if label:
                    try:
                        reg["lines"] = ocr_region(api, img, reg["bbox"], page["dpi"], cfg["ocr_pad"])
                    except RuntimeError as e:             # one bad region must not stop the document
                        doc.log(f"ocr: page {page['page']} region {reg['id']} failed: {e}")
                        reg["lines"] = []
                        reg["flags"].append("ocr_failed")
            write_json(out, page, doc)
            doc.log(f"ocr: page {page['page']}")


# ============================================================================
# 6. STAGE 3: structure -> blocks, ids, links, flags, final json
# ============================================================================

TYPE_MAP = {"title": "title", "section-header": "heading", "page-header": "header_footer",
            "page-footer": "header_footer", "footnote": "footnote", "text": "paragraph",
            "list-item": "list_item", "caption": "caption", "picture": "picture", "table": "table",
            "formula": "formula"}
FLOW_TYPES = {"title", "heading", "paragraph", "list_item", "caption"}     # main text flow (for prev/next links)


def region_margins(pg, reg):
    """Left/right text margins of the column this region belongs to: left from regions with the same
    label, right from the same label or body text (a short footnote block still gets the real column
    width). 'Same column' = horizontal overlap > 60% of the joint width, so a full-width block (e.g.
    an abstract) is NOT mixed into the margins of a single column -- that mistake once turned every
    line of the right column into a 'paragraph'."""
    l0, r0 = reg["bbox"][0], reg["bbox"][2]
    xs0, xs1, body1 = [], [], []
    for o in pg["regions"]:
        if o["label"] not in (reg["label"], "text") or not o.get("lines"):
            continue
        ov = min(r0, o["bbox"][2]) - max(l0, o["bbox"][0])
        if ov / max(max(r0, o["bbox"][2]) - min(l0, o["bbox"][0]), 1) > 0.6:
            if o["label"] == reg["label"]:
                xs0 += [l["bbox"][0] for l in o["lines"]]
                xs1 += [l["bbox"][2] for l in o["lines"]]
            if o["label"] == "text":
                body1 += [l["bbox"][2] for l in o["lines"]]
    if not xs0:
        return None
    right = max(float(np.percentile(xs1, 90)), float(np.percentile(body1, 90)) if body1 else 0.0)
    return float(np.percentile(xs0, 10)), right


def join_lines(texts):
    """Join OCR lines; glue words hyphenated at a line end."""
    out = texts[0]
    for t in texts[1:]:
        out = out[:-1] + t if re.search(r"\w-$", out) and t[:1].islower() else out + " " + t
    return out


def build_block(page, reg, btype, lines, body_stroke, margins, low_conf):
    lines = [l for l in lines if l["text"].strip()]
    b = {"page": page["page"], "type": btype, "label": reg["label"], "region_id": reg["id"],
         "score": reg["score"], "bbox": reg["bbox"], "text": "", "font_size_pt": None, "bold": None,
         "italic": None, "all_caps": None, "flags": list(reg.get("flags", [])), "_ys": []}
    if reg.get("source") == "geometry":
        b["flags"].append("region_added_by_geometry")
    if reg.get("overlaps"):
        b["overlaps"] = reg["overlaps"]
    if btype in ("table", "picture", "formula", "other"):
        b["flags"].append("needs_content_recognition" if btype == "table" else "not_recognised")
        return b                                          # empty placeholder block, to be filled later
    if not lines:
        b["flags"].append("empty_text")
        return b
    b["bbox"] = [min(l["bbox"][0] for l in lines), min(l["bbox"][1] for l in lines),
                 max(l["bbox"][2] for l in lines), max(l["bbox"][3] for l in lines)]
    b["text"] = join_lines([l["text"] for l in lines])
    if margins and btype in ("paragraph", "footnote", "list_item"):
        left, right = margins
        first, last = lines[0], lines[-1]
        b["indent"] = is_indent(first["bbox"][0], left, first["ref_h"])          # red line
        b["last_line_fill"] = round(min((last["bbox"][2] - left) / max(right - left, 1), 1.0), 2)
        b["last_line_short"] = b["last_line_fill"] < SHORT_FILL
    b["font_size_pt"] = round(med([l["size_pt"] for l in lines]), 1)
    stroke = med([l["stroke"] for l in lines])
    b["bold"] = bool(stroke and body_stroke and stroke > 1.25 * body_stroke)     # thicker than body text
    slants = [l["slant"] for l in lines if l["slant"] is not None]
    b["italic"] = bool(slants and np.mean([s >= 0.2 for s in slants]) > 0.5)
    letters = [c for c in re.sub(r"<[^>]+>", "", b["text"]) if c.isalpha()]
    b["all_caps"] = len(letters) >= 3 and all(c.isupper() for c in letters)
    b["ocr_conf"] = round(float(np.mean([l["conf"] for l in lines])), 1)
    if b["ocr_conf"] < low_conf:
        b["flags"].append("low_ocr_conf")
    b["_ys"] = [(l["bbox"][1] + l["bbox"][3]) / 2 for l in lines]
    plain = re.sub(r"<[^>]+>", "", b["text"])
    if btype == "header_footer" and PAGENUM_RE.match(plain):
        b["type"] = "page_number"
    if btype == "footnote":
        b["marker"], b["text"] = parse_footnote_start(b["text"])
        if b["marker"] is None:
            b["flags"].append("footnote_without_marker")
    else:
        refs = re.findall(r"<sup>(.*?)</sup>", b["text"])
        if refs:
            b["footnote_refs"] = refs
    return b


def order_and_number_lines(blocks, page_w):
    """Reading order (spanning blocks split the page into bands; inside a band left column, then right)
    and line numbers per column (all text lines of a column sorted by y, numbered from 1)."""
    two_cols = column_of_blocks(blocks, page_w)
    group, keyed = 0, []
    for b in sorted(blocks, key=lambda b: b["bbox"][1]):
        if b["column"] == 0:
            group += 1
            keyed.append(((group, 0, b["bbox"][1]), b))
            group += 1
        else:
            keyed.append(((group, b["column"], b["bbox"][1]), b))
    blocks[:] = [b for _, b in sorted(keyed, key=lambda k: k[0])]
    for col in {b["column"] for b in blocks}:
        items = sorted((y, i) for i, b in enumerate(blocks) if b["column"] == col for y in b["_ys"])
        ranks = {}
        for n, (_, i) in enumerate(items, 1):
            ranks.setdefault(i, []).append(n)
        for i, rs in ranks.items():
            blocks[i]["line_from"], blocks[i]["line_to"] = min(rs), max(rs)
    return two_cols


def add_links(doc, blocks):
    """Sequential ids (doc_id.b000123) and relations between blocks."""
    for n, b in enumerate(blocks, 1):
        b["seq"], b["id"] = n, f"{doc.doc_id}.b{n:06d}"
    # previous/next in the main text flow (skips running headers, page numbers, footnotes, figures)
    flow = [b for b in blocks if b["type"] in FLOW_TYPES]
    for i, b in enumerate(flow):
        b["prev_text"] = flow[i - 1]["id"] if i else None
        b["next_text"] = flow[i + 1]["id"] if i + 1 < len(flow) else None
    # current section = nearest preceding heading
    cur = None
    for b in blocks:
        if b["type"] in ("heading", "title"):
            cur = b["id"]
        b["section"] = cur
    # footnotes: marker in body text <-> footnote block of the same page
    last_fn = None
    for page in sorted({b["page"] for b in blocks}):
        pb = [b for b in blocks if b["page"] == page]
        notes = [b for b in pb if b["type"] == "footnote"]
        for n in notes:
            if n.get("marker") is None and last_fn is not None:
                n["continues"] = last_fn["id"]               # no marker: continuation of the previous footnote
            else:
                last_fn = n
        for b in pb:
            for m in b.get("footnote_refs", []):
                hit = next((n for n in notes if n.get("marker") == m and "footnote_of" not in n), None)
                if hit:
                    hit["footnote_of"] = b["id"]
                    b.setdefault("footnotes", []).append(hit["id"])
                else:
                    b["flags"].append("footnote_marker_unmatched")
        for n in notes:
            if n.get("marker") is not None and "footnote_of" not in n:
                n["flags"].append("footnote_without_reference")
    # bibliography: entries of "Литература"/"References" sections, numbered "1." / "[1]"
    sections, cur_sec, in_bib = [], None, False
    for b in blocks:
        if b["type"] == "heading":
            in_bib = bool(BIB_HEADING_RE.match(re.sub(r"<[^>]+>", "", b["text"])))
            cur_sec = {"start": b["seq"], "entries": {}} if in_bib else None
            if in_bib:
                sections.append(cur_sec)
        elif in_bib and b["type"] in ("paragraph", "list_item"):
            m = BIB_ENTRY_RE.match(b["text"])
            if m:
                b["bib_num"] = int(m.group(1))
                cur_sec["entries"][int(m.group(1))] = b["id"]
    if sections:
        for b in blocks:
            if b["type"] in ("paragraph", "list_item", "caption") and "bib_num" not in b:
                nums = citation_numbers(b["text"])
                if nums:
                    sec = next((s for s in sections if s["start"] > b["seq"]), sections[-1])   # nearest list after the text
                    b["cites"] = [{"num": n, "target": sec["entries"].get(n)} for n in nums]
                    if any(c["target"] is None for c in b["cites"]):
                        b["flags"].append("citation_target_missing")


def page_qc(doc, ocr_pages, textlayer, profile):
    """Control of OCR against the embedded text layer (only if the layer is good): share of layer words
    that were found in our OCR text of the page. Low recall = something may be lost."""
    if profile["textlayer"]["verdict"] != "good":
        return {}
    norm = lambda t: set(w for w in re.findall(r"\w+", t.lower().replace("ё", "е")) if len(w) >= 3)
    qc = {}
    for pg in ocr_pages:
        layer = norm(textlayer["pages"][pg["page"] - 1])
        ours = norm(" ".join(l["text"] for r in pg["regions"] for l in r.get("lines", [])))
        if len(layer) >= 20:
            qc[pg["page"]] = round(len(layer & ours) / len(layer), 2)
    return qc


def stage_structure(doc, profile):
    cfg = doc.cfg
    ocr_pages = [read_json(p, doc) for p in sorted(doc.ocr_dir.glob(f"{doc.doc_id}.p*.ocr.json"))]
    body = [l["stroke"] for pg in ocr_pages for r in pg["regions"] if r["label"] == "text"
            for l in r.get("lines", []) if l["stroke"]]
    body_stroke = med(body)                       # reference stroke thickness of ordinary text
    all_blocks, pages_info = [], []
    for pg in ocr_pages:
        blocks = []
        for reg in pg["regions"]:
            btype = TYPE_MAP.get(reg["label"], "other")
            lines = reg.get("lines", [])
            margins = region_margins(pg, reg) if lines else None
            if lines and margins and btype in ("paragraph", "footnote"):
                groups = split_paragraphs(lines, margins[0], btype == "footnote")
            else:
                groups = [lines]
            for g in groups:
                b = build_block(pg, reg, btype, g, body_stroke, margins, cfg["low_conf_threshold"])
                if btype == "other":
                    b["flags"].append("unknown_region_label")
                blocks.append(b)
        two = order_and_number_lines(blocks, pg["width"])
        pages_info.append({"page": pg["page"], "width": pg["width"], "height": pg["height"], "dpi": pg["dpi"],
                           "two_columns": two, "regions": len(pg["regions"]),
                           "recovered_by_detector": pg.get("recovered_by_detector", 0),
                           "added_by_geometry": pg.get("added_by_geometry", 0)})
        all_blocks += blocks
    heading_levels(all_blocks)
    add_links(doc, all_blocks)
    for b in all_blocks:
        b.pop("_ys", None)
        if not b["flags"]:
            b.pop("flags")
    textlayer = read_json(doc.textlayer_path, doc) if doc.textlayer_path.exists() else None
    qc = page_qc(doc, ocr_pages, textlayer, profile) if textlayer else {}
    suspicious = sorted(p for p, r in qc.items() if r < TL_RECALL_MIN)
    flagged = sum(1 for b in all_blocks if b.get("flags"))
    write_json(doc.final_path, {"pipeline_version": PIPELINE_VERSION, "profile": profile, "pages": pages_info,
                                "qc": {"textlayer_recall": qc, "pages_to_check": suspicious},
                                "blocks": all_blocks}, doc)
    doc.log(f"structure: {len(all_blocks)} blocks, {flagged} flagged for review -> {doc.final_path}")
    if suspicious:
        doc.log(f"WARNING: OCR text may have gaps compared to the text layer on pages {suspicious[:20]}")


# ============================================================================
# 7. DRIVER
# ============================================================================

def cleanup(doc):
    c = doc.cfg["cleanup"]
    for flag, path in (("page_images", doc.pages_dir), ("layout_json", doc.layout_dir), ("ocr_json", doc.ocr_dir)):
        if c.get(flag):
            shutil.rmtree(path, ignore_errors=True)
    if c.get("textlayer"):
        doc.textlayer_path.unlink(missing_ok=True)


def process_document(pdf, cfg):
    doc = Doc(pdf, cfg)
    doc.dir.mkdir(parents=True, exist_ok=True)
    params_guard(doc)
    stages = cfg["stages"]
    if "profile" in stages or not doc.profile_path.exists():
        profile = stage_profile(doc)
    else:
        profile = read_json(doc.profile_path, doc)
    if "layout" in stages:
        stage_layout(doc, profile)
    if "ocr" in stages:
        stage_ocr(doc, profile)
    if "structure" in stages:
        stage_structure(doc, profile)
        cleanup(doc)                                  # only after a successful structure stage
    return doc


def run(user_cfg):
    cfg = {**DEFAULTS, **user_cfg}
    cfg["cleanup"] = {**DEFAULTS["cleanup"], **user_cfg.get("cleanup", {})}
    files = []
    for item in cfg["input"]:
        p = Path(item)
        files += sorted(p.rglob("*.pdf")) if p.is_dir() else [p]
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    failures = Path(cfg["output_dir"]) / "failures.log"
    for f in files:
        try:
            process_document(f, cfg)
        except Exception:                             # one bad file must not stop the batch
            print(f"FAILED: {f}\n{traceback.format_exc()}", flush=True)
            with open(failures, "a", encoding="utf-8") as fh:
                fh.write(f"{f}\n{traceback.format_exc()}\n")
