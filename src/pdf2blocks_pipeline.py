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
import difflib
import hashlib
import json
import math
import re
import shutil
import statistics as st
import time
import traceback
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PIPELINE_VERSION = "1.3"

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
    "ocr_scale": "auto",             # enlarge crops before OCR ("auto" by print size, or e.g. 1.5, or 1)
    # --- quality control
    "low_conf_threshold": 70,        # block flagged when mean Tesseract confidence is lower
    # --- cleanup after a successful run
    "cleanup": {"page_images": False, "layout_json": False, "ocr_json": False, "textlayer": False},
}


# ============================================================================
# 1. RULES AND HEURISTICS  (everything here is tunable; the rest of the code just calls it)
# ============================================================================

def norm_label(label):
    """Detector class names come as 'Page_header', 'Section-header', 'Key-Value Region': one spelling
    (lower case, hyphens) for all tables below. A mismatch here once made headings, headers and list items
    'unknown' and left them unrecognised."""
    return str(label).lower().replace("_", "-").replace(" ", "-")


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
MAX_EDGE_SLOPE = 0.03               # page margins may drift at most 3% (shear/rotation of the scan)
SKEW_DEAD_DEG = 0.1                 # tilt below this is measurement noise and is treated as 0 (dead zone)
SKEW_WARN_DEG = 0.3                 # a tilt above this is reported in qc
EDGE_DEAD = math.tan(math.radians(SKEW_DEAD_DEG))      # the same dead zone as a margin slope
EDGE_WARN = math.tan(math.radians(SKEW_WARN_DEG))
FN_START = re.compile(r"^(<sup>|[*†‡])")        # a footnote line that starts with a marker
PAGENUM_RE = re.compile(r"^[\s\-–—.]*\d{1,4}[\s\-–—.]*$")


def plain(text):
    return re.sub(r"<[^>]+>", "", text)


def is_indent(x0, left, h):
    """Red line: shifted right by INDENT_MIN..INDENT_MAX line heights from the margin. A larger shift
    usually means a wrong margin estimate or a block quote, so it is not a paragraph start."""
    return INDENT_MIN * h < x0 - left < INDENT_MAX * h


def robust_edge(ys, xs, side, h, groups=None):
    """Left or right text margin as a straight line x = a + k*y (k = drift of the scan: rotation or shear).
    Theil-Sen slope (median of pairwise slopes, immune to indented / short lines); the intercept is the
    outermost LEVEL of line starts (12th / 88th percentile), not a median, so that hanging indents, where
    the flush lines may be a minority, still give the true margin; then one least-squares refinement on
    the lines that sit on that level. A slope below the dead zone (EDGE_DEAD, ~0.1 deg) is measurement
    noise and is set to 0. groups: optional group number per line; slopes are taken only between lines
    of the same group (body text vs footnotes), because a step between two groups (footnotes are indented
    against the body text) is not a drift of the scan. Returns (a, k)."""
    ys, xs = np.asarray(ys, float), np.asarray(xs, float)
    pct = 12 if side == "left" else 88
    if len(xs) < 4:
        return float(np.percentile(xs, 10 if side == "left" else 90)), 0.0
    idx = np.linspace(0, len(xs) - 1, min(len(xs), 120)).astype(int)
    yf, xf = ys[idx], xs[idx]
    gf = np.zeros(len(xs), int)[idx] if groups is None else np.asarray(groups)[idx]
    slopes = [(xf[j] - xf[i]) / (yf[j] - yf[i]) for i in range(len(yf)) for j in range(i + 1, len(yf))
              if gf[i] == gf[j] and abs(yf[j] - yf[i]) > 3 * h]
    k = float(np.clip(np.median(slopes), -MAX_EDGE_SLOPE, MAX_EDGE_SLOPE)) if len(slopes) >= 3 else 0.0
    a = float(np.percentile(xs - k * ys, pct))
    near = np.abs(xs - (a + k * ys)) < 0.5 * h
    if near.sum() >= 4:
        k2, a2 = np.polyfit(ys[near], xs[near], 1)
        if abs(k2) <= MAX_EDGE_SLOPE:
            k, a = float(k2), float(a2)
    if abs(k) < EDGE_DEAD:                                   # dead zone: no drift
        k = 0.0
        a = float(np.percentile(xs, pct))
        near = np.abs(xs - a) < 0.5 * h
        if near.sum() >= 3:
            a = float(np.median(xs[near]))
    return a, k


def edge_at(edge, y):
    return edge[0] + edge[1] * y


# ---- paragraph borders: first-line indent OR hanging indent ----------------------------------
TERMINAL_RE = re.compile(r"[.!?…»”\")\]]$")        # a line that ends like the end of a paragraph / entry


def line_end_score(prev, edges):
    """Independent evidence that a paragraph (or an entry) ended with this line: 1.0 if the line is short
    (strong: a paragraph almost always ends with a short line), 0.5 if it only ends with terminal
    punctuation (weak: wrapped lines of a bibliography often end with 'с.', 'г.'), else 0."""
    yc = (prev["bbox"][1] + prev["bbox"][3]) / 2
    left, right = edge_at(edges["left"], yc), edge_at(edges["right"], yc)
    if (prev["bbox"][2] - left) / max(right - left, 1) < SHORT_FILL:
        return 1.0
    return 0.5 if TERMINAL_RE.search(plain(prev["text"]).rstrip()) else 0.0


def line_ends_paragraph(prev, edges):
    return line_end_score(prev, edges) > 0


def style_counts(lines, edges):
    """Evidence for the paragraph style of a region: for every line after the first, is it SHIFTED right
    of the margin (indent) or FLUSH with it, and does the previous line end a paragraph?
    Returns [shifted, shifted_after_end, flush, flush_after_end] (the 'after end' counts are weighted
    by line_end_score)."""
    c = [0, 0, 0, 0]
    for prev, l in zip(lines, lines[1:]):
        yc = (l["bbox"][1] + l["bbox"][3]) / 2
        dx = l["bbox"][0] - edge_at(edges["left"], yc)
        ok = line_end_score(prev, edges)
        if is_indent(l["bbox"][0], edge_at(edges["left"], yc), edges["h"]):
            c[0] += 1
            c[1] += ok
        elif abs(dx) <= INDENT_MIN * edges["h"]:
            c[2] += 1
            c[3] += ok
    return c


def decide_style(c):
    """'indent'  = paragraphs start with a shifted first line (classic text);
    'hanging' = entries start with a flush line, continuation lines are shifted (index, bibliography, notes);
    None      = the evidence is contradictory: do not split by indentation.
    The style whose line starts are preceded by a paragraph end more often wins; the numbers of flush and
    shifted lines do not matter (in a bibliography the first lines may be a minority)."""
    sn, sok, fn, fok = c
    if sn == 0:
        return "indent"                                   # nothing is shifted: indentation splits nothing
    rs = sok / sn
    rf = fok / fn if fn else 0.0
    if sn >= 2 and rs >= 0.5 and rs >= rf + 0.2:
        return "indent"
    if fn >= 2 and rf >= 0.5 and rf >= rs + 0.2:
        return "hanging"
    return None


def paragraph_styles(ocr_pages):
    """Style per (page, label), pooled over the page; too little evidence there -> pooled over the document."""
    page_c, doc_c = {}, {}
    for pg in ocr_pages:
        for reg in pg["regions"]:
            edges = pg["_edges"].get(reg["id"])
            lines = [l for l in reg.get("lines", []) if not l.get("dup")]
            if edges and reg["label"] in ("text", "list-item", "footnote") and len(lines) >= 2:
                c = style_counts(lines, edges)
                for key, store in (((pg["page"], reg["label"]), page_c), (reg["label"], doc_c)):
                    acc = store.setdefault(key, [0, 0, 0, 0])
                    for i in range(4):
                        acc[i] += c[i]
    styles = {}
    for (page, label), c in page_c.items():
        s = decide_style(c)
        if (s is None or c[0] + c[2] < 3) and doc_c.get(label):
            s = decide_style(doc_c[label])
        styles[(page, label)] = s
    return styles


def split_paragraphs(lines, edges, style, footnote=False):
    """Paragraph / entry borders inside one region. A border needs TWO things: the line looks like a start
    (indent style: shifted line; hanging style: flush line) AND the previous line ends a paragraph (short
    or terminal punctuation). One kind of evidence is not enough: it is better to leave two paragraphs
    together than to tear one apart. Footnotes also start at a line that begins with a marker."""
    groups = [[lines[0]]]
    for prev, l in zip(lines, lines[1:]):
        yc = (l["bbox"][1] + l["bbox"][3]) / 2
        shifted = is_indent(l["bbox"][0], edge_at(edges["left"], yc), edges["h"])
        if footnote and FN_START.match(l["text"]):
            new = True
        elif style == "indent":
            new = shifted and line_ends_paragraph(prev, edges)
        elif style == "hanging":
            new = (not shifted) and line_ends_paragraph(prev, edges)
        else:
            new = False
        if new:
            groups.append([l])
        else:
            groups[-1].append(l)
    return groups


def line_runs(lines):
    """Consecutive runs of lines that were not removed as duplicates of lines of another region."""
    runs, cur = [], []
    for l in lines:
        if l.get("dup"):
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(l)
    if cur:
        runs.append(cur)
    return runs


def parse_footnote_start(text):
    """Split a footnote/note into (marker, rest). Marker: a superscript or a leading number/symbol."""
    m = (re.match(r"^\s*<sup>(.*?)</sup>\s*", text) or re.match(r"^\s*(\d{1,3}|[*†‡])\s+", text)
         or re.match(r"^\s*(\d{1,2})(?=[A-ZА-ЯЁ«“\"(\[])", text))             # '1Иванов': mark glued to the text
    return (m.group(1).strip(), text[m.end():]) if m else (None, text)


def is_continuation(prev, b):
    """A footnote/note WITHOUT a marker continues the previous one only if it looks like a continuation:
    no red line, and it starts in lowercase or the previous one broke off on a full line without a full stop.
    Otherwise it is a new footnote whose mark was not read."""
    if b.get("indent") is True:
        return False
    t = plain(b["text"]).lstrip()
    if t[:1].islower():
        return True
    end = plain(prev["text"]).rstrip()
    return bool(end) and end[-1] not in ".!?…»”\"" and prev.get("last_line_short") is False


def split_notes(lines, state):
    """Notes at the end of an article: a new note starts at a line whose marker is the next number
    (up to +3, OCR may miss one); lines without a marker continue the previous note (state['last']
    survives across regions and pages, so a note that continues on the next page stays whole)."""
    groups = []
    for l in lines:
        m, _ = parse_footnote_start(l["text"])
        starts = False
        if m is not None:
            if m.isdigit():
                starts = state["last"] is None or state["last"] < int(m) <= state["last"] + 3
                if starts:
                    state["last"] = int(m)
            else:
                starts = True
        if starts or not groups:
            groups.append([l])
        else:
            groups[-1].append(l)
    return groups


def column_of_blocks(blocks, page_w):
    """Columns and spanning blocks of one page.
    Two columns = narrow blocks stand SIDE BY SIDE (one left, one right of the centre, overlapping
    vertically); one block per column is enough. The gutter is the empty strip between them. A block that is
    wide OR crosses the gutter (a centred heading such as 'ВВЕДЕНИЕ') spans the columns: column 0.
    Column numbers: 0 = spanning/running, 1 = left or only column, 2 = right column."""
    narrow = [b for b in blocks if b["type"] not in ("header_footer", "page_number")
              and b["bbox"][2] - b["bbox"][0] < WIDE_FRACTION * page_w]
    c = page_w / 2
    cx = lambda b: (b["bbox"][0] + b["bbox"][2]) / 2
    left = [b for b in narrow if cx(b) < c and b["bbox"][2] <= c + 0.05 * page_w]
    right = [b for b in narrow if cx(b) >= c and b["bbox"][0] >= c - 0.05 * page_w]
    overlap = lambda a, b: min(a["bbox"][3], b["bbox"][3]) - max(a["bbox"][1], b["bbox"][1]) >= \
        0.3 * min(a["bbox"][3] - a["bbox"][1], b["bbox"][3] - b["bbox"][1])
    two_cols = any(overlap(a, b) for a in left for b in right)
    if not two_cols:
        for b in blocks:
            b["column"] = 1
        return False
    g_lo = float(np.percentile([b["bbox"][2] for b in left], 90))
    g_hi = float(np.percentile([b["bbox"][0] for b in right], 10))
    if g_lo >= g_hi:
        g_lo, g_hi = c - 0.01 * page_w, c + 0.01 * page_w
    mid = (g_lo + g_hi) / 2
    for b in blocks:
        wide = b["bbox"][2] - b["bbox"][0] >= WIDE_FRACTION * page_w
        crosses = b["bbox"][0] < g_lo and b["bbox"][2] > g_hi
        if wide or crosses or b["type"] in ("header_footer", "page_number"):
            b["column"] = 0
        else:
            b["column"] = 1 if (b["bbox"][0] + b["bbox"][2]) / 2 < mid else 2
    return True


# ---- artifacts at the page edge ---------------------------------------------------------
EDGE_TOUCH = 0.005         # "touches the edge" = within 0.5% of the page size from it
EDGE_SMALL_W = 0.10        # ...and small: width <= 10% of the page width
EDGE_SMALL_H = 0.03        # ...or height <= 3% of the page height
EDGE_REAL_CONF = 75        # a small edge block survives if its OCR text is trustworthy (a page number)


def is_edge_artifact(box, W, H):
    """Spots, fingers, scanner borders: a small region that touches the page edge."""
    x0, y0, x1, y1 = box
    touches = x0 <= EDGE_TOUCH * W or y0 <= EDGE_TOUCH * H or x1 >= (1 - EDGE_TOUCH) * W or y1 >= (1 - EDGE_TOUCH) * H
    small = (x1 - x0) <= EDGE_SMALL_W * W or (y1 - y0) <= EDGE_SMALL_H * H
    return touches and small


def drop_edge_blocks(blocks, W, H):
    """Remove edge artifacts after OCR. A one-line text block is also 'small' by the height rule, so a block
    with real, confidently read text (e.g. a page number on a tightly cropped scan) is kept."""
    kept, n = [], 0
    for b in blocks:
        real = len(re.findall(r"\w", plain(b["text"]))) >= 1 and b.get("ocr_conf", 0) >= EDGE_REAL_CONF
        if b["type"] != "group" and is_edge_artifact(b["bbox"], W, H) and not real:
            n += 1
        else:
            kept.append(b)
    return kept, n


# ---- duplicated text from overlapping / nested regions -----------------------------------
DUP_OVERLAP = 0.6          # two lines of different regions overlapping by > 60% of the smaller one are the same line
FRAGMENT_H = 1.6           # a line 1.6 times higher than the line it overlaps is the real one, the other is a fragment
CONF_DECISIVE = 10         # OCR confidences that differ by more than this decide between two similar lines
SPECIFICITY = {"section-header": 3, "title": 3, "caption": 3, "footnote": 3, "page-header": 3, "page-footer": 3,
               "list-item": 2, "text": 1}


def dedupe_lines(regions):
    """The same printed line may be read in two regions (nested regions, regions that touch). Each line is
    kept only once. Which of two overlapping lines wins:
      1. a FRAGMENT loses: a line much lower than the other (the drooping end of a line of the neighbouring
         region, a cut line, a speck read as text); the complete line wins whatever region it belongs to;
      2. a clearly better OCR confidence (difference > CONF_DECISIVE);
      3. the more specific label (heading, caption, footnote... beat plain text);
      4. the higher detector score.
    The loser's line is marked dup; the region around it falls apart into runs, so a heading inside a text
    region splits that region into 'before' and 'after'. Returns {region id: number of lines removed}."""
    items = [(r, l) for r in regions for l in r.get("lines", [])]
    removed = Counter()
    height = lambda l: max(l["bbox"][3] - l["bbox"][1], 1)

    def keep_first(ri, li, rj, lj):
        hi, hj = height(li), height(lj)
        if hi >= FRAGMENT_H * hj:
            return True
        if hj >= FRAGMENT_H * hi:
            return False
        if abs(li["conf"] - lj["conf"]) > CONF_DECISIVE:
            return li["conf"] > lj["conf"]
        return (SPECIFICITY.get(ri["label"], 0), ri["score"]) >= (SPECIFICITY.get(rj["label"], 0), rj["score"])

    for i in range(len(items)):
        ri, li = items[i]
        for j in range(i + 1, len(items)):
            rj, lj = items[j]
            if rj is ri or li.get("dup") or lj.get("dup"):
                continue
            small = max(min(_area(li["bbox"]), _area(lj["bbox"])), 1)
            if _inter(li["bbox"], lj["bbox"]) / small < DUP_OVERLAP:
                continue
            loser, owner = (lj, rj) if keep_first(ri, li, rj, lj) else (li, ri)
            loser["dup"] = True
            removed[owner["id"]] += 1
    return removed


# ---- container regions: key-value-region, form, document-index -----------------------------
CONTAINER_LABELS = {"key-value-region", "form", "document-index"}
ROW_TYPES = ("paragraph", "list_item", "caption", "note")


def container_is_two_columns(kids, g):
    """Is the content of a container two COLUMNS of entries (an alphabetical index) or key/value RECORDS
    (a name and its page numbers standing side by side)? Columns: the left and the right children are
    about equally wide and look alike (the same share of letters among letters and digits), and they do
    not pair up row by row (entries have different numbers of lines, some have no partner on the other side).
    Records: the two sides differ in width or in kind (words | numbers), and every child has a partner."""
    text = [k for k in kids if k["text"] and k["type"] in ROW_TYPES]
    if len(text) < 4:
        return False
    mid = (g["bbox"][0] + g["bbox"][2]) / 2
    cx = lambda k: (k["bbox"][0] + k["bbox"][2]) / 2
    left, right = [k for k in text if cx(k) < mid], [k for k in text if cx(k) >= mid]
    if len(left) < 2 or len(right) < 2:
        return False
    width = lambda ks: float(np.median([k["bbox"][2] - k["bbox"][0] for k in ks]))
    if not 0.6 <= width(left) / max(width(right), 1) <= 1.67:
        return False

    def alpha(ks):
        t = plain(" ".join(k["text"] for k in ks))
        a, d = sum(c.isalpha() for c in t), sum(c.isdigit() for c in t)
        return a / max(a + d, 1)

    def paired(k, others):
        h = k["bbox"][3] - k["bbox"][1]
        return any(min(k["bbox"][3], o["bbox"][3]) - max(k["bbox"][1], o["bbox"][1]) >=
                   0.5 * min(h, o["bbox"][3] - o["bbox"][1]) for o in others)

    unpaired = (sum(not paired(k, right) for k in left) + sum(not paired(k, left) for k in right)) / len(text)
    similar = abs(alpha(left) - alpha(right)) < 0.25
    return (similar and (unpaired >= 0.1 or min(len(left), len(right)) >= 8)) or unpaired >= 0.25


def link_containers(blocks):
    """A container region groups smaller regions. It becomes an empty 'group' block (not recognised);
    the blocks inside point to it (_parent -> 'parent' id). Children standing side by side in one row
    (a name and its page numbers) are one record and are merged into one block. Text outside the
    children was already turned into regions of its own by the coverage check of the layout stage."""
    groups = [b for b in blocks if b["type"] == "group"]
    if not groups:
        return
    owned = {}
    for c in blocks:
        if c["type"] == "group":
            continue
        best = None
        for g in groups:
            if _inter(c["bbox"], g["bbox"]) / max(_area(c["bbox"]), 1) >= 0.7 and \
                    (best is None or _area(g["bbox"]) < _area(best["bbox"])):
                best = g
        if best is not None:
            c["_parent"] = best["region_id"]
            owned.setdefault(id(best), []).append(c)
            if c.get("overlaps") and set(c["overlaps"]) <= {best["region_id"]}:     # overlap only with its container
                c.pop("overlaps")
                c["flags"] = [f for f in c["flags"] if f != "region_overlap"]
    for g in groups:
        kids = owned.get(id(g), [])
        if g.get("overlaps") and set(g["overlaps"]) <= {k["region_id"] for k in kids}:
            g.pop("overlaps")
            g["flags"] = [f for f in g["flags"] if f != "region_overlap"]
    drop = set()
    for g in groups:
        if container_is_two_columns(owned.get(id(g), []), g):
            g["flags"].append("two_column_container")       # independent columns: no row merging; the page order
            continue                                         # reads the left column first, then the right one
        rows = []
        for c in sorted(owned.get(id(g), []), key=lambda b: (b["bbox"][1], b["bbox"][0])):
            for row in rows:
                top = max(c["bbox"][1], min(r["bbox"][1] for r in row))
                bot = min(c["bbox"][3], max(r["bbox"][3] for r in row))
                hmin = min(c["bbox"][3] - c["bbox"][1], max(r["bbox"][3] for r in row) - min(r["bbox"][1] for r in row))
                if bot - top >= 0.5 * hmin:
                    row.append(c)
                    break
            else:
                rows.append([c])
        for row in rows:
            if len(row) < 2 or any(c["type"] not in ROW_TYPES or not c["text"] for c in row):
                continue
            row.sort(key=lambda c: c["bbox"][0])
            base = row[0]
            base["text"] = " ".join(c["text"] for c in row)
            base["bbox"] = [min(c["bbox"][0] for c in row), min(c["bbox"][1] for c in row),
                            max(c["bbox"][2] for c in row), max(c["bbox"][3] for c in row)]
            base["_ys"] = [y for c in row for y in c["_ys"]]
            base["flags"] = sorted({f for c in row for f in c["flags"]} | {"row_merged"})
            base["merged_regions"] = [c["region_id"] for c in row]
            refs = [r for c in row for r in c.get("footnote_refs", [])]
            if refs:
                base["footnote_refs"] = refs
            drop.update(id(c) for c in row[1:])
    blocks[:] = [b for b in blocks if id(b) not in drop]


def snap_regions_to_ink(regions, geo):
    """Detector boxes sometimes cut through a text line (the last line of a paragraph is half outside, the first
    letters of lines are clipped). The cut leaves a sliver of ink outside the region, which later turns into a thin
    extra region and a lost or damaged line. If a box edge lies INSIDE ink and that ink ends within SNAP_MAX line
    pitches, the edge is moved to the first white row/column. If no white row is found within that distance
    (touching lines), nothing is changed. Returns the number of moved regions."""
    ink, s, pitch = geo["ink"], geo["scale"], geo["pitch"]
    h, w = ink.shape
    maxe, moved = max(2, int(SNAP_MAX * pitch)), 0
    for r in regions:
        if r["label"] not in OCR_LABELS:
            continue
        x0, y0, x1, y1 = [int(round(v * s)) for v in r["bbox"]]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        old = (x0, y0, x1, y1)
        if y1 < h and ink[y1 - 1, x0:x1].sum() > 1 and ink[y1, x0:x1].sum() > 1:                  # bottom edge
            for k in range(1, maxe + 1):
                if y1 + k >= h or ink[y1 + k, x0:x1].sum() <= 1:
                    y1 = min(y1 + k, h)
                    break
        if y0 > 0 and ink[y0, x0:x1].sum() > 1 and ink[y0 - 1, x0:x1].sum() > 1:                  # top edge
            for k in range(1, maxe + 1):
                if y0 - k <= 0 or ink[y0 - k, x0:x1].sum() <= 1:
                    y0 = max(y0 - k + 1, 0)
                    break
        if x1 < w and ink[y0:y1, x1 - 1].sum() > 1 and ink[y0:y1, x1].sum() > 1:                  # right edge
            for k in range(1, maxe + 1):
                if x1 + k >= w or ink[y0:y1, x1 + k].sum() <= 1:
                    x1 = min(x1 + k, w)
                    break
        if x0 > 0 and ink[y0:y1, x0].sum() > 1 and ink[y0:y1, x0 - 1].sum() > 1:                  # left edge
            for k in range(1, maxe + 1):
                if x0 - k <= 0 or ink[y0:y1, x0 - k].sum() <= 1:
                    x0 = max(x0 - k + 1, 0)
                    break
        if (x0, y0, x1, y1) != old:
            r["bbox"] = [round(x0 / s, 1), round(y0 / s, 1), round(x1 / s, 1), round(y1 / s, 1)]
            moved += 1
    return moved


def below_footnote_rule(box, rules, page_h, pitch):
    """A text region in the lower part of the page that starts right under a short horizontal rule (the
    separator of the footnote area) is a footnote block, whatever label the detector gave it."""
    x0, y0, x1, y1 = box
    if y0 < 0.35 * page_h:
        return False
    for rx0, ry0, rx1, ry1 in rules:
        overlap = min(x1, rx1) - max(x0, rx0)
        if overlap >= 0.5 * (rx1 - rx0) and -0.5 * pitch <= y0 - ry1 <= 2.5 * pitch:
            return True
    return False


def drop_tiny_blocks(blocks, line_h):
    """A text block lower than TINY_H of a line, with little or unreliable text, is a speck of ink (for
    example the rest of a line cut by a region edge), not text."""
    kept, n = [], 0
    for b in blocks:
        h = b["bbox"][3] - b["bbox"][1]
        text_like = b["type"] not in ("group", "picture", "table", "formula", "other")
        if text_like and line_h and h < TINY_H * line_h and \
                (len(plain(b["text"]).strip()) < 12 or b.get("ocr_conf", 100) < 70):
            n += 1
        else:
            kept.append(b)
    return kept, n


# ---- footers that are really footnotes -------------------------------------------------------
def nonstandard_format(b, edges):
    """Why a block that the detector called plain text may not be main text (a running title, a caption, a
    subtitle, a quotation, a note): its look differs from the body text. Reasons: italic, caps, bold, size
    (relative to the body text of the page: below 0.9 or above 1.1); 'centred' is added by mark_centred.
    Only a hint for review: the block keeps its type."""
    diff = [name for name in ("italic", "all_caps", "bold") if b.get(name)]
    rel = b.get("font_rel")
    if rel and (rel < 0.9 or rel > 1.1):
        diff.append("size")
    return [("caps" if d == "all_caps" else d) for d in diff]


def mark_centred(blocks):
    """Centred plain text (a caption, a running title, a subtitle) is not main text. 'Centred' = equal free
    space on both sides (each more than 6% of the column) measured against the margins of the BODY text of
    the same column (paragraph blocks of three lines or more), not against the block's own region."""
    for col in {b["column"] for b in blocks}:
        body = [b for b in blocks if b["column"] == col and b["type"] == "paragraph" and len(b.get("_ys", [])) >= 3]
        if not body:
            continue
        left = float(np.percentile([b["bbox"][0] for b in body], 10))
        right = float(np.percentile([b["bbox"][2] for b in body], 90))
        width, body_ids = max(right - left, 1), {id(b) for b in body}
        for b in blocks:
            if b["column"] != col or b["type"] != "paragraph" or id(b) in body_ids:
                continue
            gl, gr = b["bbox"][0] - left, right - b["bbox"][2]
            if gl > 0.06 * width and gr > 0.06 * width and abs(gl - gr) <= 0.08 * width and \
                    "centred" not in b.get("format_diff", []):
                b.setdefault("format_diff", []).append("centred")
                if "nonstandard_format" not in b["flags"]:
                    b["flags"].append("nonstandard_format")


def retype_footers(blocks, page_h):
    """A 'page footer' region that holds real text (several lines, a long text, a footnote marker) in the
    lower part of the page is a footnote that the detector took for a running footer. Left as it is, its
    text would be removed together with the running titles."""
    for b in blocks:
        if b["type"] != "header_footer" or not b["text"] or b["bbox"][1] < 0.6 * page_h:
            continue
        marker, rest = parse_footnote_start(b["text"])
        t = plain(b["text"])
        if len(b["_ys"]) >= 2 or len(t) >= 100 or (marker is not None and len(t) >= 30):
            b["type"], b["marker"], b["text"] = "footnote", marker, rest
            b["flags"].append("retyped_footer_as_footnote")
            if marker is None:
                b["flags"].append("footnote_without_marker")


# ---- superscripts (stage 2 uses these constants) ----------------------------------
ALWAYS_SUP = set("*†‡")    # in humanities texts these are (almost) always footnote marks, whatever their size
XH_LETTERS = set("аезиклмнопстхчшыьэюяжгвacemnorsuvwxz")     # lowercase letters without ascenders/descenders
XH_PER_EM, CAP_TO_XH = 0.47, 0.68   # rough: x-height ~ 0.47 em; x-height ~ 0.68 cap height (all-caps lines)
SNAP_MAX = 0.5             # a region edge that cuts a text line is moved by at most 0.5 line pitch
SKEW_MIN_TEXT = 0.08       # tilt is measured only on pages where text regions cover >= 8% of the page
CAPS_SHARE, CAPS_MIN_CHARS = 0.8, 10   # 'ALL CAPS' = 80% capital letters in text longer than 10 characters
TINY_H = 0.5               # a block lower than half a line is a speck, not text
SUP_H = 0.75               # superscript glyph: height < 75% of the line's tallest glyphs (p90)...
SUP_RAISE = 0.15           # ...and raised above the baseline by > 15% of it


def infer_sups(blocks):
    """Recovery for footnote marks that OCR or geometry missed: if a page has a footnote with marker N,
    but no superscript N was found in the text, a number N glued to the end of a word ('слово3') is
    converted to <sup>N</sup> and flagged for review."""
    markers = {b["marker"] for b in blocks if b["type"] == "footnote" and b.get("marker", "") and b["marker"].isdigit()}
    found = {m for b in blocks for m in b.get("footnote_refs", [])}
    for m in sorted(markers - found, key=int):
        for b in blocks:
            if b["type"] in ("paragraph", "abstract", "list_item", "caption") and b["text"]:
                new, n = re.subn(r"(?<=[^\W\d_])" + m + r"(?=[\s.,;:!?)»”\"]|$)", f"<sup>{m}</sup>", b["text"], count=1)
                if n:
                    b["text"] = new
                    b.setdefault("footnote_refs", []).append(m)
                    b["flags"].append("sup_inferred")
                    break


# ---- headings: hierarchy from several kinds of evidence ---------------------------------------
SIZE_TOL = 0.07            # font sizes within 7% count as the same size
MATCH_MIN = 0.6            # minimal title similarity to match an outline/contents entry with a heading
VOTE_TITLE = 0.85          # similarity at which a contents entry and a heading are surely the same line
CONF_MIN = 0.6             # a heading whose level is confirmed by less than this share of the evidence is flagged
HEAD_TYPES = ("heading", "title", "abstract_heading")
LEVEL_TYPES = ("heading", "title")                 # blocks that take part in the hierarchy


def norm_title(t):
    return re.sub(r"[\W_]+", " ", plain(t).lower().replace("ё", "е")).strip()


def title_similarity(a, b):
    """0..1; handles an outline title that contains extra words (author name) around the heading."""
    a, b = norm_title(a), norm_title(b)
    if not a or not b:
        return 0.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) >= 6 and short in long_:
        r = max(r, 0.75 + 0.25 * len(short) / len(long_))
    return r


def best_heading(title, page, heads, page_tol):
    best, best_s = None, 0.0
    for b in heads:
        if page is not None and abs(b["page"] - page) > page_tol:
            continue
        s = title_similarity(title, b["text"])
        if s > best_s:
            best, best_s = b, s
    return (best, best_s) if best_s >= MATCH_MIN else (None, best_s)


# ---- title pages (front matter) --------------------------------------------------------------
FRONT_RE = re.compile(r"\bISBN\b|\bISSN\b|издательство|редакционная коллегия|редколлегия|ответственный редактор|"
                      r"рецензент|тираж|утверждено|рекомендовано|печатается по|©|copyright|all rights reserved", re.I)
SECTION_START_RE = re.compile(r"^\W*(введение|предисловие|от\s+редактор\w*|от\s+автор\w*|глава|часть|раздел|§|"
                              r"introduction|preface|chapter|part)\b", re.I)
FRONT_BODY_LINES = 10      # a page with at least this many lines of running text is a content page
FRONT_MARKED_MAX = 25      # ...unless it carries imprint markers and is not full of text
FRONT_SCAN_PAGES = 10


def front_matter_pages(blocks, outline_pages):
    """Title pages (cover, title page, imprint) give false headings: the title of the volume, authors,
    editors, place and year. A page is front matter if it precedes the first CONTENT page. A content page
    has running text (FRONT_BODY_LINES lines), or a heading listed in the PDF outline, or a heading that
    starts a section ('Введение', 'Глава 1'...). Imprint markers (ISBN, 'издательство', 'ответственный
    редактор'...) postpone the content start unless the page is full of text. If no content page is found
    in the first FRONT_SCAN_PAGES pages nothing is treated as front matter. The one case that cannot be told
    from a title page: a lone chapter-title page at the very start, without outline entry or section word."""
    front = []
    for p in sorted({b["page"] for b in blocks})[:FRONT_SCAN_PAGES]:
        pb = [b for b in blocks if b["page"] == p]
        body = sum(len(b.get("_ys", [])) for b in pb if b["type"] in ("paragraph", "abstract", "keywords", "list_item", "note"))
        marked = bool(FRONT_RE.search(" ".join(plain(b["text"]) for b in pb)))
        starts = p in outline_pages or any(SECTION_START_RE.match(plain(b["text"])) for b in pb if b["type"] in LEVEL_TYPES and b["text"])
        if (body >= FRONT_BODY_LINES and (not marked or body >= FRONT_MARKED_MAX)) or (starts and not marked):
            return set(front)
        front.append(p)
    return set()


def mark_title_pages(blocks, front):
    for b in blocks:
        if b["page"] in front and b["type"] in HEAD_TYPES:
            b["type"] = "front_matter"
            b["flags"].append("front_matter_heading")


# ---- consecutive headings: one heading in several blocks, author lines, titles that are names ----------
LABEL_ONLY_RE = re.compile(r"^\W*(глава|часть|раздел|книга|отдел|chapter|part|section|§)\s*[0-9IVXLCDMivxlcdm]+\W*$", re.I)
NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s")       # arabic numbers only: Roman numerals are misread on bad scans
RUN_GAP = 6.0              # headings closer than this many line heights belong to one title area (a 'run')
MERGE_GAP = 2.5            # ...and are parts of one heading if closer than this (and look alike)
SERVICE_WORDS = {"глава", "часть", "раздел", "книга", "отдел", "приложение", "таблица", "рис", "табл", "стр",
                 "chapter", "part", "section", "table", "fig"}
ROMAN_CONFUSABLE = set("ПИНШЧХУТГЦ")   # Cyrillic letters that OCR makes of the Roman numerals I, II, III, IV, X...
NAME_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\-]*[.,]?")
INITIAL_RE = re.compile(r"[А-ЯЁA-Z][а-яёa-z]?")                                  # 'А', 'Ал', 'Юл'
SURNAME_RE = re.compile(r"[А-ЯЁA-Z][а-яёa-zА-ЯЁA-Z]{2,}(?:-[А-ЯЁA-Z][а-яёa-zА-ЯЁA-Z]{2,})*")   # also Иванов-Петров, ИВАНОВ
PATRONYMIC_RE = re.compile(r"(?:ович|евич|ьич|овна|евна|ична)$", re.I)


def _name_tokens(text):
    """Tokens of a possible person's name: (kind, raw, terminated, letters). kind: init / surname / sep."""
    out = []
    for raw in NAME_TOKEN_RE.findall(text.replace("&", " и ")):
        w = raw.rstrip(".,")
        term = raw != w
        if w.lower() in ("и", "and"):
            out.append(("sep", raw, term, w))
        elif INITIAL_RE.fullmatch(w) and (term or len(w) == 1):      # 'А.', 'А' (lost dot); 'Ал.' needs its dot
            out.append(("init", raw, term, w))
        elif SURNAME_RE.fullmatch(w):
            out.append(("surname", raw, term, w))
        else:
            return None
    return out


def parse_name(text):
    """Is this line a person's name (or a list of names)? Accepted: initials + surname ('А. П. Иванов',
    'Ал. Юл. Иванов-Петров'), surname + initials ('Иванов-Петров А. Б.'), first name + patronymic (+ surname).
    A dot misread as a comma or lost in ONE initial is tolerated. NOT accepted: digits, service words ('Глава I.'),
    a Latin initial before a Cyrillic surname ('I. Методы' is a Roman numeral), a single initial without
    its dot, more than three initials. Returns None or {'strong', 'confusable'}: strong = every person has
    two or more initials (or a full name with patronymic); confusable = a single initial that OCR makes
    of a Roman numeral ('П. Методы' for 'II. Методы')."""
    t = plain(text).strip(" *†‡\u00a0")
    if not t or re.search(r"\d", t) or len(t) > 90:
        return None
    toks = _name_tokens(t)
    if not toks or any(tok[3].lower() in SERVICE_WORDS for tok in toks):
        return None
    i, n, people = 0, len(toks), []
    cyr = lambda s: bool(re.search("[А-Яа-яЁё]", s))
    while i < n:
        if toks[i][0] == "sep":
            i += 1
            continue
        j = i
        while j < n and toks[j][0] == "init" and j - i < 3:                    # initials + surname
            j += 1
        if j > i and j < n and toks[j][0] == "surname":
            people.append((toks[i:j], toks[j]))
            i = j + 1
            continue
        if toks[i][0] == "surname":
            j = i + 1
            while j < n and toks[j][0] == "init" and j - i - 1 < 3:            # surname + initials
                j += 1
            if j > i + 1:
                people.append((toks[i + 1:j], toks[i]))
                i = j
                continue
            if i + 1 < n and toks[i + 1][0] == "surname" and PATRONYMIC_RE.search(toks[i + 1][3]) and len(toks[i + 1][3]) > 5:
                people.append(("full", toks[i]))                              # first name + patronymic (+ surname)
                i += 2
                if i < n and toks[i][0] == "surname" and not PATRONYMIC_RE.search(toks[i][3]):
                    i += 1
                continue
        return None
    if not people:
        return None
    strong, confusable = True, False
    for p in people:
        if p[0] == "full":
            continue
        inits, surname = p
        if cyr(surname[3]) != all(cyr(x[3]) for x in inits):                  # script mismatch: Latin initial, Cyrillic surname
            return None
        if sum(1 for x in inits if x[2]) < max(len(inits) - 1, 1):            # at most one lost dot, at least one dot
            return None
        if len(inits) < 2:
            strong = False
            confusable |= inits[0][3] in ROMAN_CONFUSABLE
    return {"strong": strong, "confusable": confusable}


def _size(b):
    return b.get("font_rel") or b.get("font_size_pt") or 1.0


def _author_score(info, b, main):
    """Evidence that a name-like line is an author line next to a title (needs >= 2): two or more initials
    or a full name +2; italic +1; smaller than the title +1, bigger than the title -2; a single initial that
    OCR makes of a Roman numeral -2."""
    s = 2 if info["strong"] else 0
    s += 1 if b.get("italic") else 0
    if main is not None:
        rb, rm = _size(b), _size(main)
        s += 1 if rb < rm * (1 - SIZE_TOL) else (-2 if rb > rm * (1 + SIZE_TOL) else 0)
    return s - 2 * info["confusable"]


def merge_heading_runs(blocks, page_w=None):
    """Heading blocks that follow each other without text between (a 'run': the title area of an article or
    a chapter) are sorted out.
    1. Parts of one heading are MERGED into one block: a label alone on its line ('Глава 3.') with the
       following title, and a title wrapped into two regions (same look, small gap, the first not finished).
       A line that looks like a name is never merged.
    2. A name-like line next to a title is an author (type 'author', not a heading), whether it stands above or
       below the title. Weak evidence (single initial, bigger than the title...) keeps it a heading.
    3. A run in which EVERY block looks like a name: the heading cannot be missing while the name stays
       (a title without name is possible, a name without title is not). One block: it is the heading (a
       biography). Several: the title is the one that is not smaller than the others, not left-aligned while
       another is centred, with the look of the titles found next to confirmed authors elsewhere in the
       document, otherwise the last one; a choice made by default is flagged 'author_title_uncertain'.
    page_w: {page: width} for the alignment test (optional)."""
    runs, cur = [], []
    for b in blocks:
        ok = b["type"] in LEVEL_TYPES and b["text"]
        if ok and cur and cur[-1]["page"] == b["page"]:
            prev = cur[-1]
            line_h = (prev["bbox"][3] - prev["bbox"][1]) / max(len(prev.get("_ys", [])), 1)
            if b["bbox"][1] - prev["bbox"][3] <= RUN_GAP * line_h:
                cur.append(b)
                continue
        if cur:
            runs.append(cur)
        cur = [b] if ok else []
    if cur:
        runs.append(cur)

    drop, refs, pending = set(), [], []
    for run in runs:
        info = {id(b): parse_name(b["text"]) for b in run}
        # 1. parts of one heading
        i = 1
        while i < len(run):
            prev, b = run[i - 1], run[i]
            if info.get(id(prev)) or info.get(id(b)):
                i += 1
                continue
            line_h = (prev["bbox"][3] - prev["bbox"][1]) / max(len(prev.get("_ys", [])), 1)
            ptext, btext = plain(prev["text"]).strip(), plain(b["text"]).strip()
            same = bool(prev["bold"]) == bool(b["bold"]) and bool(prev["all_caps"]) == bool(b["all_caps"]) \
                and abs(_size(prev) / _size(b) - 1) < SIZE_TOL
            wrapped = same and not re.search(r"[.!?:]$", ptext) and not NUM_RE.match(btext)
            if b["bbox"][1] - prev["bbox"][3] <= MERGE_GAP * line_h and (LABEL_ONLY_RE.match(ptext) or wrapped):
                main = b if len(btext) >= len(ptext) else prev                   # the longer part gives the look
                for k in ("font_size_pt", "font_rel", "bold", "italic", "all_caps"):
                    if k in main:
                        prev[k] = main[k]
                prev["text"] = prev["text"].rstrip() + " " + b["text"].lstrip()
                prev["bbox"] = [min(prev["bbox"][0], b["bbox"][0]), min(prev["bbox"][1], b["bbox"][1]),
                                max(prev["bbox"][2], b["bbox"][2]), max(prev["bbox"][3], b["bbox"][3])]
                prev["_ys"] = prev.get("_ys", []) + b.get("_ys", [])
                prev["flags"] = sorted(set(prev["flags"]) | set(b["flags"]) | {"heading_merged"})
                prev["merged_regions"] = prev.get("merged_regions", [prev["region_id"]]) + [b["region_id"]]
                drop.add(id(b))
                del run[i]
                continue
            i += 1
        names = [b for b in run if info.get(id(b))]
        others = [b for b in run if not info.get(id(b))]
        if not names:
            continue
        if others:                                                       # 2. a title with author lines
            main = max(others, key=_size)
            confirmed = [b for b in names if _author_score(info[id(b)], b, main) >= 2]
            for b in confirmed:
                b["type"] = "author"
                b["flags"].append("author_line")
            if confirmed:
                refs += others
        elif len(names) >= 2:                                            # 3. only names: one of them is the title
            pending.append(run)

    refs = [r for r in refs if r["type"] in LEVEL_TYPES]
    matches_ref = lambda b: any(bool(b["bold"]) == bool(r["bold"]) and bool(b["all_caps"]) == bool(r["all_caps"])
                                and abs(_size(b) / _size(r) - 1) < SIZE_TOL for r in refs)
    for run in pending:
        page = run[0]["page"]
        W = (page_w or {}).get(page)
        body = [x for x in blocks if x["page"] == page and x["type"] in ("paragraph", "list_item", "abstract")]
        left0 = float(np.median([x["bbox"][0] for x in body])) if body else None
        is_left = lambda b: W and left0 is not None and abs(b["bbox"][0] - left0) <= 0.03 * W
        is_centred = lambda b: W and not is_left(b) and abs((b["bbox"][0] + b["bbox"][2]) / 2 - W / 2) <= 0.06 * W
        biggest = max(_size(b) for b in run)
        ok = [b for b in run if _size(b) >= biggest * (1 - SIZE_TOL)]                      # not smaller than a name
        aligned = [b for b in ok if not (is_left(b) and any(is_centred(o) for o in run if o is not b))]
        ok = aligned or ok                                                  # the rules contradict each other: flagged below
        by_look = [b for b in ok if matches_ref(b)]
        title = (by_look or ok)[-1]                                                         # by default the last one
        sure = (len(ok) == 1 or len(by_look) == 1) and bool(aligned)
        for b in run:
            if b is title:
                if not sure:
                    b["flags"].append("author_title_uncertain")
            else:
                b["type"] = "author"
                b["flags"].append("author_line")
                if not sure:
                    b["flags"].append("author_title_uncertain")
    return [b for b in blocks if id(b) not in drop]


# ---- the hierarchy ---------------------------------------------------------------------------------
def heading_categories(heads):
    """Headings with (nearly) the same look form a category: (size cluster, ALL CAPS, bold). The size is
    relative to the body text of the page when available (font_rel), so the scale of the scan does not matter."""
    use_rel = all(h.get("font_rel") for h in heads)
    size = (lambda h: h["font_rel"]) if use_rel else (lambda h: h["font_size_pt"])
    clusters = []
    for s in sorted({size(h) for h in heads}, reverse=True):
        if clusters and s >= clusters[-1][-1] * (1 - SIZE_TOL):
            clusters[-1].append(s)
        else:
            clusters.append([s])
    cid = {s: i for i, c in enumerate(clusters) for s in c}
    cats = {}
    for h in heads:
        h["_cat"] = (cid[size(h)], bool(h["all_caps"]), bool(h["bold"]))
        cats.setdefault(h["_cat"], []).append(h)
    return cats


def format_levels(cats):
    """Heuristic ranking: larger size above smaller, ALL CAPS above lower case, bold above regular
    (unreliable: small capitals are often ABOVE larger lower-case headings, so it is only one witness)."""
    ranked = sorted(cats, key=lambda c: (c[0], not c[1], not c[2]))
    return {c: i + 1 for i, c in enumerate(ranked)}


def order_levels(heads):
    """Subordination from the ORDER of appearance: a category that is new when it appears is nested under
    the previous one; a category seen before closes everything nested in it (a stack, like the outline
    algorithm of HTML). Returns the level of every heading and the most common level of each category."""
    stack, per = [], []
    for h in heads:
        c = h["_cat"]
        if c in stack:
            del stack[stack.index(c) + 1:]
        else:
            stack.append(c)
        per.append(len(stack))
    by_cat = {}
    for h, lv in zip(heads, per):
        by_cat.setdefault(h["_cat"], []).append(lv)
    return per, {c: Counter(v).most_common(1)[0][0] for c, v in by_cat.items()}


def numbering_levels(heads, base):
    """Levels implied by arabic numbering ('1.', '1.1', '1.2', '2.'), counted from the last UNNUMBERED
    heading: the first numbered heading of a series sits one level below it, '1.1' one below '1.', a
    sibling ('1.2') on the level of '1.1'. An unnumbered heading ends the series. base = provisional
    level of every heading (needed for the unnumbered anchors)."""
    res, anchor, series = {}, 0, {}
    for i, h in enumerate(heads):
        m = NUM_RE.match(plain(h["text"]))
        if not m:
            anchor, series = base[i], {}
            continue
        d = m.group(1).count(".") + 1
        lvl = series.get(d) or (series[d - 1] + 1 if d - 1 in series else anchor + 1)   # a series starts under the anchor
        series = {k: v for k, v in series.items() if k <= d}
        series[d] = lvl
        res[i] = lvl
    return res


def concordance(final, src, cat):
    """Share of the other categories whose order relative to this one is the same in the source as in the
    final result (the scales of the sources differ, so levels are not compared directly)."""
    if cat not in src:
        return None
    others = [d for d in final if d != cat and d in src]
    if not others:
        return 1.0
    sg = lambda x: (x > 0) - (x < 0)
    return sum(sg(final[cat] - final[d]) == sg(src[cat] - src[d]) for d in others) / len(others)


def match_levels(entries, heads, key, page_tol):
    """Attach the level of outline / contents entries to the headings they match (h['_abs'][key])."""
    matched, unmatched = 0, []
    for e in entries:
        h, s = best_heading(e["title"], e.get("page"), heads, page_tol if e.get("page") is not None else 10 ** 6)
        if h is None:
            unmatched.append(f"{e['title']} (p. {e.get('page') or e.get('printed_page')})")
            continue
        matched += 1
        h.setdefault("_abs", {}).setdefault(key, e["level"])
        e["_block"], e["match"] = h, round(s, 2)
    return matched, unmatched


def build_hierarchy(blocks, toc, contents):
    """Level of every heading from all the evidence we have.
    Absolute evidence (they say the level itself): the PDF outline, then the printed contents. If one of them
    matches enough headings it is the PRIMARY source: matched headings take its level, the other headings get
    the level of the category (same look) from the matched members of that category.
    Without them the order of appearance gives the hierarchy.
    The other witnesses (order, formatting, numbering, the detector's 'title' label) do not decide when a primary
    source exists; they measure the CONFIDENCE: a heading whose level they contradict is flagged for review."""
    qc = {}
    heads = [b for b in blocks if b["type"] in LEVEL_TYPES and b["text"] and b.get("font_size_pt")]
    for h in [h for h in heads if CONTENTS_RE.match(plain(h["text"]).strip())]:        # 'Оглавление' is not a section
        h["heading_level"], h["heading_level_source"] = 1, "contents_heading"
        heads.remove(h)
    if not heads:
        return qc
    for h in heads:
        h["_abs"] = {}
    cats = heading_categories(heads)
    fmt = format_levels(cats)
    order_h, order_c = order_levels(heads)
    detector = {c: 1 for c, hs in cats.items() if all(h["label"] == "title" for h in hs)}
    warnings = []

    # --- absolute evidence
    items = [{"title": it["title"], "page": it["page"], "level": it["level"]}
             for it in toc["items"] if not it.get("suspicious") and it.get("page")]
    o_matched, o_unmatched = match_levels(items, heads, "outline", 1) if items else (0, [])
    outline_ok = o_matched >= 3 and o_matched / len(items) >= 0.5
    if items:
        qc["outline_check"] = {"entries": len(toc["items"]), "usable": len(items), "matched": o_matched,
                               "unmatched": o_unmatched[:30], "used": outline_ok, "warnings": []}
        if not outline_ok:
            qc["outline_check"]["warnings"].append(
                f"outline not used: only {o_matched} of {len(items)} entries were found among the headings")
        elif not toc["valid"]:
            qc["outline_check"]["warnings"].append("the outline looks doubtful (service entries, wrong order), "
                                                   "but most of its entries agree with the headings")
    contents_ok = False
    if contents:
        c_matched, c_unmatched = bind_printed_contents(contents, blocks, heads)
        contents_ok = c_matched >= 3 and c_matched / len(contents["entries"]) >= 0.5 and not contents.get("ignored")
        qc["contents_check"] = {"entries": len(contents["entries"]), "matched": c_matched,
                                "unmatched": c_unmatched[:30], "used": contents_ok,
                                "warnings": contents.get("warnings", [])}
    primary = "outline" if outline_ok else "contents" if contents_ok else None

    # --- levels of the categories
    final_c = {}
    if primary:
        for c, hs in cats.items():
            lv = [h["_abs"][primary] for h in hs if primary in h["_abs"]]
            if lv:
                final_c[c] = Counter(lv).most_common(1)[0][0]
        shifts = [final_c[c] - order_c[c] for c in final_c]
        shift = int(round(float(np.median(shifts)))) if shifts else 0
        for c in cats:                                       # categories without any matched member
            final_c.setdefault(c, max(1, order_c[c] + shift))
    else:
        used = sorted(set(order_c.values()))                 # compress gaps
        final_c = {c: used.index(v) + 1 for c, v in order_c.items()}
    for h in heads:
        lvl = h["_abs"].get(primary) if primary else None
        h["heading_level"] = lvl if lvl else final_c[h["_cat"]]
        h["heading_level_source"] = primary if lvl else (f"{primary}+look" if primary else "order")

    # --- witnesses and confidence
    base = [h["heading_level"] for h in heads]
    num = numbering_levels(heads, base)
    scores = {c: [] for c in cats}
    for src in (order_c, fmt, detector):
        for c in cats:
            s = concordance(final_c, src, c)
            if s is not None:
                scores[c].append(s)
    for i, h in enumerate(heads):
        votes = {"order": order_c[h["_cat"]], "format": fmt[h["_cat"]]}
        sc = list(scores[h["_cat"]])
        for key, val in (("outline", h["_abs"].get("outline")), ("contents", h["_abs"].get("contents")),
                         ("numbering", num.get(i))):
            if val is not None and key != primary:           # the primary source is the answer, not a witness
                votes[key] = val
                sc.append(1.0 if val == h["heading_level"] else 0.0)
        h["heading_confidence"] = round(sum(sc) / len(sc), 2) if sc else None
        contradicted = any(votes.get(k) not in (None, h["heading_level"]) for k in ("outline", "contents", "numbering"))
        if contradicted or (h["heading_confidence"] is not None and h["heading_confidence"] < CONF_MIN):
            h["flags"].append("heading_level_uncertain")        # a concrete witness (outline, contents, numbering)
            h["level_votes"] = votes                            # disagrees, or the evidence is mostly against
        if h["_abs"].get("outline"):
            h["toc_level"] = h["_abs"]["outline"]
    levels = {}
    for c, hs in cats.items():
        levels[c] = {"level": final_c[c], "size_rel_cluster": c[0] + 1, "caps": c[1], "bold": c[2], "count": len(hs),
                     "first_page": hs[0]["page"]}
    fmt_scores = [concordance(final_c, fmt, c) for c in cats]
    if len(cats) > 1 and np.mean([s for s in fmt_scores if s is not None]) < CONF_MIN:
        warnings.append("formatting (size, caps, bold) and the order of the headings disagree: the hierarchy "
                        "rests on the order of appearance (primary source: %s)" % (primary or "none"))
    n_uncertain = sum(1 for h in heads if "heading_level_uncertain" in h["flags"])
    qc["hierarchy"] = {"primary_source": primary, "headings": len(heads), "levels": max(final_c.values()),
                       "uncertain": n_uncertain, "categories": sorted(levels.values(), key=lambda d: (d["level"], d["size_rel_cluster"])),
                       "warnings": warnings}
    for h in heads:
        h.pop("_cat", None)
        h.pop("_abs", None)
    return qc


# ---- the contents printed in the document -------------------------------------------------------
CONTENTS_RE = re.compile(r"^\W*(оглавление|содержание|contents|table\s+of\s+contents)\W*$", re.I)
ENTRY_RE = re.compile(r"^(?P<title>.*?\S)\s*(?P<lead>[.…·_\-–—]{2,})?\s*(?P<page>\d{1,4}|[IVXLCivxlc]{1,7})\s*$")


def roman_to_int(s):
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    s, total = s.lower(), 0
    for a, nxt in zip(s, s[1:] + " "):
        total += -vals[a] if nxt in vals and vals[nxt] > vals[a] else vals[a]
    return total


def read_printed_contents(ocr_pages):
    """Entries 'title ..... page' of the printed contents (оглавление / содержание). Like a bookmark outline,
    but read from the page: dot leaders removed, the page label split off (arabic, or roman after leaders),
    wrapped entries joined until a line that carries a page label. Level hint: the indentation of the entry
    (clusters of x0); if all entries have the same indentation, the depth of a dotted number ('2.1')."""
    start = None
    for i, pg in enumerate(ocr_pages):
        for r in pg["regions"]:
            if r["label"] in ("section-header", "title", "text", "document-index") and r.get("lines"):
                t = plain(" ".join(l["text"] for l in r["lines"] if not l.get("dup"))).strip()
                if len(t) < 40 and CONTENTS_RE.match(t):
                    start = i
                    break
        if start is not None:
            break
    if start is None:
        return None
    entries, pages = [], []
    for pg in ocr_pages[start:start + 8]:
        lines = [l for r in pg["regions"] if r["label"] not in ("page-header", "page-footer")
                 for l in r.get("lines", []) if not l.get("dup")]
        lines.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
        if not lines:
            continue
        right = float(np.percentile([l["bbox"][2] for l in lines], 90))
        found, pending = [], ""
        for l in lines:
            t = plain(l["text"]).strip()
            m = ENTRY_RE.match(t)
            if m and any(c.isalpha() for c in m["title"]) and not CONTENTS_RE.match(t):
                roman = not m["page"].isdigit()
                if not (roman and not m["lead"]) and (m["lead"] or l["bbox"][2] >= right - 0.04 * pg["width"]):
                    found.append({"title": (pending + " " + m["title"]).strip(),
                                  "printed_page": roman_to_int(m["page"]) if roman else int(m["page"]),
                                  "roman": roman, "_x0": l["bbox"][0], "_h": l["ref_h"]})
                    pending = ""
                    continue
            if not CONTENTS_RE.match(t):
                pending = (pending + " " + t)[-200:] if len(t) < 120 else ""
        if len(found) < 3 and pg is not ocr_pages[start]:
            break                                           # the contents ended on the previous page
        if found:
            entries += found
            pages.append(pg["page"])
    if not entries:
        return None
    tol = 0.8 * float(np.median([e["_h"] for e in entries]))
    xs = []
    for x in sorted({round(e["_x0"]) for e in entries}):
        if not xs or x - xs[-1] > tol:
            xs.append(x)
    for e in entries:
        m = NUM_RE.match(e["title"] + " ")
        if len(xs) > 1:
            e["level"] = 1 + max(j for j, x in enumerate(xs) if x <= e["_x0"] + tol)
        else:
            e["level"] = m.group(1).count(".") + 1 if m else 1       # one indentation: dotted numbers give the depth
    arabic = [e["printed_page"] for e in entries if not e["roman"]]
    growing = sum(b >= a for a, b in zip(arabic, arabic[1:])) / max(len(arabic) - 1, 1)
    res = {"pages": pages, "entries": entries, "warnings": []}
    if growing < 0.7:                                       # page numbers do not grow: an alphabetical index
        res["ignored"] = True
        res["warnings"].append("the list looks like an alphabetical index (page numbers do not grow): not used")
    return res


def bind_printed_contents(contents, blocks, heads):
    """Tie the printed page labels to PDF pages. The offset (pdf page - printed page) is VOTED by the entries
    whose title is practically identical with a detected heading, separately for arabic and roman labels;
    without two agreeing votes the arabic offset is taken from the page-number blocks, and if that fails
    the entries are matched without pages. Returns (matched, unmatched titles)."""
    entries = contents["entries"]
    outside = [h for h in heads if h["page"] not in contents["pages"]]
    offsets = {}
    for roman in (False, True):
        votes = Counter(h["page"] - e["printed_page"] for e in entries if e["roman"] == roman
                        for h in outside if title_similarity(e["title"], h["text"]) >= VOTE_TITLE)
        if votes:
            off, cnt = votes.most_common(1)[0]
            if cnt >= 2 and cnt / sum(votes.values()) >= 0.5:
                offsets[roman] = off
    if False not in offsets:
        offs = [b["page"] - int(re.sub(r"\D", "", b["text"])) for b in blocks
                if b["type"] == "page_number" and re.sub(r"\D", "", b["text"])]
        if offs:
            off, cnt = Counter(offs).most_common(1)[0]
            if cnt / len(offs) >= 0.5:
                offsets[False] = off
    if False not in offsets:
        contents["warnings"].append("printed page numbers could not be tied to PDF pages: entries matched by title only")
    for i, e in enumerate(entries):
        off = offsets.get(e["roman"])
        e["page"] = e["printed_page"] + off if off is not None else None
        nxt = entries[i + 1] if i + 1 < len(entries) else None
        o2 = offsets.get(nxt["roman"]) if nxt else None
        e["end_page"] = nxt["printed_page"] + o2 if nxt and o2 is not None else None
    if contents.get("ignored"):
        return 0, []
    matched, unmatched = match_levels(entries, outside, "contents", 1)
    if unmatched and len(unmatched) / len(entries) > 0.3:
        contents["warnings"].append(f"{len(unmatched)} of {len(entries)} contents entries were not found among the headings")
    return matched, unmatched


# ---- abstract, keywords (stage 3) ---------------------------------------------------
KEYWORDS_RE = re.compile(r"^\W*(ключевые\s+слова|keywords?|key\s+words)\s*[:.\-–—]?\s*", re.I)
ABSTRACT_HEAD_RE = re.compile(r"^\W*(аннотация|резюме|abstract|summary)\s*[:.\-–—]?\s*", re.I)
ABSTRACT_INLINE_RE = re.compile(r"^\W*(аннотация|резюме|abstract|summary)\s*[:.\-–—]\s*", re.I)
FRONT_NOISE_RE = re.compile(r"\b(УДК|ББК|UDC|DOI|ISSN)\b|doi:|©", re.I)
ABSTRACT_MIN_CHARS = 200   # a paragraph placed before the keywords counts as abstract if at least this long
ABSTRACT_MAX_BLOCKS = 3


def script_of(text):
    """'cyrillic' / 'latin' / 'mixed' by the share of letters (to tell Russian and English abstracts apart)."""
    t = plain(text)
    cyr = sum("\u0400" <= c <= "\u04ff" for c in t)
    lat = sum(c.isascii() and c.isalpha() for c in t)
    if cyr + lat < 5:
        return None
    r = cyr / (cyr + lat)
    return "cyrillic" if r > 0.8 else "latin" if r < 0.2 else "mixed"


def mark_front_matter(blocks):
    """Keywords and abstract.
    * 'Ключевые слова:' / 'Keywords:' at the start of a block -> type keywords (+ list of words), whatever
      the detector called it. The paragraphs right before it (long, not UDC/DOI lines, up to 3) are the
      abstract -> flag abstract_by_position (the position is the only evidence).
    * 'Аннотация' / 'Abstract' as a heading -> abstract_heading, the paragraphs after it are the abstract;
      as a paragraph start ('Abstract. ...') -> that paragraph is the abstract (marker in the text)."""
    skip = ("header_footer", "page_number")
    for i, b in enumerate(blocks):
        if b["type"] not in ("paragraph", "heading", "other", "list_item") or not b["text"]:
            continue
        t = plain(b["text"]).strip()
        m = KEYWORDS_RE.match(t)
        if m and len(t) < 700:
            b["type"], b["script"] = "keywords", script_of(t[m.end():])
            b["keywords"] = [k.strip(" .") for k in re.split(r"[;,]", t[m.end():]) if k.strip(" .")]
            j, count = i - 1, 0
            while j >= 0 and count < ABSTRACT_MAX_BLOCKS:
                p = blocks[j]
                if p["type"] in skip:
                    j -= 1
                    continue
                if p["type"] != "paragraph" or p["page"] != b["page"] or FRONT_NOISE_RE.search(p["text"]) \
                        or len(p["text"]) < ABSTRACT_MIN_CHARS:
                    break
                p["type"], p["script"] = "abstract", script_of(p["text"])
                p["flags"].append("abstract_by_position")
                count, j = count + 1, j - 1
            continue
        m = ABSTRACT_HEAD_RE.match(t)
        if m and b["type"] == "heading" and len(t) - m.end() < 3:
            b["type"] = "abstract_heading"
            j, count = i + 1, 0
            while j < len(blocks) and count < 5:
                q = blocks[j]
                if q["type"] in skip:
                    j += 1
                    continue
                if q["type"] != "paragraph" or KEYWORDS_RE.match(plain(q["text"])):
                    break
                q["type"], q["script"] = "abstract", script_of(q["text"])
                count, j = count + 1, j + 1
        elif b["type"] == "paragraph" and ABSTRACT_INLINE_RE.match(t) and len(t) > 60:
            b["type"], b["script"] = "abstract", script_of(t)


# ---- notes, footnotes, citations, bibliography (stage 3) ------------------------------
NOTES_HEADING_RE = re.compile(r"^\W*(примечани\w+|сноски|notes?|endnotes|комментарии)\W*$", re.I)
BIB_HEADING_RE = re.compile(r"^\W*(список\s+литературы|литература|библиографи\w+|список\s+источников|"
                            r"источники|references|bibliography)\W*$", re.I)
BIB_ENTRY_RE = re.compile(r"^\s*\[?(\d{1,3})[.\])]\s+\S")
CITE_RE = re.compile(r"\[(\d{1,3}(?:\s*[,;–\-]\s*\d{1,3})*)\]")


def citation_numbers(text):
    """'[3]', '[1, 4]', '[5–7]' -> [3], [1, 4], [5, 6, 7] (bracketed numbers only)."""
    nums = []
    for g in CITE_RE.findall(plain(text)):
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
                      c["detector_blur"], c["coverage_check"], c["ocr_lang"], c["ocr_scale"], PIPELINE_VERSION])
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
    if nature == "digital" and layer["verdict"] == "good":
        warnings.append("born-digital PDF with a good text layer: text, fonts and sizes could be read from the "
                        "PDF directly (not implemented in this version; OCR is used)")
    elif nature == "digital":
        warnings.append(f"digital PDF, but its text layer is {layer['verdict']} (probably broken font encoding): "
                        f"the text can only come from OCR")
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
    return [{"label": norm_label(model.config.id2label[int(lab)]),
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
        a["overlaps"] = [b["id"] for b in regs if b is not a and CONTAINER_LABELS.isdisjoint((a["label"], b["label"]))
                         and _inter(a["bbox"], b["bbox"]) > 0 and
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
    pitch = int(0.015 * h)
    if ac[0] > 0 and hi > lo + 3:
        ac = ac / ac[0]
        seg = ac[lo:hi]
        peaks = [lo + k for k in range(1, len(seg) - 1) if seg[k] > seg[k - 1] and seg[k] >= seg[k + 1] and seg[k] > 0.1]
        if peaks:                                     # first STRONG peak = one line (the maximum may be 2 lines)
            top = max(ac[p] for p in peaks)
            pitch = next(p for p in peaks if ac[p] >= 0.6 * top)
    return {"ink": ink, "scale": scale, "pitch": pitch, "rules": rules}


def estimate_skew(ink):
    """Tilt of the text lines as a slope dy/dx (y down) and the disagreement between the page halves
    (large = page not rigid, e.g. a curved book page). The ink mask is sheared (y' = y - s*x) for many
    values of s; the right s makes the row profile sharpest, because the gaps between lines are
    straight again. Uses the white gaps of the whole page, not a single line or margin."""
    h, w = ink.shape
    f = 600 / w if w > 600 else 1.0
    small = (cv2.resize(ink * 255, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > 60).astype(np.uint8)

    def sharp(img, sl):
        hh, ww = img.shape
        pad = int(abs(sl) * ww) + 2
        M = np.float32([[1, 0, 0], [-sl, 1, max(sl, 0) * ww]])
        p = cv2.warpAffine(img, M, (ww, hh + pad)).sum(axis=1).astype(np.float64)
        return float((p ** 2).sum())

    def best(img):
        coarse = np.arange(-0.05, 0.0501, 0.005)
        c = coarse[int(np.argmax([sharp(img, sl) for sl in coarse]))]
        fine = np.arange(c - 0.005, c + 0.00501, 0.0005)
        return float(fine[int(np.argmax([sharp(img, sl) for sl in fine]))])

    H, W = small.shape
    return best(small), abs(best(small[:, :W // 2]) - best(small[:, W // 2:]))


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
        if r["label"] in CONTAINER_LABELS:               # a container does not cover the text inside it
            continue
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
    return sum(_inter(blob, r["bbox"]) for r in regions if r["label"] not in CONTAINER_LABELS) / max(_area(blob), 1) > 0.5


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
        skew, skew_spread = estimate_skew(geo["ink"])       # tilt of the text lines (used by OCR and stage 3)
        if abs(np.degrees(np.arctan(skew))) < SKEW_DEAD_DEG:            # dead zone: below ~0.1 deg it is noise
            skew = 0.0
        if abs(np.degrees(np.arctan(skew_spread))) < SKEW_DEAD_DEG:
            skew_spread = 0.0
        n_snapped = snap_regions_to_ink(regions, geo)       # detector edges that cut a text line are moved to the ink
        recovered = added = 0
        if cfg["coverage_check"]:
            regions = resolve_overlaps(regions)                       # clean first, then check coverage
            for blob in uncovered_blobs(geo, regions):
                new = recover_blob(det_img, blob, cfg["detector_threshold"])   # 1) retry detector on a crop
                if new:
                    regions += new
                    recovered += 1
                if not blob_covered(blob, regions) and not is_edge_artifact(blob, W, H):    # 2) last resort: own region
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
        text_area = sum(_area(r["bbox"]) for r in regions if r["label"] in OCR_LABELS)
        if text_area < SKEW_MIN_TEXT * W * H:               # figures and captions only: the tilt cannot be measured
            skew = skew_spread = 0.0
        write_json(out, {"page": p, "width": W, "height": H, "dpi": dpi, "line_pitch_px": round(geo["pitch"] / s, 1),
                         "skew_tan": round(skew, 5), "skew_deg": round(float(np.degrees(np.arctan(skew))), 2),
                         "skew_spread_deg": round(float(np.degrees(np.arctan(skew_spread))), 2),
                         "rules": [[round(v, 1) for v in r] for r in geo["rules"]], "regions": regions,
                         "recovered_by_detector": recovered, "added_by_geometry": added,
                         "snapped_regions": n_snapped}, doc)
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


TESSDATA_DIRS = ["/usr/share/tesseract-ocr/*/tessdata", "/usr/share/tessdata", "/usr/local/share/tessdata",
                 "/usr/share/tesseract/tessdata", "/opt/homebrew/share/tessdata",
                 # inside toolbox/distrobox containers the host file system is mounted here:
                 "/run/host/usr/share/tesseract-ocr/*/tessdata", "/run/host/usr/share/tessdata"]


def missing_languages(folder, lang):
    """Languages of 'rus+eng' that have no <lang>.traineddata in the folder."""
    import os
    return [l for l in lang.split("+") if not os.path.exists(os.path.join(folder, l + ".traineddata"))]


def find_tessdata(lang):
    """Look for a tessdata folder that contains ALL requested languages (TESSDATA_PREFIX first)."""
    import glob
    import os
    cands = []
    env = os.environ.get("TESSDATA_PREFIX")
    if env:
        cands += [env, os.path.join(env, "tessdata")]
    for pattern in TESSDATA_DIRS:
        cands += sorted(glob.glob(pattern))
    for p in cands:
        if os.path.isdir(p) and not missing_languages(p, lang):
            return p
    raise RuntimeError(
        f"no tessdata folder with all of '{lang}' found. Install the language data (e.g. "
        f"tesseract-ocr-rus / tesseract-langpack-rus) or set cfg['tessdata'] to the folder that contains "
        f"rus.traineddata (find it with: find / -name rus.traineddata 2>/dev/null)")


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


def finish_line(syms, ink, off, dpi, skew=0.0):
    """syms: [(char, (l,t,r,b), conf, starts_word)] of one text line -> line dict.
    A digit/footnote symbol that is both SMALL and RAISED above the baseline is a superscript and is
    written as <sup>..</sup> (so it never becomes a number inside the text). Size and height are measured
    on the real glyph shapes (connected components of the line image) because Tesseract's symbol boxes
    are only approximate; the page tilt (skew = dy/dx) is subtracted so a long tilted line keeps one baseline."""
    cx = lambda b: (b[0] + b[2]) / 2
    x_ref = cx(syms[0][1])
    tilt = lambda b: skew * (cx(b) - x_ref)
    l = min(s[1][0] for s in syms); t = min(s[1][1] for s in syms)
    r = max(s[1][2] for s in syms); b = max(s[1][3] for s in syms)
    pad = 3
    t0, b0, l0, r0 = max(t - pad, 0), min(b + pad, ink.shape[0]), max(l - pad, 0), min(r + pad, ink.shape[1])
    n, _, stats, cent = cv2.connectedComponentsWithStats(ink[t0:b0, l0:r0], connectivity=8)
    comps = [(l0 + stats[i][0], t0 + stats[i][1], l0 + stats[i][0] + stats[i][2], t0 + stats[i][1] + stats[i][3],
              l0 + cent[i][0], t0 + cent[i][1]) for i in range(1, n)]

    def tight(box):
        """Extent of the ink components centred inside the symbol box (the real glyph)."""
        inside = [c for c in comps if box[0] - 1 <= c[4] <= box[2] + 1 and box[1] - 2 <= c[5] <= box[3] + 2]
        if not inside:
            return box
        tb = (min(c[0] for c in inside), min(c[1] for c in inside), max(c[2] for c in inside), max(c[3] for c in inside))
        return tb if (tb[3] - tb[1]) <= 1.4 * (box[3] - box[1]) + 2 else box    # merged with neighbours: distrust

    tb = [tight(s[1]) for s in syms]
    alpha = [i for i, s in enumerate(syms) if s[0].isalpha()] or list(range(len(syms)))
    heights = [tb[i][3] - tb[i][1] for i in alpha]
    ref_h = float(np.percentile(heights, 75))             # ~ascender height; scale for font size, stroke, indents
    lower = [tb[i][3] - tb[i][1] for i, s_ in enumerate(syms) if s_[0] in XH_LETTERS]
    caps = [tb[i][3] - tb[i][1] for i, s_ in enumerate(syms) if s_[0].isalpha() and s_[0].isupper()]
    xh = float(np.median(lower)) if len(lower) >= 3 else (CAP_TO_XH * float(np.median(caps)) if len(caps) >= 3 else None)
    top_h = float(max(np.percentile(heights, 90), 1.3 * np.median(heights)))   # digit/capital height: reference for
                                                          # superscripts (Cyrillic lines often have no ascenders,
                                                          # so p75 is only the x-height; digits are ~1.4 x-height)
    base = med([tb[i][3] - tilt(tb[i]) for i in alpha])                         # baseline estimate
    text, in_sup = "", False
    for (ch, box, conf, new_word), g in zip(syms, tb):
        is_sup = (ch in "⁰¹²³⁴⁵⁶⁷⁸⁹" or ch in ALWAYS_SUP or
                  (ch in SUP_CHARS and (g[3] - g[1]) < SUP_H * top_h and base - (g[3] - tilt(g)) > SUP_RAISE * top_h))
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
    region = ink[t:b, l:r]
    stroke = slant = None
    if region.size and region.any():
        padded = cv2.copyMakeBorder(region, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dt = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
        stroke = float(4 * dt[padded > 0].mean() / ref_h)    # stroke width / char height -> bold evidence
        if len(syms) >= 12:
            slant = slant_of(region)                         # italic evidence
    return {"bbox": [l + off[0], t + off[1], r + off[0], b + off[1]], "text": text, "ref_h": round(ref_h, 1),
            "size_pt": round((xh * 72 / dpi / XH_PER_EM) if xh else (ref_h * 72 / dpi / 0.7), 1),
            "xh": None if xh is None else round(xh, 1), "stroke": None if stroke is None else round(stroke, 3),
            "slant": slant, "conf": round(float(np.mean([s[2] for s in syms])), 1)}


def ocr_region(api, img, bbox, dpi, pad, scale=1.0, skew=0.0, others=()):
    """OCR of one region. scale > 1 enlarges the crop before recognition (small print and small
    superscripts are read much better at x-height >= ~25 px); all boxes are mapped back.
    The padding around the region box protects letters at the edge, but where it falls inside a NEIGHBOURING
    region it would bring that region's ink (the drooping end of its last line) into this crop: there it is
    blanked. The region's own box is never touched. others = boxes of the other text regions of the page."""
    from tesserocr import RIL
    x0, y0, x1, y1 = [int(v) for v in bbox]
    l, t = max(x0 - pad, 0), max(y0 - pad, 0)
    r, b = min(x1 + pad, img.width), min(y1 + pad, img.height)
    crop = img.crop((l, t, r, b))
    if pad and others:
        draw = ImageDraw.Draw(crop)
        for ox0, oy0, ox1, oy1 in others:
            draw.rectangle([ox0 - l, oy0 - t, ox1 - l, oy1 - t], fill=255)
        crop.paste(img.crop((x0, y0, x1, y1)), (x0 - l, y0 - t))
    ink = cv2.threshold(np.array(crop), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    work = crop if scale == 1.0 else crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.BICUBIC)
    api.SetImage(work)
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
            lines.append(finish_line(cur, ink, (l, t), dpi, skew))
            cur = []
        if ch and ch.strip() and box:
            if scale != 1.0:
                box = tuple(int(round(v / scale)) for v in box)
            box = (max(box[0], 0), max(box[1], 0), min(box[2], crop.width), min(box[3], crop.height))
            if box[2] > box[0] and box[3] > box[1]:
                cur.append((ch.strip(), box, ri.Confidence(RIL.SYMBOL), ri.IsAtBeginningOf(RIL.WORD)))
        if not ri.Next(RIL.SYMBOL):
            break
    if cur:
        lines.append(finish_line(cur, ink, (l, t), dpi, skew))
    return lines


def ocr_scale_for(cfg, page):
    """'auto': enlarge so that the x-height (~0.4 x line pitch) reaches ~28 px."""
    if cfg["ocr_scale"] != "auto":
        return float(cfg["ocr_scale"])
    pitch = page.get("line_pitch_px") or 0
    if not pitch:
        return 1.0
    f = min(2.0, max(1.0, 28 / (0.4 * pitch)))
    return 1.0 if f < 1.15 else round(f, 2)


def stage_ocr(doc, profile):
    from tesserocr import PyTessBaseAPI, PSM
    cfg = doc.cfg
    doc.ocr_dir.mkdir(parents=True, exist_ok=True)
    tessdata = cfg["tessdata"] or find_tessdata(cfg["ocr_lang"])
    import os
    if not os.path.isdir(tessdata):
        raise RuntimeError(f"tessdata folder does not exist: {tessdata}")
    miss = missing_languages(tessdata, cfg["ocr_lang"])
    if miss:                                    # clearer than tesserocr's "Failed to init API"
        raise RuntimeError(f"{tessdata} has no traineddata for {miss}; install it or change cfg['ocr_lang']")
    doc.log(f"tesseract data: {tessdata}")
    with PyTessBaseAPI(path=tessdata, lang=cfg["ocr_lang"], psm=PSM.SINGLE_BLOCK) as api:
        for lp in sorted(doc.layout_dir.glob(f"{doc.doc_id}.p*.layout.json")):
            page = read_json(lp, doc)
            if cfg["pages"] and page["page"] not in cfg["pages"]:
                continue
            out = doc.ocr_dir / lp.name.replace(".layout.", ".ocr.")
            if cfg["reuse_existing"] and out.exists():
                continue
            img = Image.open(doc.pages_dir / lp.name.replace(".layout.json", ".png")).convert("L")
            scale, skew = ocr_scale_for(cfg, page), page.get("skew_tan", 0.0)
            for reg in page["regions"]:
                reg["label"] = norm_label(reg["label"])          # layout files from older runs: 'page_header' etc.
            boxes = [(o, tuple(int(v) for v in o["bbox"])) for o in page["regions"] if o["label"] in OCR_LABELS]
            for reg in page["regions"]:
                if reg["label"] in OCR_LABELS:
                    try:
                        reg["lines"] = ocr_region(api, img, reg["bbox"], page["dpi"], cfg["ocr_pad"], scale, skew,
                                                  [bx for o, bx in boxes if o is not reg])
                    except RuntimeError as e:             # one bad region must not stop the document
                        doc.log(f"ocr: page {page['page']} region {reg['id']} failed: {e}")
                        reg["lines"] = []
                        reg["flags"].append("ocr_failed")
            page["ocr_scale"] = scale
            write_json(out, page, doc)
            doc.log(f"ocr: page {page['page']} (scale {scale})")


# ============================================================================
# 6. STAGE 3: structure -> blocks, ids, links, flags, final json
# ============================================================================

TYPE_MAP = {"title": "title", "section-header": "heading", "page-header": "header_footer",
            "page-footer": "header_footer", "footnote": "footnote", "text": "paragraph",
            "list-item": "list_item", "caption": "caption", "picture": "picture", "table": "table",
            "formula": "formula",
            "key-value-region": "group", "form": "group", "document-index": "group"}
# Types created later by rules: note (end-of-article notes), abstract, abstract_heading, keywords, page_number.
# 'group' = container region (key-value-region, form, document-index): an empty block; the blocks inside
# it point to it with the 'parent' field.


def region_edges(pg, reg):
    """Left and right margin LINES (x = a + k*y) of the column the region belongs to, fitted over the
    lines of the regions in that column. The slope k absorbs rotation and shear of the scan (robust_edge).
    Which regions belong to the column:
      * text regions: horizontal overlap > 60% of the joint width (a full-width block such as an abstract
        is not mixed into the margins of a single column);
      * other labels (footnotes, captions, list items): regions of the same label and body text whose left
        edge is within 15% of the page width of this one. These are often narrow (one short footnote), so
        the overlap test would reject them. They share the margins of the body text of the column: a block
        of one-line footnotes (all starting with a mark) has no flush line of its own to show the margin."""
    W = pg["width"]
    l0, r0 = reg["bbox"][0], reg["bbox"][2]
    ys, x0s, x1s, hs, by, bx0, bx1 = [], [], [], [], [], [], []
    for o in pg["regions"]:
        if o["label"] not in (reg["label"], "text") or not o.get("lines"):
            continue
        if reg["label"] == "text":
            ov = min(r0, o["bbox"][2]) - max(l0, o["bbox"][0])
            if ov / max(max(r0, o["bbox"][2]) - min(l0, o["bbox"][0]), 1) <= 0.6:
                continue
        elif abs(o["bbox"][0] - l0) > 0.15 * W:
            continue
        for l in o["lines"]:
            if l.get("dup"):
                continue
            yc = (l["bbox"][1] + l["bbox"][3]) / 2
            if o["label"] == reg["label"]:
                ys.append(yc), x0s.append(l["bbox"][0]), x1s.append(l["bbox"][2]), hs.append(l["ref_h"])
            elif o["label"] == "text":
                by.append(yc), bx0.append(l["bbox"][0]), bx1.append(l["bbox"][2])
    if not ys:
        return None
    h = float(np.median(hs))
    grp = [0] * len(ys) + [1] * len(by)                 # own lines / body-text lines: no slopes between the two groups
    return {"left": robust_edge(ys + by, x0s + bx0, "left", h, grp),
            "right": robust_edge(ys + by, x1s + bx1, "right", h, grp), "h": h}


def join_lines(texts):
    """Join OCR lines; glue words hyphenated at a line end."""
    out = texts[0]
    for t in texts[1:]:
        out = out[:-1] + t if re.search(r"\w-$", out) and t[:1].islower() else out + " " + t
    return out


def build_block(page, reg, btype, lines, body_stroke, edges, low_conf, body_xh=None):
    lines = [l for l in lines if l["text"].strip()]
    b = {"page": page["page"], "type": btype, "label": reg["label"], "region_id": reg["id"],
         "score": reg["score"], "bbox": reg["bbox"], "text": "", "font_size_pt": None, "bold": None,
         "italic": None, "all_caps": None, "flags": list(reg.get("flags", [])), "_ys": []}
    if reg.get("overlaps"):
        b["overlaps"] = reg["overlaps"]
    if btype == "group":
        return b                                          # container: empty, not recognised, its children point to it
    if btype in ("table", "picture", "formula", "other"):
        b["flags"].append("needs_content_recognition" if btype == "table" else "not_recognised")
        return b                                          # empty placeholder block, to be filled later
    if not lines:
        b["flags"].append("empty_text")
        return b
    b["bbox"] = [min(l["bbox"][0] for l in lines), min(l["bbox"][1] for l in lines),
                 max(l["bbox"][2] for l in lines), max(l["bbox"][3] for l in lines)]
    b["text"] = join_lines([l["text"] for l in lines])
    if edges and btype in ("paragraph", "footnote", "list_item", "note"):
        first, last = lines[0], lines[-1]
        yf, yl = (first["bbox"][1] + first["bbox"][3]) / 2, (last["bbox"][1] + last["bbox"][3]) / 2
        b["indent"] = is_indent(first["bbox"][0], edge_at(edges["left"], yf), edges["h"])      # red line
        left, right = edge_at(edges["left"], yl), edge_at(edges["right"], yl)
        b["last_line_fill"] = round(min((last["bbox"][2] - left) / max(right - left, 1), 1.0), 2)
        b["last_line_short"] = b["last_line_fill"] < SHORT_FILL
    b["font_size_pt"] = round(med([l["size_pt"] for l in lines]), 1)
    xhs = [l["xh"] for l in lines if l.get("xh")]
    if xhs and body_xh:                                    # size relative to the body text (robust to scan scale)
        b["font_rel"] = round(float(np.median(xhs)) / body_xh, 2)
    stroke = med([l["stroke"] for l in lines])
    b["bold"] = bool(stroke and body_stroke and stroke > 1.25 * body_stroke)     # thicker than body text
    slants = [l["slant"] for l in lines if l["slant"] is not None]
    b["italic"] = bool(slants and np.mean([s >= 0.2 for s in slants]) > 0.5)
    letters = [c for c in plain(b["text"]) if c.isalpha()]
    long_text = len(re.sub(r"\s", "", plain(b["text"]))) > CAPS_MIN_CHARS
    upper = sum(c.isupper() for c in letters)
    # short text: every letter is a capital; longer text may hold rare lower-case words (г., год, вып., и)
    b["all_caps"] = len(letters) >= 3 and (upper >= CAPS_SHARE * len(letters) if long_text else upper == len(letters))
    if btype == "paragraph":
        diff = nonstandard_format(b, edges)
        if diff:
            b["format_diff"] = diff
            b["flags"].append("nonstandard_format")
    b["ocr_conf"] = round(float(np.mean([l["conf"] for l in lines])), 1)
    if b["ocr_conf"] < low_conf:
        b["flags"].append("low_ocr_conf")
    b["_ys"] = [(l["bbox"][1] + l["bbox"][3]) / 2 for l in lines]
    if btype == "header_footer" and PAGENUM_RE.match(plain(b["text"])):
        b["type"] = "page_number"
    if btype in ("footnote", "note"):
        b["marker"], b["text"] = parse_footnote_start(b["text"])
        if b["marker"] is None:
            b["flags"].append(f"{btype}_without_marker")      # continuation of the previous one, or a missed mark
    else:
        refs = re.findall(r"<sup>(.*?)</sup>", b["text"])
        if refs:
            b["footnote_refs"] = refs
    return b


def order_and_number_lines(blocks, page_w):
    """Reading order and line numbers. Spanning blocks (column 0: headings, figures, tables, running
    titles, centred words) cut the page into horizontal bands. The order is strictly top to bottom; inside
    a band the left column comes first, then the right one. Line numbers: all text lines of a column,
    sorted by y, numbered from 1."""
    two_cols = column_of_blocks(blocks, page_w)
    cy = lambda b: (b["bbox"][1] + b["bbox"][3]) / 2
    spanning = sorted((b for b in blocks if b["column"] == 0 and b["type"] != "group"), key=cy)   # a container is empty: it
                                                                                                     # does not cut the page into bands
    keyed = [((2 * i + 1, 0, b["bbox"][1]), b) for i, b in enumerate(spanning)]       # between band i and band i+1
    for b in blocks:
        if b["column"] != 0 or b["type"] == "group":
            band = sum(1 for s in spanning if cy(s) < cy(b))                         # spanning blocks above this one
            keyed.append(((2 * band, b["column"], b["bbox"][1]), b))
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
    """Sequential ids (doc_id.b000123) and relations between blocks:
    section (nearest heading), footnotes/notes <-> their marks in the text, continuations,
    citations -> bibliography entries."""
    for n, b in enumerate(blocks, 1):
        b["seq"], b["id"] = n, f"{doc.doc_id}.b{n:06d}"
    by_id = {b["id"]: b for b in blocks}
    by_region = {(b["page"], b["region_id"]): b["id"] for b in blocks if b["type"] == "group"}
    for b in blocks:                                      # children of container regions -> 'parent'
        if "_parent" in b:
            pid = by_region.get((b["page"], b.pop("_parent")))
            if pid:
                b["parent"] = pid
    cur = None
    for b in blocks:
        if b["type"] in ("heading", "title"):
            cur = b["id"]
        b["section"] = cur
    # notes sections (end of an article): entries by marker; a note without marker continues the previous one
    sections, cur_sec, prev = [], None, None
    for b in blocks:
        if b["type"] in HEAD_TYPES:
            cur_sec, prev = None, None
            if b["type"] == "heading" and NOTES_HEADING_RE.match(plain(b["text"])):
                cur_sec = {"start": b["seq"], "entries": {}}
                sections.append(cur_sec)
        elif b["type"] == "note":
            if cur_sec is None:
                cur_sec = {"start": b["seq"], "entries": {}}
                sections.append(cur_sec)
            if b.get("marker"):
                cur_sec["entries"].setdefault(b["marker"], b["id"])
                prev = b
            elif prev is not None and is_continuation(prev, b):
                b["continues"] = prev["id"]
            else:
                prev = b
    # footnotes of a page first, then the notes section that follows the text
    last_fn = None
    for page in sorted({b["page"] for b in blocks}):
        pb = [b for b in blocks if b["page"] == page]
        foot = [b for b in pb if b["type"] == "footnote"]
        for n in foot:
            if n.get("marker") is None and last_fn is not None and page - last_fn["page"] <= 1 \
                    and is_continuation(last_fn, n):
                n["continues"] = last_fn["id"]          # only the footnote of this or the previous page can continue
            else:
                last_fn = n
        for b in pb:
            for m in b.get("footnote_refs", []):
                hit = next((n for n in foot if n.get("marker") == m and "footnote_of" not in n), None)
                if hit is None:
                    sec = next((s for s in sections if s["start"] > b["seq"]), None)
                    hit = by_id.get(sec["entries"].get(m)) if sec else None
                if hit is not None:
                    hit.setdefault("footnote_of", b["id"])
                    b.setdefault("footnotes", []).append(hit["id"])
                else:
                    b["flags"].append("footnote_marker_unmatched")
        for n in foot:
            if n.get("marker") is not None and "footnote_of" not in n:
                n["flags"].append("footnote_without_reference")
    # bibliography: entries of "Литература"/"References" sections, numbered "1." / "[1]"
    bib, cur_sec = [], None
    for b in blocks:
        if b["type"] in HEAD_TYPES:
            cur_sec = None
            if b["type"] == "heading" and BIB_HEADING_RE.match(plain(b["text"])):
                cur_sec = {"start": b["seq"], "entries": {}}
                bib.append(cur_sec)
        elif cur_sec is not None and b["type"] in ("paragraph", "list_item"):
            m = BIB_ENTRY_RE.match(b["text"])
            if m:
                b["bib_num"] = int(m.group(1))
                cur_sec["entries"][int(m.group(1))] = b["id"]
    if bib:
        for b in blocks:
            if b["type"] in ("paragraph", "abstract", "list_item", "caption") and "bib_num" not in b:
                nums = citation_numbers(b["text"])
                if nums:
                    sec = next((s for s in bib if s["start"] > b["seq"]), bib[-1])      # nearest list after the text
                    b["cites"] = [{"num": n, "target": sec["entries"].get(n)} for n in nums]
                    if any(c["target"] is None for c in b["cites"]):
                        b["flags"].append("citation_target_missing")


def stage_structure(doc, profile):
    cfg = doc.cfg
    ocr_pages = []
    for p in sorted(doc.ocr_dir.glob(f"{doc.doc_id}.p*.ocr.json")):
        pg = read_json(p, doc)
        for r in pg["regions"]:
            r["label"] = norm_label(r["label"])               # older files may have 'page_header' etc.
        pg["_removed"] = dedupe_lines(pg["regions"])          # lines read in two regions: keep the best one
        pg["_edges"] = {r["id"]: region_edges(pg, r) for r in pg["regions"] if r.get("lines")}
        ocr_pages.append(pg)
    styles = paragraph_styles(ocr_pages)                      # first-line indent or hanging indent, per page and label
    body = [l["stroke"] for pg in ocr_pages for r in pg["regions"] if r["label"] == "text"
            for l in r.get("lines", []) if l["stroke"] and not l.get("dup")]
    body_stroke = med(body)                       # reference stroke thickness of ordinary text
    doc_xh = med([l["xh"] for pg in ocr_pages for r in pg["regions"] if r["label"] == "text"
                  for l in r.get("lines", []) if l.get("xh") and not l.get("dup")])    # x-height of the body text
    all_blocks, pages_info = [], []
    notes = {"on": False, "last": None}           # inside a notes section (after a 'Примечания' heading)?
    for pg in ocr_pages:
        blocks, slopes = [], []
        page_xh = [l["xh"] for r in pg["regions"] if r["label"] == "text"
                   for l in r.get("lines", []) if l.get("xh") and not l.get("dup")]
        body_xh = med(page_xh) if len(page_xh) >= 6 else doc_xh        # sizes are relative to the body text of the page
        rules, pitch = pg.get("rules", []), pg.get("line_pitch_px") or 40
        for reg in pg["regions"]:
            label = reg["label"]
            all_lines = reg.get("lines", [])
            lines = [l for l in all_lines if not l.get("dup")]
            if all_lines and not lines:
                continue                                      # every line of the region was kept in another region
            btype = TYPE_MAP.get(label, "other")
            retyped = False
            if btype == "paragraph" and lines and below_footnote_rule(reg["bbox"], rules, pg["height"], pitch):
                btype, retyped = "footnote", True              # starts under the footnote separator line
            head = plain(" ".join(l["text"] for l in lines)).strip() if lines else ""
            if len(head) < 60 and NOTES_HEADING_RE.match(head) and label in ("section-header", "title", "text"):
                notes.update(on=True, last=None)      # a notes section starts
            elif btype in ("heading", "title") and lines:
                notes.update(on=False, last=None)     # any other heading ends it
            if notes["on"] and lines and label in ("text", "list-item", "footnote"):
                btype = "note"
            edges = pg["_edges"].get(reg["id"])
            style, uncertain = styles.get((pg["page"], label)), False
            groups = []
            for run in (line_runs(all_lines) if lines else [[]]):
                if lines and btype == "note":
                    groups += split_notes(run, notes)
                elif lines and edges and btype in ("paragraph", "footnote"):
                    groups += split_paragraphs(run, edges, style, btype == "footnote")
                    uncertain |= btype == "paragraph" and style is None and any(
                        is_indent(l["bbox"][0], edge_at(edges["left"], (l["bbox"][1] + l["bbox"][3]) / 2), edges["h"])
                        for l in run[1:])
                else:
                    groups.append(run)
            if edges and label == "text" and len(lines) >= 6:
                slopes.append(edges["left"][1])
            for g in groups:
                b = build_block(pg, reg, btype, g, body_stroke, edges, cfg["low_conf_threshold"], body_xh)
                if retyped:
                    b["flags"].append("retyped_as_footnote_by_rule")
                if btype == "other":
                    b["flags"].append("unknown_region_label")
                if pg["_removed"].get(reg["id"]):
                    b["flags"].append("duplicate_lines_removed")
                if uncertain:
                    b["flags"].append("paragraph_split_uncertain")
                blocks.append(b)
        blocks, n_edge = drop_edge_blocks(blocks, pg["width"], pg["height"])
        line_h = med([l["ref_h"] for r in pg["regions"] for l in r.get("lines", []) if not l.get("dup")])
        blocks, n_tiny = drop_tiny_blocks(blocks, line_h)
        link_containers(blocks)
        retype_footers(blocks, pg["height"])
        infer_sups(blocks)
        two = order_and_number_lines(blocks, pg["width"])
        mark_centred(blocks)
        info = {"page": pg["page"], "width": pg["width"], "height": pg["height"], "dpi": pg["dpi"],
                "two_columns": two, "regions": len(pg["regions"]), "skew_deg": pg.get("skew_deg"),
                "edge_slope": round(float(np.median(slopes)), 4) if slopes else None,
                "recovered_by_detector": pg.get("recovered_by_detector", 0),
                "added_by_geometry": pg.get("added_by_geometry", 0)}
        if n_edge:
            info["edge_artifacts_removed"] = n_edge
        if n_tiny:
            info["tiny_blocks_removed"] = n_tiny
        pages_info.append(info)
        all_blocks += blocks
    mark_front_matter(all_blocks)                             # keywords and abstract
    outline_pages = {it["page"] for it in profile["toc"]["items"] if it.get("page") and not it.get("suspicious")}
    front = front_matter_pages(all_blocks, outline_pages)    # title pages: their 'headings' are not headings
    mark_title_pages(all_blocks, front)
    all_blocks[:] = merge_heading_runs(all_blocks, {p["page"]: p["width"] for p in pages_info})   # 'Глава 3' + title, wrapped titles, authors
    contents = read_printed_contents(ocr_pages)              # the contents printed in the document
    qc = build_hierarchy(all_blocks, profile["toc"], contents)       # levels, confidence, outline / contents checks
    if front:
        qc.setdefault("hierarchy", {"warnings": []})["front_matter_pages"] = sorted(front)
    add_links(doc, all_blocks)
    for e in (contents or {}).get("entries", []):
        blk = e.pop("_block", None)
        e["block_id"] = blk["id"] if blk else None
        e.pop("_x0", None), e.pop("_h", None)
    tilted = [p["page"] for p in pages_info if abs(p["skew_deg"] or 0) >= SKEW_WARN_DEG]
    drift = [p["page"] for p in pages_info if abs(p["edge_slope"] or 0) >= EDGE_WARN]
    if tilted or drift:                                       # only a noticeable tilt is reported
        qc["geometry"] = {"tilted_pages": tilted, "edge_drift_pages": drift, "warnings": [
            f"{what} on {len(pgs)} page(s): {pgs[:15]}" for what, pgs in
            (("text lines tilted by more than %.1f deg" % SKEW_WARN_DEG, tilted),
             ("margins drift (rotated or sheared scan)", drift)) if pgs]}
    printed = contents
    if printed:
        printed.pop("warnings", None)
        printed.pop("ignored", None)
    for b in all_blocks:
        b.pop("_ys", None)
        b.pop("_parent", None)
        if not b["flags"]:
            b.pop("flags")
    flagged = sum(1 for b in all_blocks if b.get("flags"))
    write_json(doc.final_path, {"pipeline_version": PIPELINE_VERSION, "profile": profile, "pages": pages_info,
                                "qc": qc, "printed_contents": printed, "blocks": all_blocks}, doc)
    doc.log(f"structure: {len(all_blocks)} blocks, {flagged} flagged for review -> {doc.final_path}")
    for key, chk in qc.items():
        for w in chk["warnings"]:
            doc.log(f"WARNING ({key}): {w}")
    if printed:
        doc.log(f"printed contents: {len(printed['entries'])} entries on pages {printed['pages']}")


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
    cfg["output_dir"] = str(Path(cfg["output_dir"]).expanduser())      # "~/results" works; absolute paths too
    files = []
    for item in cfg["input"]:
        p = Path(item).expanduser()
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
