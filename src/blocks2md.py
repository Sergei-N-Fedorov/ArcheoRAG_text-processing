#!/usr/bin/env python3
"""blocks.json (from docpipeline.py) -> Markdown.

Modes:
  pages : one section per page, "Start of page N" separators, running headers kept,
          paragraphs are NOT merged.
  doc   : continuous text; running headers/footers and page numbers removed;
          paragraphs split by a column or page break are merged.

Footnotes are attached to their marker in the body text:
  --footnotes details  -> <details> block right after the paragraph (default)
  --footnotes md       -> Markdown footnotes [^id] (rendered at the bottom by most viewers)

Usage:
  python blocks2md.py out/book/blocks.json --mode doc   -o book.md
  python blocks2md.py out/book/blocks.json --mode pages -o book_pages.md
"""
import argparse
import json
import re
from collections import defaultdict

SUP_RE = re.compile(r"<sup>(.*?)</sup>")
TERMINATORS = ".!?…»”“\""                 # a paragraph ending with one of these is considered complete
RUNNING = {"header_footer", "page_number"}
HEADINGS = {"title", "heading", "abstract_heading"}
MERGEABLE = {"paragraph", "abstract"}


def plain(text):
    return re.sub(r"<[^>]+>", "", text)


def glue(a, b):
    """Join two text pieces; remove a hyphen left by a line/column/page break."""
    if re.search(r"\w-$", a) and b[:1].islower():
        return a[:-1] + b
    return a + " " + b


def esc(text, lead=False):
    """Light Markdown escaping that keeps our <sup> tags.
    lead=True also protects a paragraph start that could look like a list/heading/quote."""
    text = text.replace("*", "\\*").replace("_", "\\_")
    text = re.sub(r"<(?!/?sup>)", "&lt;", text)
    if lead:
        text = re.sub(r"^(\d+)([.)])", r"\1\\\2", text)
        text = re.sub(r"^([#>+\-])", r"\\\1", text)
    return text


# ----------------------------------------------------------------------------
# Footnotes
# ----------------------------------------------------------------------------

def collect_footnotes(blocks):
    """page -> list of [marker, text, used]. A footnote block without a marker
    continues the previous footnote (also across pages)."""
    notes, last = defaultdict(list), None
    for b in blocks:
        if b["type"] != "footnote":
            continue
        if b.get("marker") is None and last is not None:
            last[1] = glue(last[1], b["text"])
            continue
        last = [b.get("marker"), b["text"], False]
        notes[b["page"]].append(last)
    return notes


def attach_notes(block, notes):
    """Find footnotes of the block's page whose marker occurs as <sup> in its text."""
    found = []
    for m in SUP_RE.findall(block["text"]):
        for e in notes.get(block["page"], []):
            if not e[2] and e[0] is not None and e[0].strip() == m.strip():
                e[2] = True
                found.append((m, e[1]))
                break
    return found


# ----------------------------------------------------------------------------
# Build a flat list of output elements
# ----------------------------------------------------------------------------

def heading_level(b, levels):
    s, n = b.get("heading_level_by_style"), b.get("heading_level_by_numbering")
    lv = (n or s) if levels == "auto" else (s if levels == "style" else n)
    return min((lv or 1) + 1, 6)             # H1 is reserved for the document title


def can_merge(par, block):
    prev = plain(par["text"]).rstrip()
    return (block["type"] in MERGEABLE and prev and prev[-1] not in TERMINATORS
            and block["text"].lstrip()[:1].islower())


def build(blocks, mode, levels, keep_running):
    notes = collect_footnotes(blocks)
    by_page = defaultdict(list)
    for b in blocks:
        by_page[b["page"]].append(b)

    elems, open_par = [], None
    for page in sorted(by_page):
        if mode == "pages":
            elems.append({"kind": "page", "page": page})
            open_par = None
        for b in by_page[page]:
            t = b["type"]
            if t == "footnote":
                continue
            if t in RUNNING:
                if keep_running:
                    elems.append({"kind": "running", "type": t, "text": b["text"]})
                continue
            if t in ("picture", "table", "formula"):   # these do not break a paragraph
                elems.append({"kind": "object", "type": t, "page": page})
                continue
            nts = attach_notes(b, notes)
            if t in HEADINGS:
                level = 1 if t == "title" else heading_level(b, levels)
                elems.append({"kind": "heading", "level": level, "text": b["text"], "notes": nts})
                open_par = None
            elif t == "caption":
                elems.append({"kind": "caption", "text": b["text"], "notes": nts})
            elif t == "list_item":
                elems.append({"kind": "list", "text": b["text"], "notes": nts})
                open_par = None
            elif mode == "doc" and open_par and can_merge(open_par, b):
                open_par["text"] = glue(open_par["text"], b["text"])
                open_par["notes"] += nts
            else:
                el = {"kind": "par", "text": b["text"], "notes": nts}
                elems.append(el)
                open_par = el if t in MERGEABLE else None
        orphans = [e for e in notes.get(page, []) if not e[2]]
        if orphans:                                  # footnotes with no marker found in the text
            elems.append({"kind": "orphans", "notes": [(e[0] or "?", e[1]) for e in orphans]})
    return elems


# ----------------------------------------------------------------------------
# Render
# ----------------------------------------------------------------------------

def render(elems, fn_style, page_format):
    out, fid = [], 0

    def with_notes(text, notes, lead=False):
        """Return (text, trailing blocks) with footnotes attached according to the style."""
        nonlocal fid
        tail = []
        for m, body in notes:
            if fn_style == "md":
                fid += 1
                text = text.replace(f"<sup>{m}</sup>", f"\x00{fid}\x00", 1)   # placeholder, survives esc()
                tail.append(f"[^{fid}]: {esc(body)}")
            else:
                tail.append(f"<details><summary>Сноска {esc(m)}</summary>\n\n{esc(body)}\n\n</details>")
        text = esc(text, lead)
        return re.sub(r"\x00(\d+)\x00", r"[^\1]", text), tail

    for e in elems:
        k = e["kind"]
        if k == "page":
            out.append("---\n**" + page_format.format(n=e["page"]) + "**")
        elif k == "running":
            label = "page number" if e["type"] == "page_number" else "running header/footer"
            out.append(f"*[{label}] {esc(e['text'])}*")
        elif k == "object":
            out.append(f"> *[{e['type']} on page {e['page']}]*")
        elif k == "orphans":
            out.append("\n\n".join(f"> *Unmatched footnote {m}:* {esc(t)}" for m, t in e["notes"]))
        else:
            text, tail = with_notes(e["text"], e["notes"], lead=(k == "par"))
            if k == "heading":
                out.append("#" * e["level"] + " " + text)
            elif k == "caption":
                out.append(f"*{text}*")
            elif k == "list":
                out.append("- " + text)
            else:
                out.append(text)
            out.extend(tail)
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("blocks")
    ap.add_argument("--mode", choices=["pages", "doc"], default="doc")
    ap.add_argument("-o", "--output", default="out.md")
    ap.add_argument("--footnotes", choices=["details", "md"], default="details")
    ap.add_argument("--levels", choices=["auto", "style", "numbering"], default="auto",
                    help="which heading level estimate to use")
    ap.add_argument("--drop-running", action="store_true",
                    help="pages mode: also drop headers/footers/page numbers")
    ap.add_argument("--page-format", default="Start of page {n}")
    a = ap.parse_args()

    with open(a.blocks, encoding="utf-8") as f:
        blocks = json.load(f)
    keep_running = a.mode == "pages" and not a.drop_running
    md = render(build(blocks, a.mode, a.levels, keep_running), a.footnotes, a.page_format)
    with open(a.output, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"written {a.output}")
