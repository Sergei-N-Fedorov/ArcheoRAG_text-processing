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

Usage (inputs: *.blocks.json files and/or folders searched recursively):
  python blocks2md.py out/                                  # every *.blocks.json under out/ -> <name>.md next to it
  python blocks2md.py out/ --mode both --outdir md/         # doc + pages versions into one folder
  python blocks2md.py out/x/x.blocks.json --name source     # file name from the original PDF name
  python blocks2md.py out/ --front-matter                   # add a YAML header with document information
  python blocks2md.py out/ --explain                        # also write <name>.merge.log (paragraph merge decisions)
Output names: <name>.md (doc mode) and <name>.pages.md (pages mode); <name> = doc_id (default) or source PDF name.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

SUP_RE = re.compile(r"<sup>(.*?)</sup>")
# Abbreviations after which a sentence usually continues (single letters are handled separately)
ABBREV = {"тыс", "млн", "млрд", "руб", "коп", "рис", "табл", "см", "ср", "напр", "стр",
          "гг", "вв", "акад", "проф", "им", "ул", "др", "пр"}
RUNNING = {"header_footer", "page_number"}
HEADINGS = {"title", "heading", "abstract_heading"}
MERGEABLE = {"paragraph", "abstract"}


def plain(text):
    return re.sub(r"<[^>]+>", "", text)


def glue(a, b):
    """Join two text pieces. A trailing hyphen is dropped if the next piece is lowercase
    (word break), kept without a space otherwise (Санкт-/Петербург); else a space."""
    if a.endswith("-") and re.search(r"\w-$", a):
        return a[:-1] + b if b[:1].islower() else a + b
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
    """page -> list of [marker, text, used]. A footnote block that the pipeline marked as the continuation
    of an earlier footnote ('continues' = its id) is glued to that footnote; every other footnote without
    a marker stays a footnote of its own (and is printed as an unmatched one, never lost)."""
    notes, by_id = defaultdict(list), {}
    for b in blocks:
        if b["type"] != "footnote":
            continue
        target = by_id.get(b.get("continues"))
        if target is not None:
            target[1] = glue(target[1], b["text"])
            by_id[b.get("id")] = target
            continue
        entry = [b.get("marker"), b["text"], False]
        notes[b["page"]].append(entry)
        if b.get("id") is not None:
            by_id[b["id"]] = entry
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
    """Level from the pipeline json: formatting (default), numbering or the PDF outline."""
    f, n, o = b.get("heading_level"), b.get("heading_level_by_numbering"), b.get("toc_level")
    lv = (f or n or o) if levels == "auto" else {"formatting": f, "numbering": n, "outline": o}.get(levels)
    return min((lv or 1) + 1, 6)             # H1 is reserved for the document title


def sentence_complete(text):
    """True if the text ends like a finished sentence: .!?… (optionally followed by
    closing quotes/brackets and/or a footnote mark) or a closing ]. Abbreviations
    (one-letter words and a short list) with a final dot do not count as an ending."""
    t = re.sub(r"<sup>.*?</sup>", "", text)
    t = re.sub(r"<[^>]+>", "", t).rstrip()
    if re.search(r"(?:^|[\s(\[«\"“.])\w\.$", t):        # "т. е.", "И. И.", "в 1998 г."
        return False
    m = re.search(r"(\w+)\.$", t)
    if m and m.group(1).lower() in ABBREV:
        return False
    return bool(re.search(r"([.!?…][\"»”'’)\]]*|\])$", t))


def starts_lower(text):
    """Next block starts like a continuation (lowercase letter, not an enumerator like 'а)')."""
    t = re.sub(r"<[^>]+>", "", text).lstrip()
    return t[:1].islower() and not re.match(r"[^\W\d_]\)", t)


def should_merge(par, b, use_indent):
    """Decide whether block b continues the open paragraph par. Leans towards merging.
    Returns (decision, reason); the reasons are written by --explain."""
    if b["type"] not in MERGEABLE or re.match(r"\s*[^\W\d_]\)|\s*\d+[.)]\s", b["text"]):
        return False, "next block is not a paragraph, or starts with an enumerator"
    if par.get("btype") != b["type"]:
        return False, "different block types (e.g. paragraph and abstract)"
    complete = sentence_complete(par["text"])
    indent, short = b.get("indent"), par.get("last_short")
    if starts_lower(b["text"]):
        if re.search(r"\w-$", par["text"]):
            return True, "word hyphenated across the break"
        if complete and indent is True:
            return False, "lowercase start, but the previous sentence is complete and the next block has a red line"
        return True, "lowercase start"
    if indent is True:
        return False, "red line"
    if short is True:
        return False, "previous paragraph ended with a short line"
    if use_indent and indent is False and short is False:
        return True, "no red line after a full-width last line"
    return (not complete), ("previous sentence is unfinished" if not complete else "previous sentence is complete")


def build(blocks, mode, levels, keep_running, explain=None):
    notes = collect_footnotes(blocks)
    # Does this document mark paragraphs with a red line? If not, the indent signal is useless.
    known = [b["indent"] for b in blocks if b["type"] == "paragraph" and b.get("indent") is not None]
    use_indent = bool(known) and sum(known) / len(known) >= 0.5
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
                elif explain is not None and len(plain(b["text"])) > 60:      # a long text dropped as a running header/footer
                    explain.append(f"DROPPED {t} {b.get('id')}: {plain(b['text'])[:90]}")
                continue
            if t in ("picture", "table", "formula"):   # these do not break a paragraph
                elems.append({"kind": "object", "type": t, "page": page})
                continue
            if not b["text"].strip():                  # empty or unrecognised block: neither printed nor a break
                continue
            if t == "note":                            # note at the end of an article: a list entry
                if b.get("continues") and elems and elems[-1].get("kind") == "note":
                    elems[-1]["text"] = glue(elems[-1]["text"], b["text"])
                else:
                    elems.append({"kind": "note", "marker": b.get("marker"), "text": b["text"]})
                continue
            nts = attach_notes(b, notes)
            merge = False
            if mode == "doc" and open_par and t in MERGEABLE:
                merge, why = should_merge(open_par, b, use_indent)
                if explain is not None:
                    explain.append(f"{open_par['id']} + {b.get('id')}: {'MERGED' if merge else 'separate'} ({why})")
            if t in HEADINGS:
                level = 1 if t == "title" else heading_level(b, levels)
                elems.append({"kind": "heading", "level": level, "text": b["text"], "notes": nts})
                open_par = None
            elif t == "caption":
                elems.append({"kind": "caption", "text": b["text"], "notes": nts})
            elif t == "list_item":
                elems.append({"kind": "list", "text": b["text"], "notes": nts})
                open_par = None
            elif merge:
                open_par["text"] = glue(open_par["text"], b["text"])
                open_par["notes"] += nts
                open_par["last_short"] = b.get("last_line_short")
                open_par["id"] = b.get("id")
            else:
                el = {"kind": "par", "text": b["text"], "notes": nts, "last_short": b.get("last_line_short"),
                      "id": b.get("id"), "btype": t}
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
        elif k == "note":
            out.append(f"- [{e['marker']}] {esc(e['text'])}" if e["marker"] else f"- {esc(e['text'])}")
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


def front_matter(data):
    """YAML header with the document-level information of the pipeline json."""
    p = data.get("profile", {})
    m = p.get("metadata", {})
    clean = lambda v: str(v).replace('"', "'")
    rows = {"doc_id": data.get("doc_id"), "source_file": p.get("source_file"), "title": m.get("Title"),
            "author": m.get("Author"), "pages": p.get("pages"), "nature": p.get("nature"),
            "textlayer": p.get("textlayer", {}).get("verdict"), "blocks": len(data.get("blocks", [])),
            "blocks_flagged": sum(1 for b in data.get("blocks", []) if b.get("flags")),
            "warnings": [w for chk in data.get("qc", {}).values() for w in chk.get("warnings", [])]}
    fmt = lambda v: str(v) if isinstance(v, (int, float)) else json.dumps(v, ensure_ascii=False) \
        if isinstance(v, list) else f'"{clean(v)}"'
    return "---\n" + "\n".join(f"{k}: {fmt(v)}" for k, v in rows.items() if v not in (None, "", [])) + "\n---\n\n"


def output_name(data, json_path, naming):
    """File name stem: doc_id (unique, default) or the original PDF name (readable, may collide)."""
    src = data.get("profile", {}).get("source_file") if isinstance(data, dict) else None
    if naming == "source" and src:
        return re.sub(r"[^\w\-]+", "_", Path(src).stem).strip("_")
    name = Path(json_path).name
    return name[:-len(".blocks.json")] if name.endswith(".blocks.json") else Path(json_path).stem


def convert_file(json_path, outdir=None, modes=("doc",), levels="auto", footnotes="details",
                 front=False, naming="doc_id", drop_running=False, page_format="Start of page {n}", explain=False):
    """One pipeline json -> one or two Markdown files. Returns the written paths."""
    json_path = Path(json_path)
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    blocks = data["blocks"] if isinstance(data, dict) else data      # pipeline output or a plain list
    folder = Path(outdir).expanduser() if outdir else json_path.parent
    folder.mkdir(parents=True, exist_ok=True)
    name, written = output_name(data, json_path, naming), []
    for mode in modes:
        keep_running = mode == "pages" and not drop_running
        log = [] if explain and mode == "doc" else None
        md = render(build(blocks, mode, levels, keep_running, log), footnotes, page_format)
        if log is not None:
            (folder / f"{name}.merge.log").write_text("\n".join(log) + "\n", encoding="utf-8")
        if front and isinstance(data, dict):
            md = front_matter(data) + md
        path = folder / (f"{name}.md" if mode == "doc" else f"{name}.pages.md")
        path.write_text(md, encoding="utf-8")
        written.append(path)
        print(f"written {path}")
    return written


def convert_many(inputs, **kw):
    """Files and/or folders. A folder is searched recursively for *.blocks.json; by default each
    Markdown file is written next to its json."""
    files = []
    for item in inputs:
        p = Path(item).expanduser()
        if not p.exists():
            print(f"path not found: {p}  (quote paths with spaces or brackets in the shell)")
        elif p.is_dir():
            found = sorted(p.rglob("*.blocks.json"))
            print(f"{p}: {len(found)} *.blocks.json found")
            files += found
        else:
            files.append(p)
    for f in files:
        try:
            convert_file(f, **kw)
        except Exception as e:                        # one bad file must not stop the batch
            print(f"FAILED {f}: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="*.blocks.json files and/or folders")
    ap.add_argument("--mode", choices=["doc", "pages", "both"], default="doc")
    ap.add_argument("--outdir", default=None, help="default: next to each input json")
    ap.add_argument("--name", choices=["doc_id", "source"], default="doc_id", dest="naming")
    ap.add_argument("--front-matter", action="store_true", dest="front")
    ap.add_argument("--footnotes", choices=["details", "md"], default="details")
    ap.add_argument("--levels", choices=["auto", "formatting", "numbering", "outline"], default="auto",
                    help="which heading level estimate to use")
    ap.add_argument("--explain", action="store_true", help="write <name>.merge.log: why paragraphs were merged or not")
    ap.add_argument("--drop-running", action="store_true",
                    help="pages mode: also drop headers/footers/page numbers")
    ap.add_argument("--page-format", default="Start of page {n}")
    a = ap.parse_args()
    convert_many(a.inputs, outdir=a.outdir, modes=("doc", "pages") if a.mode == "both" else (a.mode,),
                 levels=a.levels, footnotes=a.footnotes, front=a.front, naming=a.naming,
                 drop_running=a.drop_running, page_format=a.page_format, explain=a.explain)
