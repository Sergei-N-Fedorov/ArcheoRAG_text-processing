import json
import shutil
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from ocr_pdf import extract_page_text
from splitter import _ensure_crossref, _extract_bibtex_key, deduplicate_bibtex_entry
from state_store import PipelineStateStore
from toc_extractor import build_unified_filename_stem, load_abbr_map, resolve_publication_abbr


def process_whole_document(
    pdf_path: Path,
    reader: PdfReader,
    doc_type: str,
    classification_info: dict[str, Any],
    backend: Any,
    store: PipelineStateStore,
    doc_key: str,
    out_dir: Path,
    abbr_map: dict[str, str] | None = None,
    head_pages: int = 8,
    tail_pages: int = 3,
) -> dict[str, Any]:
    """Extract metadata/BibTeX for a whole document and copy it with a unified Latin filename."""
    abbr_map = abbr_map if abbr_map is not None else load_abbr_map()
    total = len(reader.pages)
    head_indices = list(range(min(total, head_pages)))
    tail_indices = list(range(max(0, total - tail_pages), total))
    selected_indices = sorted(set(head_indices + tail_indices))

    excerpts = []
    for idx in selected_indices:
        txt = extract_page_text(pdf_path, reader, idx, store, doc_key, max_chars=3000)
        excerpts.append(f"--- PDF PAGE {idx + 1} ---\n{txt}")
    joined_text = "\n\n".join(excerpts)

    system_prompt = (
        "You are an academic cataloger and bibliographer. "
        "Extract metadata, academic domains, and a valid BibTeX entry for a document kept as a single file. "
        "Reply strictly with valid JSON."
    )

    user_prompt = f"""Extract bibliographic metadata for this PDF ({total} pages total), classified as "{doc_type}".

Return JSON:
{{
  "title": "...",
  "publication_or_series": "...",
  "suggested_abbr": "MONO",
  "authors": "...",
  "primary_author_surname": "Smith",
  "year": 2025,
  "volume": null,
  "issue": null,
  "number": null,
  "publisher": "...",
  "domains": ["history", "archaeology"],
  "bibtex": "@book{{Smith2025Title, ...}}"
}}

Rules:
- Use @book for monograph, textbook, bibliography_guide, encyclopaedia (or @article / @inproceedings when appropriate for single_article).
- `domains` should list 1-4 academic disciplines inferred from the title and subject matter.

Excerpts:
\"\"\"
{joined_text}
\"\"\"
"""
    meta = backend.chat_json(system_prompt, user_prompt, temperature=0.1, max_tokens=1500)
    pub_abbr = resolve_publication_abbr(
        publication_title=str(meta.get("publication_or_series") or meta.get("title") or ""),
        series_or_conf=str(meta.get("publication_or_series") or ""),
        suggested_abbr=str(meta.get("suggested_abbr") or ""),
        abbr_map=abbr_map,
    )

    is_single_article = doc_type == "single_article"
    surname = meta.get("primary_author_surname")
    if not surname and is_single_article:
        authors_raw = meta.get("authors")
        first_author = authors_raw[0] if isinstance(authors_raw, list) and authors_raw else str(authors_raw or "")
        surname = first_author.split(",")[0].strip().split()[-1] if first_author.strip() else ""

    stem = build_unified_filename_stem(
        pub_abbr=pub_abbr,
        year=meta.get("year"),
        volume=meta.get("volume"),
        issue=meta.get("issue"),
        number=meta.get("number"),
        author_surname=str(surname) if is_single_article else None,
        title=str(meta.get("title") or pdf_path.stem),
        title_words=4,
        is_article=is_single_article,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / f"{stem}.pdf"
    counter = 2
    while out_pdf.exists():
        out_pdf = out_dir / f"{stem}_{counter}.pdf"
        counter += 1

    shutil.copy2(pdf_path, out_pdf)

    domains = meta.get("domains") or []
    domains_list = (
        [d.strip() for d in domains.split(",") if d.strip()]
        if isinstance(domains, str)
        else [str(d).strip() for d in domains if str(d).strip()]
    )
    authors = meta.get("authors")
    authors_str = ", ".join(str(a) for a in authors) if isinstance(authors, list) else str(authors or "")

    raw_bib = str(meta.get("bibtex") or "").strip()
    bibtex_str = deduplicate_bibtex_entry(raw_bib, store.used_bib_keys, fallback_prefix=out_pdf.stem)
    cite_key = _extract_bibtex_key(bibtex_str) or out_pdf.stem

    record = {
        "file_name": out_pdf.name,
        "relative_path": out_pdf.name,
        "source_pdf": pdf_path.name,
        "doc_type": doc_type,
        "pub_abbr": pub_abbr,
        "title": str(meta.get("title") or pdf_path.stem),
        "authors": authors_str,
        "pub_pages": f"1-{total}",
        "pdf_pages": f"1-{total}",
        "domains": ", ".join(domains_list),
        "volume_cite_key": "",
        "cite_key": cite_key,
        "bibtex": bibtex_str,
    }

    (out_dir / f"{out_pdf.stem}_meta.json").write_text(
        json.dumps({"classification": classification_info, "metadata": meta, "record": record}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return record