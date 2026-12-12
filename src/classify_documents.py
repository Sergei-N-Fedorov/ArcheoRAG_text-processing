# Initial version is by Gemini

import shutil
from pathlib import Path
from typing import Any

from pypdf import PdfReader

# What kinds of documents are to be split into parts 
SPLITTING_DOC_TYPES = {"journal_volume", "collection"}
# What kinds of documents should be kept as is
WHOLE_DOC_TYPES = {
    "monograph",
    "textbook",
    "bibliography_guide",
    "encyclopaedia",
    "single_article",
}
ALL_DOC_TYPES = SPLITTING_DOC_TYPES | WHOLE_DOC_TYPES


def classify_document_type(
    backend: Any,
    pdf_path: Path,
    reader: PdfReader,
    ocr_cache: dict[int, str],
    head_pages: int = 5,
    tail_pages: int = 4,
) -> dict[str, Any]:
    """Classify a PDF into splitting types (journal_volume, collection) or whole-document types."""
    total = len(reader.pages)
    head_indices = list(range(min(total, head_pages)))
    tail_indices = list(range(max(0, total - tail_pages), total))
    selected_indices = sorted(set(head_indices + tail_indices))

    excerpts = []
    for idx in selected_indices:
        # Uses extract_page_text_with_ocr from your OCR step
        txt = extract_page_text_with_ocr(pdf_path, reader, idx, ocr_cache, max_chars=2500)
        excerpts.append(f"--- PDF PAGE {idx + 1} ---\n{txt}")
    joined_text = "\n\n".join(excerpts)

    system_prompt = (
        "You classify academic PDF documents by publication type. "
        "Choose strictly one `doc_type` from: "
        "journal_volume, collection, monograph, textbook, bibliography_guide, encyclopaedia, single_article. "
        "Reply strictly with valid JSON."
    )

    user_prompt = f"""Classify this PDF ({total} pages total) based on opening and closing page excerpts.

Splitting types (multi-item works to be split into separate files):
- "journal_volume": a journal issue or volume containing multiple articles.
- "collection": an edited collection of papers, essays, or conference abstracts/proceedings.

Whole-document types (keep as a single file, do NOT split):
- "monograph": a book or research monograph focused on a single topic.
- "textbook": a textbook, manual, or educational study guide.
- "bibliography_guide": a bibliography, literature index, or bibliographic reference guide.
- "encyclopaedia": an encyclopaedia, dictionary, or general reference work.
- "single_article": a standalone single article or preprint already in one file.

Return JSON:
{{
  "doc_type": "monograph",
  "confidence": "high",
  "reason": "brief explanation"
}}

Excerpts:
\"\"\"
{joined_text}
\"\"\"
"""
    result = backend.chat_json(system_prompt, user_prompt, temperature=0.0, max_tokens=256)
    doc_type = str(result.get("doc_type") or "").strip()
    if doc_type not in ALL_DOC_TYPES:
        # Safe fallback: multi-page works default to collection if uncertain, very short to single_article
        doc_type = "single_article" if total <= 25 else "collection"

    return {
        "doc_type": doc_type,
        "confidence": str(result.get("confidence") or "medium"),
        "reason": str(result.get("reason") or ""),
    }


def extract_whole_document_metadata(
    backend: Any,
    pdf_path: Path,
    reader: PdfReader,
    doc_type: str,
    ocr_cache: dict[int, str],
    head_pages: int = 8,
    tail_pages: int = 3,
) -> dict[str, Any]:
    """Extract bibliographic metadata, BibTeX entry, and domains for a document kept whole."""
    total = len(reader.pages)
    head_indices = list(range(min(total, head_pages)))
    tail_indices = list(range(max(0, total - tail_pages), total))
    selected_indices = sorted(set(head_indices + tail_indices))

    excerpts = []
    for idx in selected_indices:
        txt = extract_page_text_with_ocr(pdf_path, reader, idx, ocr_cache, max_chars=3000)
        excerpts.append(f"--- PDF PAGE {idx + 1} ---\n{txt}")
    joined_text = "\n\n".join(excerpts)

    system_prompt = (
        "You are an academic cataloger and bibliographer. "
        "Extract clean metadata, a standardized filename stem (without extension), academic domains, "
        "and a valid BibTeX entry for a document that will NOT be split. "
        "Reply strictly with valid JSON."
    )

    user_prompt = f"""Extract bibliographic metadata for this PDF ({total} pages total), classified as "{doc_type}".

Return JSON:
{{
  "title": "...",
  "authors": "...",
  "year": 2025,
  "publisher": "...",
  "filename_stem": "2025_Author_Short_Title",
  "domains": ["history", "archaeology"],
  "bibtex": "@book{{CiteKey2025, ...}}"
}}

Rules:
- Use @book for monograph, textbook, bibliography_guide, encyclopaedia (or @article / @inproceedings when appropriate for single_article).
- `filename_stem` must have no extension, spaces, or invalid filesystem characters.
- `domains` should list 1-4 academic disciplines inferred from the title and subject matter.

Excerpts:
\"\"\"
{joined_text}
\"\"\"
"""
    return backend.chat_json(system_prompt, user_prompt, temperature=0.1, max_tokens=1500)


def process_whole_document(
    pdf_path: Path,
    reader: PdfReader,
    doc_type: str,
    classification_info: dict[str, Any],
    backend: Any,
    ocr_cache: dict[int, str],
    out_dir: Path,
    used_bib_keys: set[str],
) -> dict[str, Any]:
    """Copy whole document to output folder without splitting and return an index record."""
    meta = extract_whole_document_metadata(backend, pdf_path, reader, doc_type, ocr_cache)

    whole_dir = out_dir / "_whole_documents"
    whole_dir.mkdir(parents=True, exist_ok=True)

    stem = sanitize_filename(str(meta.get("filename_stem") or pdf_path.stem))
    out_pdf = whole_dir / f"{stem}.pdf"
    counter = 2
    while out_pdf.exists():
        out_pdf = whole_dir / f"{stem}_{counter}.pdf"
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
    bibtex_str = deduplicate_bibtex_entry(raw_bib, used_bib_keys, fallback_prefix=out_pdf.stem)

    record = {
        "file_name": out_pdf.name,
        "relative_path": str(out_pdf.relative_to(out_dir)),
        "source_pdf": pdf_path.name,
        "doc_type": doc_type,
        "title": str(meta.get("title") or pdf_path.stem),
        "authors": authors_str,
        "pub_pages": f"1-{len(reader.pages)}",
        "pdf_pages": f"1-{len(reader.pages)}",
        "domains": ", ".join(domains_list),
        "volume_cite_key": "",
        "bibtex": bibtex_str,
    }

    (whole_dir / f"{out_pdf.stem}_meta.json").write_text(
        json.dumps(
            {
                "classification": classification_info,
                "metadata": meta,
                "record": record,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return record


def process_directory_two_stage(
    input_dir: Path,
    out_dir: Path,
    model_name: str = "Qwen3.8",
    backend_type: str = "vllm",
    base_url: str = "http://localhost:8000/v1",
    api_key: str = "local",
    override_file: Path | None = None,
    default_offset_override: int | None = None,
) -> None:
    """Stage 1: classify all PDFs. Stage 2: split journal_volume/collection or index whole documents."""
    if backend_type == "openai":
        backend: Any = OpenAIChatBackend(model_name=model_name, base_url=base_url, api_key=api_key)
    else:
        tp_size = int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1"))
        gpu_util = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.85"))
        backend = VLLMChatBackend(
            model_name=model_name,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_util,
        )

    overrides = load_offset_overrides(override_file)
    pdf_files = sorted(input_dir.glob("*.pdf"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: classify all PDFs first and cache per-file OCR + reader
    classified_items: list[tuple[Path, PdfReader, dict[int, str], dict[str, Any]]] = []
    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        ocr_cache: dict[int, str] = {}
        cls_info = classify_document_type(backend, pdf_path, reader, ocr_cache)
        print(f"[Stage 1] {pdf_path.name} -> {cls_info['doc_type']} ({cls_info['confidence']})")
        classified_items.append((pdf_path, reader, ocr_cache, cls_info))

    # Stage 2: split eligible volumes/collections or index whole documents
    all_records: list[dict[str, Any]] = []
    volume_entries: list[str] = []
    used_bib_keys: set[str] = set()

    for pdf_path, reader, ocr_cache, cls_info in classified_items:
        doc_type = cls_info["doc_type"]
        if doc_type in SPLITTING_DOC_TYPES:
            offset, first_info, offset_source = resolve_offset_for_pdf(
                pdf_path=pdf_path,
                backend=backend,
                reader=reader,
                overrides=overrides,
                default_override=default_offset_override,
            )
            print(f"[Stage 2 - Split] {pdf_path.name} ({doc_type}): offset={offset} ({offset_source}), first={first_info}")
            manifest = extract_toc_and_metadata(backend, reader, ocr_cache=ocr_cache)
            records, vol_bibtex = split_pdf_and_save_manifest(
                pdf_path=pdf_path,
                manifest=manifest,
                offset=offset,
                offset_source=offset_source,
                out_dir=out_dir,
                used_bib_keys=used_bib_keys,
            )
            for r in records:
                r["doc_type"] = doc_type
            if vol_bibtex:
                volume_entries.append(vol_bibtex)
            all_records.extend(records)
        else:
            print(f"[Stage 2 - Whole] {pdf_path.name} ({doc_type}): keeping intact")
            rec = process_whole_document(
                pdf_path=pdf_path,
                reader=reader,
                doc_type=doc_type,
                classification_info=cls_info,
                backend=backend,
                ocr_cache=ocr_cache,
                out_dir=out_dir,
                used_bib_keys=used_bib_keys,
            )
            all_records.append(rec)

    write_indexes(out_dir, all_records, volume_entries)
    print(f"Done. Outputs written to {out_dir}")