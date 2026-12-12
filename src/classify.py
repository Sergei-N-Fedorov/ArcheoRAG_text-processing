from pathlib import Path
from typing import Any

from pypdf import PdfReader

from ocr_pdf import extract_page_text
from state_store import PipelineStateStore

SPLITTING_DOC_TYPES = {"journal_volume", "collection"}
WHOLE_DOC_TYPES = {
    "monograph",
    "textbook",
    "bibliography_guide",
    "encyclopaedia",
    "single_article",
    "aux_materials"
}
ALL_DOC_TYPES = SPLITTING_DOC_TYPES | WHOLE_DOC_TYPES


def classify_document_type(
    backend: Any,
    pdf_path: Path,
    reader: PdfReader,
    store: PipelineStateStore,
    doc_key: str,
    head_pages: int = 5,
    tail_pages: int = 2,
) -> dict[str, Any]:
    """Classify a PDF into splitting types (journal_volume, collection) or whole-document types."""
    total = len(reader.pages)
    head_indices = list(range(min(total, head_pages)))
    tail_indices = list(range(max(0, total - tail_pages), total))
    selected_indices = sorted(set(head_indices + tail_indices))

    excerpts = []
    for idx in selected_indices:
        txt = extract_page_text(pdf_path, reader, idx, store, doc_key, max_chars=2500)
        excerpts.append(f"--- PDF PAGE {idx + 1} ---\n{txt}")
    joined_text = "\n\n".join(excerpts)

    system_prompt = (
        "You classify academic PDF documents by publication type. "
        "Choose strictly one `doc_type` from: "
        "journal_volume, collection, monograph, textbook, bibliography_guide, encyclopaedia, single_article, aux_materials. "
        "Reply strictly with valid JSON."
    )

    user_prompt = f"""Classify this PDF ({total} pages total) from opening and closing excerpts.

Splitting types (split into separate files):
- "journal_volume": a journal issue or volume containing multiple papers/articles.
- "collection": an edited collection of papers, essays, or conference proceedings/abstracts.

Whole-document types (keep intact as one file):
- "monograph": a book or research monograph focused on a single topic.
- "textbook": a textbook, manual, or educational study guide.
- "bibliography_guide": a bibliography, literature index, or bibliographic reference guide.
- "encyclopaedia": an encyclopaedia, dictionary, or reference work.
- "single_article": a standalone single paper/article or preprint already in one file.
- "aux_materials": supplementary materials that are not standalone texts: illustrations, maps, covers, posters, etc.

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
        doc_type = "single_article" if total <= 25 else "collection"

    return {
        "doc_type": doc_type,
        "confidence": str(result.get("confidence") or "medium"),
        "reason": str(result.get("reason") or ""),
    }