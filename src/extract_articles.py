# Initial version is by Gemini

import csv
import json
import os
import re
from pathlib import Path
from typing import Any

from PIL import Image
import pypdfium2 as pdfium
import pytesseract

import torch
from openai import OpenAI
from pypdf import PdfReader, PdfWriter

try:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    HAS_VLLM = True
except ImportError:
    HAS_VLLM = False


class VLLMChatBackend:
    """In-process vLLM backend enforcing GPU usage when available."""

    def __init__(self, model_name: str, tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.85):
        if not HAS_VLLM:
            raise RuntimeError("vllm is not installed. Install vllm or pass --backend openai to use an OpenAI-compatible server.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available, and GPU execution is required.")

        device_count = torch.cuda.device_count()
        tp_size = min(max(1, tensor_parallel_size), device_count)
        self.llm = LLM(
            model=model_name,
            device="cuda",
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
        )

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> dict[str, Any]:
        prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        guided = GuidedDecodingParams(json={"type": "object"})
        params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            guided_decoding=guided,
        )
        outputs = self.llm.generate([prompt], sampling_params=params)
        text = outputs[0].outputs[0].text.strip()
        return _parse_json_loose(text)


class OpenAIChatBackend:
    """Fallback OpenAI-compatible endpoint client."""

    def __init__(self, model_name: str, base_url: str = "http://localhost:8000/v1", api_key: str = "local"):
        self.model_name = model_name
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> dict[str, Any]:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        return _parse_json_loose(raw)


def _parse_json_loose(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def sanitize_filename(name: str, max_len: int = 140) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "", name).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:max_len] or "article"


def extract_page_text_with_ocr(
    pdf_path: Path,
    reader: PdfReader,
    page_idx: int,
    ocr_cache: dict[int, str],
    max_chars: int = 4000,
    min_native_chars: int = 30,
    ocr_lang: str = "rus+eng",
    ocr_dpi: int = 200,
) -> str:
    """Return native PDF text layer if present, otherwise run OCR and cache per page."""
    native_text = reader.pages[page_idx].extract_text() or ""
    cleaned_native = re.sub(r"\s+", " ", native_text).strip()

    if len(cleaned_native) >= min_native_chars:
        text = re.sub(r"\n{3,}", "\n\n", native_text).strip()
        return text[:max_chars]

    if page_idx in ocr_cache:
        return ocr_cache[page_idx][:max_chars]

    # if not HAS_OCR:
    #     ocr_cache[page_idx] = ""
    #     return ""

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = doc[page_idx]
        scale = ocr_dpi / 72.0
        bitmap = page.render(scale=scale)
        pil_image: Image.Image = bitmap.to_pil()
        ocr_text = pytesseract.image_to_string(pil_image, lang=ocr_lang) or ""
    finally:
        doc.close()

    cleaned_ocr = re.sub(r"\n{3,}", "\n\n", ocr_text).strip()
    ocr_cache[page_idx] = cleaned_ocr
    return cleaned_ocr[:max_chars]


def extract_page_text(reader: PdfReader, page_idx: int, max_chars: int = 4000) -> str:
    text = reader.pages[page_idx].extract_text() or ""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars]


def find_first_article_offset(
    backend: Any,
    pdf_path: Path,
    reader: PdfReader,
    ocr_cache: dict[int, str],
    max_scan_pages: int = 15,
) -> tuple[int, dict[str, Any] | None]:
    """Scan page by page for the start of the first article (or substantial preface) to compute page offset."""
    total = len(reader.pages)
    limit = min(total, max_scan_pages)

    system_prompt = (
        "You determine page numbering offsets in academic journals and edited volumes. "
        "Treat a substantial preface/foreword/introduction as a valid starting item if it functions as an opening paper. "
        "Reply strictly with valid JSON."
    )

    for idx in range(limit):
        pdf_page_num = idx + 1
        #page_text = extract_page_text(reader, idx)
        page_text = extract_page_text_with_ocr(pdf_path, reader, idx, ocr_cache, max_chars=3500)
        if not page_text:
            continue

        user_prompt = f"""
            Inspect PDF page {pdf_page_num} from an academic journal or edited volume.
            Determine whether this page is the start of the FIRST article or substantial preface/introduction
            (exclude title pages, copyright/imprint pages, table of contents, and brief editorial notes).

            If this page starts the first article or substantial preface:
            - "is_first_article": true
            - "title": string or null
            - "toc_page_number": integer page number shown on the page or in the table of contents for this item, or null

            Otherwise:
            - "is_first_article": false, "title": null, "toc_page_number": null

            Page text:
            \"\"\"
            {page_text}
            \"\"\"
            """
        data = backend.chat_json(system_prompt, user_prompt, temperature=0.0, max_tokens=256)
        if data.get("is_first_article") is True:
            toc_page = data.get("toc_page_number")
            if isinstance(toc_page, int) and toc_page > 0:
                offset = pdf_page_num - toc_page
            else:
                offset = pdf_page_num - 1
            return offset, {
                "pdf_page": pdf_page_num,
                "toc_page_number": toc_page,
                "title": data.get("title"),
            }

    return 0, None


def extract_toc_and_metadata(
    backend: Any,
    pdf_path: Path,
    reader: PdfReader,
    ocr_cache: dict[int, str],
    head_pages: int = 10,       # where the volume metadata may be
    tail_pages: int = 8,        # where the ToC may be
) -> dict[str, Any]:
    """Extract volume metadata, a volume-level BibTeX entry, and all articles (including long prefaces)."""
    total = len(reader.pages)
    head_indices = list(range(min(total, head_pages)))
    tail_indices = list(range(max(0, total - tail_pages), total))
    selected_indices = sorted(set(head_indices + tail_indices))

    chunks = []
    for idx in selected_indices:
        #txt = extract_page_text(reader, idx, max_chars=3500)
        txt = extract_page_text_with_ocr(pdf_path, reader, idx, ocr_cache, max_chars=3500)
        chunks.append(f"--- PDF PAGE {idx + 1} ---\n{txt}")
    context_text = "\n\n".join(chunks)

    system_prompt = (
        "You are an academic bibliographer and volume indexer. "
        "Include any long preface, foreword, or introduction as a separate item in `articles`. "
        "Generate a volume-level BibTeX entry (`volume_bibtex`) and reference its `crossref` / `booktitle` / `journal` key inside each article's BibTeX entry when appropriate. "
        "Reply strictly with valid JSON."
    )

    user_prompt = f"""Below are excerpts from the opening and closing pages of a PDF volume ({total} pages total).
                      Extract volume metadata and a volume-level BibTeX record from the title and copyright/imprint pages.
                      Extract all articles' metadata and BibTeX records (including any long preface/foreword/introduction) from the table of contents.

Return JSON according to this example structure:
{{
  "publication_title": "...",
  "year": 2025,
  "volume_or_issue": 5,
  "volume_cite_key": "VolumeKey2025",
  "volume_bibtex": "@book{{VolumeKey2025, series={...}, ...}}",
  "articles": [
    {{
      "title": "...",
      "authors": "...",
      "start_page": 5,
      "end_page": 14,
      "filename_stem": "EditionAcronym_2025_05_FirstAuthor_ShortTitle",
      "domains": ["history", "archaeology"],
      "bibtex": "@incollection{{Author2025TitleBeginning, crossref={{VolumeKey2025}}, ...}}"
    }}
  ]
}}

Rules:
- `start_page` and `end_page` must be integers in volume/TOC numbering (`end_page` may be the page right before the start of the next article, or null if unknown).
- `filename_stem` must have no extension, spaces, or invalid filesystem characters; basically, only Latin characters, numbers, and underscores.
- `filename_stem` should include an acronym of the book/journal/collection title, the year, the volume/issue, the first author surname, and a few words from the paper's title.
- `volume_cite_key` can also be the acronym, year, and issue.
- `domains` should list 1-4 academic disciplines inferred from the title (e.g., "history", "pedagogy", "biology", "organic chemistry", "archaeology").
- Each article's `bibtex` should reference `volume_cite_key` via `crossref={{{...}}}` (or `booktitle`/`journal` matching the volume).

Excerpts:
\"\"\"
{context_text}
\"\"\"
"""
    return backend.chat_json(system_prompt, user_prompt, temperature=0.4, max_tokens=4096)


def _extract_bibtex_key(entry: str) -> str | None:
    match = re.match(r"^\s*@\w+\s*\{\s*([^,\s]+)\s*,", entry.strip())
    return match.group(1) if match else None


def _replace_bibtex_key(entry: str, new_key: str) -> str:
    return re.sub(r"^(\s*@\w+\s*\{\s*)([^,\s]+)(\s*,)", rf"\g<1>{new_key}\g<3>", entry.strip(), count=1)


def _ensure_crossref(entry: str, volume_key: str) -> str:
    if not volume_key or not entry.strip():
        return entry.strip()
    if re.search(r"\bcrossref\s*=", entry, flags=re.IGNORECASE):
        return entry.strip()
    last_brace = entry.rfind("}")
    if last_brace == -1:
        return entry.strip()
    prefix = entry[:last_brace].rstrip()
    sep = "" if prefix.endswith(",") else ","
    return f"{prefix}{sep}\n  crossref = {{{volume_key}}}\n}}"


def deduplicate_bibtex_entry(entry: str, used_keys: set[str], fallback_prefix: str = "item") -> str:
    entry = entry.strip()
    if not entry:
        return ""
    key = _extract_bibtex_key(entry) or fallback_prefix
    candidate = key
    idx = 2
    while candidate.lower() in used_keys:
        candidate = f"{key}_{idx}"
        idx += 1
    used_keys.add(candidate.lower())
    if candidate != key or _extract_bibtex_key(entry) is None:
        entry = _replace_bibtex_key(entry, candidate)
    return entry


def load_offset_overrides(override_file: Path | None) -> dict[str, int]:
    """Load optional manual per-PDF page offsets from a JSON mapping {filename: offset}."""
    overrides: dict[str, int] = {}
    if override_file and override_file.exists():
        data = json.loads(override_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, int):
                    overrides[k] = v

    env_map = os.getenv("PDF_OFFSET_OVERRIDES_JSON", "").strip()
    if env_map:
        data = json.loads(env_map)
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, int):
                    overrides[k] = v
    return overrides


def resolve_offset_for_pdf(
    pdf_path: Path,
    backend: Any,
    reader: PdfReader,
    ocr_cache: dict[int, str],
    overrides: dict[str, int],
    default_override: int | None = None,
) -> tuple[int, dict[str, Any] | None, str]:
    if pdf_path.name in overrides:
        return overrides[pdf_path.name], None, "manual_file_or_map"
    if pdf_path.stem in overrides:
        return overrides[pdf_path.stem], None, "manual_file_or_map"
    if default_override is not None:
        return default_override, None, "manual_env_override"
    offset, info = find_first_article_offset(backend, pdf_path, reader, ocr_cache)
    return offset, info, "auto_detected"


def split_pdf_and_save_manifest(
    pdf_path: Path,
    manifest: dict[str, Any],
    offset: int,
    offset_source: str,
    out_dir: Path,
    used_bib_keys: set[str],
) -> tuple[list[dict[str, Any]], str]:
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    articles_dir = out_dir / pdf_path.stem
    articles_dir.mkdir(parents=True, exist_ok=True)

    raw_vol_key = str(manifest.get("volume_cite_key") or f"{sanitize_filename(pdf_path.stem, 40)}_vol")
    vol_bibtex_raw = str(manifest.get("volume_bibtex") or "").strip()
    vol_bibtex = deduplicate_bibtex_entry(vol_bibtex_raw, used_bib_keys, fallback_prefix=raw_vol_key) if vol_bibtex_raw else ""
    effective_vol_key = _extract_bibtex_key(vol_bibtex) or raw_vol_key

    raw_articles = manifest.get("articles", [])
    records: list[dict[str, Any]] = []
    used_names: set[str] = set()

    for i, art in enumerate(raw_articles):
        start_pub = art.get("start_page")
        if not isinstance(start_pub, int):
            continue

        start_idx = start_pub - 1 + offset

        end_pub = art.get("end_page")
        if isinstance(end_pub, int) and end_pub >= start_pub:
            end_idx = end_pub - 1 + offset
        elif i + 1 < len(raw_articles) and isinstance(raw_articles[i + 1].get("start_page"), int):
            next_start_idx = raw_articles[i + 1]["start_page"] - 1 + offset
            end_idx = next_start_idx - 1
        else:
            end_idx = total_pages - 1

        start_idx = max(0, min(start_idx, total_pages - 1))
        end_idx = max(start_idx, min(end_idx, total_pages - 1))

        writer = PdfWriter()
        for p in range(start_idx, end_idx + 1):
            writer.add_page(reader.pages[p])

        stem = sanitize_filename(str(art.get("filename_stem") or f"article_{i + 1:02d}"))
        unique_stem = stem
        counter = 2
        while unique_stem.lower() in used_names:
            unique_stem = f"{stem}_{counter}"
            counter += 1
        used_names.add(unique_stem.lower())

        out_pdf = articles_dir / f"{unique_stem}.pdf"
        with out_pdf.open("wb") as f:
            writer.write(f)

        domains = art.get("domains") or []
        domains_list = (
            [d.strip() for d in domains.split(",") if d.strip()]
            if isinstance(domains, str)
            else [str(d).strip() for d in domains if str(d).strip()]
        )

        authors = art.get("authors")
        authors_str = ", ".join(str(a) for a in authors) if isinstance(authors, list) else str(authors or "")

        raw_bib = str(art.get("bibtex") or "").strip()
        if raw_bib and vol_bibtex:
            raw_bib = _ensure_crossref(raw_bib, effective_vol_key)
        bibtex_str = deduplicate_bibtex_entry(raw_bib, used_bib_keys, fallback_prefix=f"{unique_stem}_{i + 1}")

        records.append({
            "file_name": out_pdf.name,
            "relative_path": str(out_pdf.relative_to(out_dir)),
            "source_pdf": pdf_path.name,
            "title": str(art.get("title") or ""),
            "authors": authors_str,
            "pub_pages": f"{start_pub}-{end_pub}" if isinstance(end_pub, int) else f"{start_pub}+",
            "pdf_pages": f"{start_idx + 1}-{end_idx + 1}",
            "domains": ", ".join(domains_list),
            "volume_cite_key": effective_vol_key if vol_bibtex else "",
            "bibtex": bibtex_str,
        })

    (articles_dir / "manifest_resolved.json").write_text(
        json.dumps(
            {
                "offset": offset,
                "offset_source": offset_source,
                "volume_bibtex": vol_bibtex,
                "manifest": manifest,
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return records, vol_bibtex


def write_indexes(out_dir: Path, all_records: list[dict[str, Any]], volume_entries: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "index.csv"
    fieldnames = [
        "file_name",
        "relative_path",
        "source_pdf",
        "title",
        "authors",
        "pub_pages",
        "pdf_pages",
        "domains",
        "volume_cite_key",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    md_lines = ["# Article Index and Bibliographic Reference\n"]
    bib_chunks: list[str] = list(volume_entries)

    for r in all_records:
        md_lines.append(f"## `{r['file_name']}`")
        md_lines.append(f"- **Source PDF:** `{r['source_pdf']}` (PDF pages: {r['pdf_pages']}, volume pages: {r['pub_pages']})")
        if r["authors"]:
            md_lines.append(f"- **Authors:** {r['authors']}")
        if r["title"]:
            md_lines.append(f"- **Title:** {r['title']}")
        if r["domains"]:
            md_lines.append(f"- **Domains:** {r['domains']}")
        if r["volume_cite_key"]:
            md_lines.append(f"- **Volume BibTeX Key:** `{r['volume_cite_key']}`")
        if r["bibtex"]:
            md_lines.append("\n```bibtex\n" + r["bibtex"] + "\n```\n")
            bib_chunks.append(r["bibtex"])
        else:
            md_lines.append("")

    (out_dir / "bibliography.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "bibliography.bib").write_text("\n\n".join(bib_chunks) + ("\n" if bib_chunks else ""), encoding="utf-8")


def process_directory(
    input_dir: Path,
    out_dir: Path,
    model_name: str = "Qwen3.8",
    backend_type: str = "vllm",
    base_url: str = "http://localhost:8000/v1",
    api_key: str = "local",
    override_file: Path | None = None,
    default_offset_override: int | None = None,
) -> None:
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
    all_records: list[dict[str, Any]] = []
    volume_entries: list[str] = []
    used_bib_keys: set[str] = set()

    for pdf_path in pdf_files:
        ocr_cache: dict[int, str] = {}
        reader = PdfReader(str(pdf_path))
        offset, first_info, offset_source = resolve_offset_for_pdf(
            pdf_path=pdf_path,
            backend=backend,
            reader=reader,
            ocr_cache=ocr_cache,
            overrides=overrides,
            default_override=default_offset_override,
        )
        print(f"Processing {pdf_path.name}: offset={offset} ({offset_source}), first={first_info}")

        manifest = extract_toc_and_metadata(backend, reader)
        records, vol_bibtex = split_pdf_and_save_manifest(
            pdf_path=pdf_path,
            manifest=manifest,
            offset=offset,
            offset_source=offset_source,
            out_dir=out_dir,
            used_bib_keys=used_bib_keys,
        )
        if vol_bibtex:
            volume_entries.append(vol_bibtex)
        all_records.extend(records)

    write_indexes(out_dir, all_records, volume_entries)
    print(f"Done. Outputs written to {out_dir}")


if __name__ == "__main__":
    env_offset_raw = os.getenv("PDF_OFFSET_OVERRIDE", "").strip()
    env_offset = int(env_offset_raw) if env_offset_raw else None
    override_path_raw = os.getenv("PDF_OFFSET_OVERRIDES_FILE", "").strip()
    override_path = Path(override_path_raw) if override_path_raw else None

    process_directory(
        input_dir=Path(os.getenv("PDF_INPUT_DIR", "./pdfs")),
        out_dir=Path(os.getenv("PDF_OUT_DIR", "./output")),
        model_name=os.getenv("LLM_MODEL", "Qwen3.8"),
        backend_type=os.getenv("LLM_BACKEND", "vllm"),
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"),
        api_key=os.getenv("LLM_API_KEY", "local"),
        override_file=override_path,
        default_offset_override=env_offset,
    )