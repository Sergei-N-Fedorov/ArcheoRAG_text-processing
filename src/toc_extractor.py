import json
import os
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from ocr_pdf import extract_page_text
from state_store import PipelineStateStore

_TRANSLIT_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def to_latin_slug(text: str, max_words: int | None = None, max_len: int = 80) -> str:
    """Transliterate/normalize text into clean ASCII Latin tokens separated by underscores."""
    s = (text or "").lower().strip()
    s = "".join(_TRANSLIT_MAP.get(ch, ch) for ch in s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    words = [w for w in s.split() if w]
    if max_words is not None:
        words = words[:max_words]
    slug = "_".join(words)
    return slug[:max_len].strip("_") or "item"


def load_abbr_map(abbr_file: Path | None = None) -> dict[str, str]:
    """Load optional publication-to-abbreviation mapping {title_or_alias: LATIN_ABBR}."""
    mapping: dict[str, str] = {}
    env_file = os.getenv("PDF_ABBR_MAP_FILE", "").strip()
    path = abbr_file or (Path(env_file) if env_file else None)
    if path and path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                clean_abbr = re.sub(r"[^A-Za-z0-9]+", "", str(v)).upper()
                if str(k).strip() and clean_abbr:
                    mapping[str(k).strip().lower()] = clean_abbr

    env_json = os.getenv("PDF_ABBR_MAP_JSON", "").strip()
    if env_json:
        raw = json.loads(env_json)
        if isinstance(raw, dict):
            for k, v in raw.items():
                clean_abbr = re.sub(r"[^A-Za-z0-9]+", "", str(v)).upper()
                if str(k).strip() and clean_abbr:
                    mapping[str(k).strip().lower()] = clean_abbr
    return mapping


def resolve_publication_abbr(
    publication_title: str,
    series_or_conf: str,
    suggested_abbr: str,
    abbr_map: dict[str, str],
) -> str:
    """Match publication against user-provided map or normalize a consistent Latin abbreviation."""
    candidates = [
        (publication_title or "").strip().lower(),
        (series_or_conf or "").strip().lower(),
    ]
    for cand in candidates:
        if not cand:
            continue
        if cand in abbr_map:
            return abbr_map[cand]
        for known_title, abbr in abbr_map.items():
            if len(known_title) >= 4 and (known_title in cand or cand in known_title):
                return abbr

    clean_suggested = re.sub(r"[^A-Za-z]+", "", suggested_abbr or "")
    if clean_suggested:
        return clean_suggested[:12]

    words = [w for w in re.sub(r"[^A-Za-z ]+", " ", to_latin_slug(publication_title or series_or_conf)).split() if w]
    if not words:
        return "PUB"
    if len(words) == 1:
        return words[0][:6]
    return "".join(w[0] for w in words[:6])


def format_vol_issue_tag(volume: Any, issue: Any, number: Any) -> str:
    """Build compact Latin volume/issue/number tag, e.g. v03n02 or i04, or empty string."""
    parts: list[str] = []
    for prefix, val in (("v", volume), ("n", issue), ("n", number)):
        if val is None:
            continue
        s = re.sub(r"[^A-Za-z0-9]+", "", str(val).strip()).lower()
        if not s or s in {"none", "null", "na"}:
            continue
        if s.isdigit():
            s = s.zfill(2)
        tag = f"{prefix}{s}"
        if tag not in parts:
            parts.append(tag)
    return "".join(parts)


def build_unified_filename_stem(
    pub_abbr: str,
    year: Any,
    volume: Any = None,
    issue: Any = None,
    number: Any = None,
    author_surname: str | None = None,
    title: str | None = None,
    title_words: int = 4,
    is_article: bool = True,
) -> str:
    """
    Build unified ASCII Latin filename stem:
    <PUB_ABBR>_<YEAR>[_<VOL_ISSUE>][_<SURNAME>][_<TITLE_WORDS>].
    """
    abbr_clean = re.sub(r"[^A-Za-z0-9]+", "", (pub_abbr or "PUB")).upper() or "PUB"
    yr_match = re.search(r"(1[89]\d\d|20\d\d)", str(year or ""))
    yr_str = yr_match.group(1) if yr_match else "0000"

    vol_tag = format_vol_issue_tag(volume, issue, number)
    tokens = [abbr_clean, yr_str]
    if vol_tag:
        tokens.append(vol_tag)

    if is_article:
        surname_slug = to_latin_slug(author_surname or "", max_words=2, max_len=24)
        if surname_slug and surname_slug != "item":
            tokens.append(surname_slug)
        title_slug = to_latin_slug(title or "", max_words=title_words, max_len=45)
        if title_slug and title_slug != "item":
            tokens.append(title_slug)
    else:
        title_slug = to_latin_slug(title or "", max_words=title_words, max_len=45)
        if title_slug and title_slug != "item":
            tokens.append(title_slug)

    return "_".join(tokens)


def load_offset_overrides(override_file: Path | None = None) -> dict[str, int]:
    overrides: dict[str, int] = {}
    env_file = os.getenv("PDF_OFFSET_OVERRIDES_FILE", "").strip()
    path = override_file or (Path(env_file) if env_file else None)
    if path and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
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


def find_first_article_offset(
    backend: Any,
    pdf_path: Path,
    reader: PdfReader,
    store: PipelineStateStore,
    doc_key: str,
    max_scan_pages: int = 35,
) -> tuple[int, dict[str, Any] | None]:
    """Scan page by page for the start of the first article (or substantial preface)."""
    total = len(reader.pages)
    limit = min(total, max_scan_pages)

    system_prompt = (
        "You determine page numbering offsets in academic journals and edited volumes. "
        "Treat a substantial preface/foreword/introduction as a valid opening paper. "
        "Reply strictly with valid JSON."
    )

    for idx in range(limit):
        pdf_page_num = idx + 1
        page_text = extract_page_text(pdf_path, reader, idx, store, doc_key, max_chars=3500)
        if not page_text:
            continue

        user_prompt = f"""Inspect PDF page {pdf_page_num} from an academic journal or edited volume.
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
            offset = (pdf_page_num - toc_page) if (isinstance(toc_page, int) and toc_page > 0) else (pdf_page_num - 1)
            return offset, {
                "pdf_page": pdf_page_num,
                "toc_page_number": toc_page,
                "title": data.get("title"),
            }

    return 0, None


def resolve_offset_for_pdf(
    pdf_path: Path,
    backend: Any,
    reader: PdfReader,
    store: PipelineStateStore,
    doc_key: str,
    overrides: dict[str, int] | None = None,
) -> tuple[int, dict[str, Any] | None, str]:
    overrides = overrides if overrides is not None else load_offset_overrides()
    if pdf_path.name in overrides:
        return overrides[pdf_path.name], None, "manual_map"
    if pdf_path.stem in overrides:
        return overrides[pdf_path.stem], None, "manual_map"

    env_offset = os.getenv("PDF_OFFSET_OVERRIDE", "").strip()
    if env_offset:
        return int(env_offset), None, "manual_env"

    offset, info = find_first_article_offset(backend, pdf_path, reader, store, doc_key)
    return offset, info, "auto_detected"


def extract_toc_and_metadata(
    backend: Any,
    pdf_path: Path,
    reader: PdfReader,
    store: PipelineStateStore,
    doc_key: str,
    abbr_map: dict[str, str] | None = None,
    head_pages: int = 12,
    tail_pages: int = 4,
) -> dict[str, Any]:
    """Extract volume metadata, volume BibTeX, and all articles (including long prefaces)."""
    abbr_map = abbr_map if abbr_map is not None else load_abbr_map()
    total = len(reader.pages)
    head_indices = list(range(min(total, head_pages)))
    tail_indices = list(range(max(0, total - tail_pages), total))
    selected_indices = sorted(set(head_indices + tail_indices))

    chunks = []
    for idx in selected_indices:
        txt = extract_page_text(pdf_path, reader, idx, store, doc_key, max_chars=3500)
        chunks.append(f"--- PDF PAGE {idx + 1} ---\n{txt}")
    context_text = "\n\n".join(chunks)

    system_prompt = (
        "You are an academic bibliographer and volume indexer. "
        "Include any long preface, foreword, or introduction as a separate item in `articles`. "
        "Generate a volume-level BibTeX entry (`volume_bibtex`) and reference `volume_cite_key` via `crossref` in article BibTeX entries when appropriate. "
        "Reply strictly with valid JSON."
    )

    user_prompt = f"""Below are excerpts from the opening and closing pages of a PDF volume ({total} pages total).
Extract volume metadata, a volume-level BibTeX entry, and all articles (including any long preface/foreword/introduction).

Return JSON:
{{
  "publication_title": "...",
  "series_or_conference": "...",
  "suggested_abbr": "ABC",
  "year": 2025,
  "volume": "1",
  "issue": "2",
  "number": null,
  "volume_cite_key": "ABC2025v01n02",
  "volume_bibtex": "@proceedings{{ABC2025v01n02, ...}}",
  "articles": [
    {{
      "title": "...",
      "authors": "...",
      "primary_author_surname": "Ivanov",
      "start_page": 5,
      "end_page": 14,
      "domains": ["history", "archaeology"],
      "bibtex": "@inproceedings{{Ivanov2025Title, crossref={{ABC2025v01n02}}, ...}}"
    }}
  ]
}}

Rules:
- `start_page` and `end_page` must be integers in volume/TOC numbering (`end_page` may be null if unknown).
- `domains` should list 1-4 academic disciplines inferred from the title (e.g., "history", "pedagogy", "biology", "organic chemistry", "archaeology").
- Provide `primary_author_surname` in Latin transliteration if possible (e.g., "Ivanov" or "Smith").

Excerpts:
\"\"\"
{context_text}
\"\"\"
"""
    manifest = backend.chat_json(system_prompt, user_prompt, temperature=0.1, max_tokens=4096)
    pub_abbr = resolve_publication_abbr(
        publication_title=str(manifest.get("publication_title") or ""),
        series_or_conf=str(manifest.get("series_or_conference") or ""),
        suggested_abbr=str(manifest.get("suggested_abbr") or ""),
        abbr_map=abbr_map,
    )
    manifest["resolved_abbr"] = pub_abbr

    for art in manifest.get("articles") or []:
        surname = art.get("primary_author_surname")
        if not surname:
            authors_raw = art.get("authors")
            first_author = authors_raw[0] if isinstance(authors_raw, list) and authors_raw else str(authors_raw or "")
            surname = first_author.split(",")[0].strip().split()[-1] if first_author.strip() else ""
        art["filename_stem"] = build_unified_filename_stem(
            pub_abbr=pub_abbr,
            year=manifest.get("year"),
            volume=manifest.get("volume"),
            issue=manifest.get("issue"),
            number=manifest.get("number"),
            author_surname=str(surname),
            title=str(art.get("title") or ""),
            title_words=4,
            is_article=True,
        )

    return manifest