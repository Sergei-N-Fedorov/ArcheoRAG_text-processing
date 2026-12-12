import csv
import json
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader, PdfWriter

from state_store import PipelineStateStore
from toc_extractor import build_unified_filename_stem, load_abbr_map, resolve_publication_abbr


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


def split_pdf_from_record(
    pdf_path: Path,
    doc_record: dict[str, Any],
    out_dir: Path,
    store: PipelineStateStore,
    abbr_map: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Split a volume/collection PDF into unified Latin-named article PDFs stored flat in out_dir."""
    abbr_map = abbr_map if abbr_map is not None else load_abbr_map()
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = doc_record.get("manifest") or {}
    offset: int = int(doc_record.get("offset") or 0)
    doc_type: str = str(doc_record.get("doc_type") or "collection")

    pub_abbr = resolve_publication_abbr(
        publication_title=str(manifest.get("publication_title") or ""),
        series_or_conf=str(manifest.get("series_or_conference") or ""),
        suggested_abbr=str(manifest.get("resolved_abbr") or manifest.get("suggested_abbr") or ""),
        abbr_map=abbr_map,
    )

    raw_vol_key = str(manifest.get("volume_cite_key") or f"{pub_abbr}_{manifest.get('year') or '0000'}_vol")
    vol_bibtex_raw = str(manifest.get("volume_bibtex") or "").strip()
    vol_bibtex = (
        deduplicate_bibtex_entry(vol_bibtex_raw, store.used_bib_keys, fallback_prefix=raw_vol_key)
        if vol_bibtex_raw
        else ""
    )
    effective_vol_key = _extract_bibtex_key(vol_bibtex) or raw_vol_key

    raw_articles = manifest.get("articles") or []
    records: list[dict[str, Any]] = []

    for i, art in enumerate(raw_articles):
        start_pub = art.get("start_page")
        if not isinstance(start_pub, int):
            continue

        start_idx = start_pub - 1 + offset
        end_pub = art.get("end_page")
        if isinstance(end_pub, int) and end_pub >= start_pub:
            end_idx = end_pub - 1 + offset
        elif i + 1 < len(raw_articles) and isinstance(raw_articles[i + 1].get("start_page"), int):
            end_idx = (raw_articles[i + 1]["start_page"] - 1 + offset) - 1
        else:
            end_idx = total_pages - 1

        start_idx = max(0, min(start_idx, total_pages - 1))
        end_idx = max(start_idx, min(end_idx, total_pages - 1))

        writer = PdfWriter()
        for p in range(start_idx, end_idx + 1):
            writer.add_page(reader.pages[p])

        authors = art.get("authors")
        authors_str = ", ".join(str(a) for a in authors) if isinstance(authors, list) else str(authors or "")
        surname = art.get("primary_author_surname")
        if not surname and authors_str.strip():
            surname = authors_str.split(",")[0].strip().split()[-1]

        stem = build_unified_filename_stem(
            pub_abbr=pub_abbr,
            year=manifest.get("year"),
            volume=manifest.get("volume"),
            issue=manifest.get("issue"),
            number=manifest.get("number"),
            author_surname=str(surname or ""),
            title=str(art.get("title") or f"item_{i + 1:02d}"),
            title_words=4,
            is_article=True,
        )

        out_pdf = out_dir / f"{stem}.pdf"
        counter = 2
        while out_pdf.exists():
            out_pdf = out_dir / f"{stem}_{counter}.pdf"
            counter += 1

        with out_pdf.open("wb") as f:
            writer.write(f)

        domains = art.get("domains") or []
        domains_list = (
            [d.strip() for d in domains.split(",") if d.strip()]
            if isinstance(domains, str)
            else [str(d).strip() for d in domains if str(d).strip()]
        )

        raw_bib = str(art.get("bibtex") or "").strip()
        if raw_bib and vol_bibtex:
            raw_bib = _ensure_crossref(raw_bib, effective_vol_key)
        bibtex_str = deduplicate_bibtex_entry(raw_bib, store.used_bib_keys, fallback_prefix=out_pdf.stem)
        cite_key = _extract_bibtex_key(bibtex_str) or out_pdf.stem

        records.append({
            "file_name": out_pdf.name,
            "relative_path": out_pdf.name,
            "source_pdf": pdf_path.name,
            "doc_type": doc_type,
            "pub_abbr": pub_abbr,
            "title": str(art.get("title") or ""),
            "authors": authors_str,
            "pub_pages": f"{start_pub}-{end_pub}" if isinstance(end_pub, int) else f"{start_pub}+",
            "pdf_pages": f"{start_idx + 1}-{end_idx + 1}",
            "domains": ", ".join(domains_list),
            "volume_cite_key": effective_vol_key if vol_bibtex else "",
            "cite_key": cite_key,
            "bibtex": bibtex_str,
        })

    (out_dir / f"{pdf_path.stem}_manifest_resolved.json").write_text(
        json.dumps(
            {
                "offset": offset,
                "offset_source": doc_record.get("offset_source"),
                "resolved_abbr": pub_abbr,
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


def write_final_indexes(out_dir: Path, all_records: list[dict[str, Any]], volume_entries: list[str]) -> None:
    """Write unified index.csv, bibliography.md, and bibliography.bib sorted alphabetically by filename."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sorted_records = sorted(all_records, key=lambda r: str(r.get("file_name") or "").lower())

    csv_path = out_dir / "index.csv"
    fieldnames = [
        "file_name",
        "source_pdf",
        "doc_type",
        "pub_abbr",
        "title",
        "authors",
        "pub_pages",
        "pdf_pages",
        "domains",
        "volume_cite_key",
        "cite_key",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted_records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    md_lines = ["# Unified Index and Bibliographic Reference\n"]
    bib_chunks: list[str] = list(volume_entries)

    for r in sorted_records:
        md_lines.append(f"## `{r['file_name']}`")
        md_lines.append(
            f"- **Source PDF:** `{r['source_pdf']}` | **Type:** `{r.get('doc_type', '')}` | "
            f"**PDF pages:** {r['pdf_pages']} | **Volume pages:** {r['pub_pages']}"
        )
        if r.get("authors"):
            md_lines.append(f"- **Authors:** {r['authors']}")
        if r.get("title"):
            md_lines.append(f"- **Title:** {r['title']}")
        if r.get("domains"):
            md_lines.append(f"- **Domains:** {r['domains']}")
        if r.get("volume_cite_key"):
            md_lines.append(f"- **Volume BibTeX Key:** `{r['volume_cite_key']}`")
        if r.get("bibtex"):
            md_lines.append("\n```bibtex\n" + r["bibtex"] + "\n```\n")
            bib_chunks.append(r["bibtex"])
        else:
            md_lines.append("")

    (out_dir / "bibliography.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "bibliography.bib").write_text("\n\n".join(bib_chunks) + ("\n" if bib_chunks else ""), encoding="utf-8")