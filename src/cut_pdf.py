# Initial version was by Gemini

import json
import re
from pathlib import Path
from pypdf import PdfReader, PdfWriter


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "", name).strip()
    return re.sub(r"\s+", "_", cleaned)[:150]


def split_by_manifest(pdf_path: Path, manifest: dict, out_dir: Path, offset: int = 0):
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for item in manifest["articles"]:
        start_idx = item["start_page"] - 1 + offset
        end_idx = item["end_page"] - 1 + offset  # включительно в нумерации от 1

        start_idx = max(0, min(start_idx, total_pages - 1))
        end_idx = max(start_idx, min(end_idx, total_pages - 1))

        writer = PdfWriter()
        for p in range(start_idx, end_idx + 1):
            writer.add_page(reader.pages[p])

        base_name = sanitize_filename(item["filename_stem"])
        out_file = out_dir / f"{base_name}.pdf"
        with out_file.open("wb") as f:
            writer.write(f)

        records.append({
            "file": out_file.name,
            "source_pdf": pdf_path.name,
            "pdf_pages": f"{start_idx + 1}-{end_idx + 1}",
            "citation": item["citation"],
        })

    return records