# state_store.py
import hashlib
import json
from pathlib import Path
from typing import Any


class PipelineStateStore:
    """Disk-backed cache and catalog shared across pipeline modules."""

    def __init__(self, state_dir: Path):
        self.state_dir = state_dir
        self.text_cache_dir = state_dir / "text_cache"
        self.catalog_path = state_dir / "catalog.json"
        self.bib_keys_path = state_dir / "bib_keys.json"

        self.text_cache_dir.mkdir(parents=True, exist_ok=True)
        self._catalog: dict[str, dict[str, Any]] = self._load_json(self.catalog_path, default={})
        self._bib_keys: set[str] = set(self._load_json(self.bib_keys_path, default=[]))

    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def file_key(pdf_path: Path) -> str:
        st = pdf_path.stat()
        raw = f"{pdf_path.resolve()}::{st.st_size}::{st.st_mtime_ns}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def get_page_text_cached(self, doc_key: str, page_idx: int) -> str | None:
        cache_file = self.text_cache_dir / f"{doc_key}.json"
        if not cache_file.exists():
            return None
        pages = json.loads(cache_file.read_text(encoding="utf-8"))
        return pages.get(str(page_idx))

    def set_page_text_cached(self, doc_key: str, page_idx: int, text: str) -> None:
        cache_file = self.text_cache_dir / f"{doc_key}.json"
        pages: dict[str, str] = {}
        if cache_file.exists():
            pages = json.loads(cache_file.read_text(encoding="utf-8"))
        pages[str(page_idx)] = text
        cache_file.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    def get_doc_record(self, doc_key: str, pdf_path: Path, num_pages: int) -> dict[str, Any]:
        rec = self._catalog.setdefault(
            doc_key,
            {
                "doc_key": doc_key,
                "source_pdf": pdf_path.name,
                "source_path": str(pdf_path.resolve()),
                "num_pages": num_pages,
                "status": "new",
            },
        )
        rec["source_pdf"] = pdf_path.name
        rec["num_pages"] = num_pages
        return rec

    def update_doc_record(self, doc_key: str, patch: dict[str, Any]) -> None:
        if doc_key in self._catalog:
            self._catalog[doc_key].update(patch)
            self._save_json(self.catalog_path, self._catalog)

    def all_docs(self) -> list[dict[str, Any]]:
        return list(self._catalog.values())

    @property
    def used_bib_keys(self) -> set[str]:
        return self._bib_keys

    def save_bib_keys(self) -> None:
        self._save_json(self.bib_keys_path, sorted(self._bib_keys))