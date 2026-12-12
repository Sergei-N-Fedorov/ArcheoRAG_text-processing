# Initial version is by Gemini

import os
from pathlib import Path
from pypdf import PdfReader

from classify import SPLITTING_DOC_TYPES, classify_document_type
from llm_backend import OpenAIChatBackend, VLLMChatBackend
from state_store import PipelineStateStore
from toc_extractor import extract_toc_and_metadata, resolve_offset_for_pdf
from whole_doc import process_whole_document
from splitter import split_pdf_from_record, write_final_indexes


def build_backend():
    backend_type = os.getenv("LLM_BACKEND", "vllm")
    model_name = os.getenv("LLM_MODEL", "Qwen/Qwen3.8-27B")
    if backend_type == "openai":
        return OpenAIChatBackend(
            model_name=model_name,
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"),
            api_key=os.getenv("LLM_API_KEY", "local"),
        )
    return VLLMChatBackend(
        model_name=model_name,
        tensor_parallel_size=int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1")),
        gpu_memory_utilization=float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.85")),
    )


def main() -> None:
    input_dir = Path(os.getenv("PDF_INPUT_DIR", "/scratch/project_2020854/raw_pdfs"))
    out_dir = Path(os.getenv("PDF_OUT_DIR", "/scratch/project_2020854/processed_pdfs"))
    state_dir = Path(os.getenv("PDF_STATE_DIR", "./.pipeline_state"))

    store = PipelineStateStore(state_dir)
    backend = build_backend()
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(input_dir.glob("*.pdf"))
    print("Input files:", len(pdf_files))

    # Step 1: Classify all documents first
    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        doc_key = store.file_key(pdf_path)
        rec = store.get_doc_record(doc_key, pdf_path, len(reader.pages))
        if not rec.get("doc_type"):
            cls_info = classify_document_type(backend, pdf_path, reader, store, doc_key)
            store.update_doc_record(doc_key, {**cls_info, "status": "classified"})
    print("Step 1 finished")
    
    # Step 2: Extract manifests (splitting types) or metadata (whole types)
    for rec in store.all_docs():
        pdf_path = Path(rec["source_path"])
        if not pdf_path.exists():
            continue
        reader = PdfReader(str(pdf_path))
        doc_key = rec["doc_key"]
        doc_type = rec.get("doc_type")

        if doc_type in SPLITTING_DOC_TYPES and not rec.get("manifest"):
            offset, first_info, offset_source = resolve_offset_for_pdf(pdf_path, backend, reader, store, doc_key)
            manifest = extract_toc_and_metadata(backend, pdf_path, reader, store, doc_key)
            store.update_doc_record(
                doc_key,
                {
                    "offset": offset,
                    "offset_source": offset_source,
                    "first_article_info": first_info,
                    "manifest": manifest,
                    "status": "manifest_ready",
                },
            )
        elif doc_type not in SPLITTING_DOC_TYPES and not rec.get("whole_metadata"):
            whole_rec = process_whole_document(
                pdf_path=pdf_path,
                reader=reader,
                doc_type=doc_type,
                classification_info=rec,
                backend=backend,
                store=store,
                doc_key=doc_key,
                out_dir=out_dir,
            )
            store.update_doc_record(doc_key, {"whole_metadata": whole_rec, "status": "whole_done"})
    print("Step 2 finished")
    
    # Step 3: Split PDFs and write final CSV / Markdown / BibTeX indexes
    all_article_records = []
    volume_bibtex_entries = []
    for rec in store.all_docs():
        if rec.get("doc_type") in SPLITTING_DOC_TYPES and rec.get("manifest"):
            pdf_path = Path(rec["source_path"])
            art_recs, vol_bib = split_pdf_from_record(pdf_path, rec, out_dir, store)
            all_article_records.extend(art_recs)
            if vol_bib:
                volume_bibtex_entries.append(vol_bib)
        elif rec.get("whole_metadata"):
            all_article_records.append(rec["whole_metadata"])

    store.save_bib_keys()
    write_final_indexes(out_dir, all_article_records, volume_bibtex_entries)
    print(f"Pipeline finished. Output in: {out_dir}, state in: {state_dir}")


if __name__ == "__main__":
    main()