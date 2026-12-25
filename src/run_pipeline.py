#!/usr/bin/env python3
"""Runner for pdf2blocks_pipeline.py: edit the settings below, then run  python run_pipeline.py
(in Colab/Jupyter: %run run_pipeline.py). Only the settings you want to change are needed;
everything else comes from DEFAULTS in pdf2blocks_pipeline.py."""
from pdf2blocks_pipeline import run

CONFIG = {
    # --- what to process ---------------------------------------------------------
    "input": ["/home/sf/Thesis/RAG_stages/ocr/pdf/test"],            # PDF files and/or folders (searched recursively)
    "output_dir": "/home/sf/Thesis/RAG_stages/ocr/results/pipeline_out", # (no ~/ !) one sub-folder per document: <name>-<hash>/
    "pages": None,                  # None = all pages; or e.g. [1, 2, 24, 30] for an experiment

    # --- which stages to run (any subset, in this order) -------------------------
    "stages": ["profile", "layout", "ocr", "structure"],
    "reuse_existing": True,         # skip pages whose result files already exist (resume)

    # --- rendering ---------------------------------------------------------------
    "render_dpi": "auto",           # "auto" = native scan dpi limited to [min_dpi, max_dpi]; or e.g. 300
    "min_dpi": 200,
    "max_dpi": 300,

    # --- layout detector ---------------------------------------------------------
    "detector_threshold": 0.3,      # lower: more regions found (duplicates are cleaned afterwards)
    "detector_blur": 0.0,           # try 1.0 for 1-bit scans with jagged letters
    "coverage_check": True,         # own ink geometry controls the detector (recommended)

    # --- OCR ---------------------------------------------------------------------
    "ocr_lang": "rus+eng",          # "rus" if adding English makes Russian worse on your pages
    "tessdata": "/run/host/usr/share/tesseract-ocr/5/tessdata", # None = auto-detect; or "/usr/share/tesseract-ocr/5/tessdata"
    "ocr_scale": "auto",            # enlarge crops before OCR so small print and superscripts are read:
                                    # "auto" (by print size), a number such as 1.5, or 1 = off

    # --- quality control ---------------------------------------------------------
    "low_conf_threshold": 70,       # blocks with lower mean OCR confidence get a "low_ocr_conf" flag

    # --- delete intermediate files after a successful run ------------------------
    "cleanup": {
        "page_images": False,       # pages/*.png  (needed to check OCR results visually)
        "layout_json": False,       # layout/*.json
        "ocr_json": False,          # ocr/*.json   (line-level data; blocks.json keeps only blocks)
        "textlayer": False,         # *.textlayer.json (embedded PDF text, control only)
    },
}

if __name__ == "__main__":
    run(CONFIG)
