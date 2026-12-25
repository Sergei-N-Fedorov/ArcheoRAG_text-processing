#!/usr/bin/env python3
"""Runner for blocks2md.py: set the options below and run  `python run_converter.py`
Every *.blocks.json found under the input folders (all sub-folders) is converted;
by default the Markdown files are written next to the json files."""
from blocks2md import convert_many

CONFIG = {
    "inputs": ["/home/sf/Thesis/RAG_stages/ocr/results/pipeline_out"],  # folders (searched recursively) and/or single *.blocks.json files
    "outdir": None,                    # None = next to each json; or one common folder
    "modes": ("doc", "pages"),         # "doc" -> <name>.md, "pages" -> <name>.pages.md
    "naming": "doc_id",                # "doc_id" (unique) or "source" (original PDF name)
    "front": False,                    # True = YAML header with document information
    "footnotes": "md",            # "details" (<details> blocks) or "md" ([^1] footnotes)
    "levels": "auto",                  # heading level source: "auto", "formatting", "numbering" or "outline"
    "explain": False,                  # True = also write <name>.merge.log with every merge decision
}

if __name__ == "__main__":
    c = CONFIG
    convert_many(c["inputs"], outdir=c["outdir"], modes=c["modes"], naming=c["naming"],
                 front=c["front"], footnotes=c["footnotes"], levels=c["levels"],
                 explain=c["explain"])
