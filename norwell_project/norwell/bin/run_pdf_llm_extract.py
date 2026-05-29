#!/usr/bin/env python3
"""
Extract metadata from raw metadata PDFs using OpenAI and write metadata_llm.csv.

OpenAI API key:

    export OPENAI_API_KEY="your_api_key_here"

Usage:

    python -m norwell.bin.run_pdf_llm_extract
    python -m norwell.bin.run_pdf_llm_extract --model gpt-5.4
"""

import argparse
from pathlib import Path

from norwell.output.extract_pdf_llm import DEFAULT_MODEL, run_pdf_llm_extraction

_PROJECT_DIR = Path(__file__).resolve().parents[2]
_PLAYGROUND_DIR = _PROJECT_DIR.parent

DEFAULT_PDF_DIR = _PLAYGROUND_DIR / "norwell_data" / "raw" / "metadata" / "pdf"
DEFAULT_OUTPUT_CSV = _PLAYGROUND_DIR / "norwell_data" / "processed" / "metadata_llm.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract well metadata from PDFs with an LLM and write metadata_llm.csv."
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=DEFAULT_PDF_DIR,
        help=f"Directory containing PDF files (default: {DEFAULT_PDF_DIR})",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_CSV})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"OpenAI model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--max-chars-per-pdf",
        type=int,
        default=50000,
        help="Maximum characters sent to the model per PDF (default: 50000)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pdf_llm_extraction(
        pdf_dir=args.pdf_dir,
        output_csv=args.output_csv,
        model=args.model,
        max_chars_per_pdf=args.max_chars_per_pdf,
    )


if __name__ == "__main__":
    main()