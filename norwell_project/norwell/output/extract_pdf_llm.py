from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

DEFAULT_MODEL = "gpt-5.4"
CSV_COLUMNS = ["well_name", "formation", "completion_type", "pdf_file_source"]


def list_pdf_files(pdf_dir: Path) -> List[Path]:
    """Return all PDF files under pdf_dir (recursive), sorted by path."""
    if not pdf_dir.exists():
        return []
    files = [p for p in pdf_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"]
    return sorted(files)


def read_pdf_text(pdf_path: Path) -> str:
    """Extract text from all pages in a PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except Exception as exc:
        raise RuntimeError("pypdf is not installed") from exc

    reader = PdfReader(str(pdf_path))
    page_text: List[str] = []
    for page in reader.pages:
        page_text.append(page.extract_text() or "")
    return "\n".join(page_text).strip()


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Parse JSON payload from LLM output (supports fenced code blocks)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("LLM output did not contain a JSON object")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("LLM output JSON was not an object")
    return payload


def _normalise_well_name(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    value = str(raw).strip()
    if not value:
        return None

    # Remove common prefixes such as "No." or "Well No".
    value = re.sub(r"^(well\s*)?(no\.?|number)\s*[:\-]?\s*", "", value, flags=re.IGNORECASE)

    # Keep from the canonical well-name pattern start if present (e.g. 6506/12-3).
    match = re.search(r"\d{4}\s*/", value)
    if match:
        value = value[match.start():]

    value = re.sub(r"\s+", " ", value).strip(" .,:;-")
    return value or None


def _normalise_formation(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    value = str(raw).strip()
    if not value:
        return None

    value = re.sub(r"\bformation\b\.?", "Fm", value, flags=re.IGNORECASE)
    value = re.sub(r"\bfm\b\.?", "Fm", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+", " ", value).strip(" .,:;-")

    tokens = ["Fm" if t.lower() == "fm" else t.capitalize() for t in value.split()]
    return " ".join(tokens) or None


def _normalise_completion_type(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    value = re.sub(r"\s+", " ", str(raw)).strip()
    if not value:
        return None
    return " ".join(part.capitalize() for part in value.split())


def _create_openai_client() -> Any:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("WARNING: LLM cant run (OPENAI_API_KEY is not set)")

    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError("WARNING: LLM cant run (openai package is not installed)") from exc

    return OpenAI(api_key=api_key)


def extract_fields_with_llm(
    client: Any,
    text: str,
    model: str = DEFAULT_MODEL,
) -> Dict[str, Optional[str]]:
    """Call OpenAI and return extracted fields from a PDF text body."""
    if not text.strip():
        return {
            "well_name": None,
            "formation": None,
            "completion_type": None,
        }

    system_prompt = (
        "You extract structured well metadata from petroleum PDF text. "
        "Return only one JSON object with keys: well_name, formation, completion_type. "
        "If unknown, use null. Do not include extra keys."
    )
    user_prompt = (
        "Extract these values from the text below:\n"
        "1) Well name\n"
        "2) Formation at total depth\n"
        "3) Well completion type\n\n"
        "Return strict JSON only.\n\n"
        f"TEXT:\n{text}"
    )

    try:
        response = client.responses.create(
            model=model,
            temperature=0,
            input=[
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_prompt}],
                },
            ],
        )
    except Exception as exc:
        raise RuntimeError(f"WARNING: LLM cant run ({exc})") from exc

    text_out = getattr(response, "output_text", "") or ""
    if not text_out and hasattr(response, "output"):
        chunks: List[str] = []
        for item in getattr(response, "output", []):
            for content in getattr(item, "content", []):
                if getattr(content, "type", "") == "output_text":
                    chunks.append(getattr(content, "text", ""))
        text_out = "\n".join(chunks).strip()

    payload = _extract_json_block(text_out)
    return {
        "well_name": payload.get("well_name"),
        "formation": payload.get("formation"),
        "completion_type": payload.get("completion_type"),
    }


def _clean_row(raw_row: Dict[str, Optional[str]], source_path: Path) -> Dict[str, Optional[str]]:
    return {
        "well_name": _normalise_well_name(raw_row.get("well_name")),
        "formation": _normalise_formation(raw_row.get("formation")),
        "completion_type": _normalise_completion_type(raw_row.get("completion_type")),
        "pdf_file_source": source_path.name,
    }


def write_metadata_llm(rows: List[Dict[str, Optional[str]]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} rows -> {output_csv}")


def run_pdf_llm_extraction(
    pdf_dir: Path,
    output_csv: Path,
    model: str = DEFAULT_MODEL,
    max_chars_per_pdf: int = 50000,
) -> None:
    """Read PDFs, extract metadata with LLM, and write metadata_llm.csv."""
    pdf_files = list_pdf_files(pdf_dir)
    if not pdf_files:
        print(f"WARNING: no PDF files found in {pdf_dir}")
        write_metadata_llm([], output_csv)
        return

    try:
        client = _create_openai_client()
    except RuntimeError as exc:
        print(str(exc))
        write_metadata_llm([], output_csv)
        return

    rows: List[Dict[str, Optional[str]]] = []
    for idx, pdf_path in enumerate(pdf_files, start=1):
        print(f"[{idx}/{len(pdf_files)}] Processing {pdf_path.name}")
        text = read_pdf_text(pdf_path)
        if max_chars_per_pdf > 0:
            text = text[:max_chars_per_pdf]

        try:
            extracted = extract_fields_with_llm(client=client, text=text, model=model)
        except RuntimeError as exc:
            print(str(exc))
            print("WARNING: stopping early because LLM cant run")
            break
        except Exception as exc:
            print(f"WARNING: invalid LLM output for {pdf_path.name}: {exc}")
            continue

        rows.append(_clean_row(extracted, source_path=pdf_path))

    write_metadata_llm(rows, output_csv)