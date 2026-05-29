from pathlib import Path

import pandas as pd

from norwell.output.extract_pdf_llm import (
    _clean_row,
    _extract_json_block,
    _normalise_formation,
    _normalise_well_name,
    write_metadata_llm,
)


class TestNormaliseWellName:
    def test_removes_no_prefix(self):
        assert _normalise_well_name("No. 6506/12-3") == "6506/12-3"

    def test_keeps_from_4digit_slash_pattern(self):
        assert _normalise_well_name("Well name: 6407/8-4 A") == "6407/8-4 A"


class TestNormaliseFormation:
    def test_normalises_formation_word(self):
        assert _normalise_formation("Nisse Formation") == "Nisse Fm"

    def test_normalises_fm_dot(self):
        assert _normalise_formation("nisse fm.") == "Nisse Fm"


class TestExtractJsonBlock:
    def test_parses_fenced_json(self):
        text = """```json
{"well_name": "6506/12-3", "formation": "Nisse Formation", "completion_type": "horizontal"}
```"""
        payload = _extract_json_block(text)
        assert payload["well_name"] == "6506/12-3"
        assert payload["formation"] == "Nisse Formation"


class TestWriteMetadataLLM:
    def test_writes_expected_columns(self, tmp_path):
        output = tmp_path / "metadata_llm.csv"
        rows = [
            _clean_row(
                {
                    "well_name": "No. 6506/12-3",
                    "formation": "Nisse Formation",
                    "completion_type": "horizontal producer",
                },
                source_path=Path("/tmp/example.pdf"),
            )
        ]

        write_metadata_llm(rows, output)
        df = pd.read_csv(output)

        assert list(df.columns) == [
            "well_name",
            "formation",
            "completion_type",
            "pdf_file_source",
        ]
        assert df.iloc[0]["well_name"] == "6506/12-3"
        assert df.iloc[0]["formation"] == "Nisse Fm"
        assert df.iloc[0]["pdf_file_source"] == "example.pdf"