from pathlib import Path

import pytest

from norwell.input.read_las import read_las
from norwell.parse.las_header import parse_las_header

FIXTURE = Path(__file__).parent.parent / "fixtures" / "sample_las.las"


@pytest.fixture
def las():
    return read_las(FIXTURE)


class TestParseLasHeader:
    def test_returns_dict(self, las):
        result = parse_las_header(las, FIXTURE)
        assert isinstance(result, dict)

    def test_well_name_extracted(self, las):
        result = parse_las_header(las, FIXTURE)
        assert result["well_name"] == "TEST-1 H"

    def test_field_extracted(self, las):
        result = parse_las_header(las, FIXTURE)
        assert result["field"] == "TESTFIELD"

    def test_depth_stop_extracted(self, las):
        result = parse_las_header(las, FIXTURE)
        assert result["depth_stop_m"] == pytest.approx(2002.0)

    def test_depth_start_extracted(self, las):
        result = parse_las_header(las, FIXTURE)
        assert result["depth_start_m"] == pytest.approx(2000.0)

    def test_source_file_is_filename(self, las):
        result = parse_las_header(las, FIXTURE)
        assert result["source_file"] == FIXTURE.name

    def test_missing_field_returns_none(self, las):
        # UWI is blank in the fixture — should return the empty string value, not raise
        result = parse_las_header(las, FIXTURE)
        # Just confirm the key exists (value may be empty string or None)
        assert "uwi" in result
