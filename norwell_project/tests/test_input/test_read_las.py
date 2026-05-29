from pathlib import Path

import lasio
import pytest

from norwell.input.read_las import read_las

FIXTURE = Path(__file__).parent.parent / "fixtures" / "sample_las.las"


class TestReadLas:
    def test_returns_lasfile_object(self):
        result = read_las(FIXTURE)
        assert isinstance(result, lasio.LASFile)

    def test_raises_on_missing_file(self):
        with pytest.raises(Exception):
            read_las(Path("/nonexistent/path/file.las"))
