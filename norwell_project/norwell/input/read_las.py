from pathlib import Path

import lasio


def read_las(path: Path) -> lasio.LASFile:
    """
    Load a LAS file from disk and return a lasio.LASFile object.
    """
    return lasio.read(str(path))
