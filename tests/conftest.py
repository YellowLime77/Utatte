import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    """Isolated data directory for store / training / API tests."""
    monkeypatch.setenv("UTATTE_DATA", str(tmp_path / "data"))
    return tmp_path / "data"
