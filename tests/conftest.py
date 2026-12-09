import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("DOCSUM_NO_APP", "1")          # не создавать приложение с папкой data/ при импорте
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docsum import config  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
DOCS = ROOT / "evaluation" / "docs"


def pytest_collection_modifyitems(items):
    for it in items:
        if "test_srm1_regression" in it.nodeid:
            it.add_marker(pytest.mark.regression)


@pytest.fixture
def cfg():
    return config.load()


@pytest.fixture
def sample():
    return FIX / "sample_contract.txt"


@pytest.fixture
def no_sleep():
    return lambda s: None


@pytest.fixture
def make_api(tmp_path, cfg):
    from fastapi.testclient import TestClient
    from docsum.api import create_app

    def _make(**overrides):
        c = config.load()
        for path, value in overrides.items():
            d = c
            keys = path.split(".")
            for k in keys[:-1]:
                d = d[k]
            d[keys[-1]] = value
        app = create_app(cfg=c, data_dir=tmp_path / "data", sync=True)
        return TestClient(app), app
    return _make


def auth(token):
    return {"Authorization": f"Bearer {token}"}
