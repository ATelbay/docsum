"""Проверка с реальной моделью по подписке. По умолчанию выключена (маркер llm):
    pytest -m llm
Нужны установленные и авторизованные claude и/или codex CLI."""
import shutil

import pytest

from docsum import config, pipeline
from docsum.llm_client import make_client
from conftest import FIX

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("name,binary", [("claude-haiku", "claude"), ("gpt", "codex")])
def test_real_model_summary_passes_validator(name, binary):
    if not shutil.which(binary):
        pytest.skip(f"{binary} не установлен")
    out = pipeline.run(FIX / "sample_contract.txt", make_client(name, config.load()))
    assert out.status == "ok", out.errors
    assert any("1 250 000" in a["value"] for a in out.result["fields"]["amounts"])
