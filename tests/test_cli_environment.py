import os
from pathlib import Path

from market_gap_agent.cli import load_local_environment


def test_load_local_environment_exposes_provider_key(
    tmp_path: Path, monkeypatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("GOOGLE_API_KEY=file-test-value\n", encoding="utf-8")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    load_local_environment(env_path)

    assert os.environ["GOOGLE_API_KEY"] == "file-test-value"


def test_load_local_environment_does_not_override_process_key(
    tmp_path: Path, monkeypatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("GOOGLE_API_KEY=file-test-value\n", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_API_KEY", "process-test-value")

    load_local_environment(env_path)

    assert os.environ["GOOGLE_API_KEY"] == "process-test-value"
