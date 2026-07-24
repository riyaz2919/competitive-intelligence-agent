from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from pydantic import ValidationError
from dotenv import load_dotenv

from .config import Settings
from .graph import run_agent
from .models import AgentInput


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evidence-grounded competitive intelligence agent")
    parser.add_argument("--input", type=Path, required=True, help="Path to an input JSON file")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=("fast", "standard"),
        default="standard",
        help="fast reduces bounded research depth; standard is submission quality",
    )
    return parser.parse_args()


def load_local_environment(env_path: Path = Path(".env")) -> None:
    """Load local credentials without overriding explicit process environment variables."""
    load_dotenv(dotenv_path=env_path, override=False)


async def async_main() -> int:
    load_local_environment()
    args = parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        agent_input = AgentInput.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"Invalid input: {exc}")
        return 2

    settings = Settings()
    settings.apply_mode(args.mode)
    if args.output_dir:
        settings.output_dir = args.output_dir
    try:
        result = await run_agent(agent_input, settings)
    except Exception as exc:
        print(f"Run failed safely: {type(exc).__name__}: {exc}")
        return 1
    print(f"Run {result.run_id} completed")
    print(f"Mode: {args.mode}")
    print(settings.output_dir / "competitive_brief.md")
    print(settings.output_dir / "evidence.json")
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(async_main()))


if __name__ == "__main__":
    main()
