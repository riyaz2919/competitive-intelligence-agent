from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "google_genai"
    llm_model: str = "gemini-3.1-flash-lite"
    llm_temperature: float = 0.0
    llm_timeout_seconds: int = 45
    llm_max_retries: int = 1
    max_llm_concurrency: int = 3
    llm_requests_per_minute: float = Field(default=10.0, gt=0)
    enable_reasoning_loop: bool = True
    max_research_rounds: int = Field(default=2, ge=0, le=5)

    max_competitors: int = Field(default=4, ge=1, le=8)
    reddit_results_per_company: int = Field(default=15, ge=1, le=100)
    hackernews_results_per_company: int = Field(default=8, ge=1, le=100)
    web_results_per_company: int = Field(default=12, ge=1, le=20)
    web_results_per_reasoning_action: int = Field(default=5, ge=1, le=10)
    max_web_results_per_domain: int = Field(default=3, ge=1, le=5)
    http_timeout_seconds: int = 20
    source_retries: int = Field(default=2, ge=1, le=5)
    search_url_template: str = "https://www.bing.com/search?q={query}"
    reddit_user_agent: str = "market-gap-agent/0.1 (assignment research; contact: local-user)"
    community_user_agent: str = "market-gap-agent/0.1 (assignment research)"

    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")

    def apply_mode(self, mode: str) -> None:
        if mode == "standard":
            return
        if mode != "fast":
            raise ValueError(f"Unsupported run mode: {mode}")
        self.max_research_rounds = 1
        self.reddit_results_per_company = 8
        self.hackernews_results_per_company = 4
        self.web_results_per_company = 5
        self.web_results_per_reasoning_action = 3
        self.max_web_results_per_domain = 2
        self.http_timeout_seconds = 15
        self.llm_timeout_seconds = 30
        self.llm_max_retries = 0
