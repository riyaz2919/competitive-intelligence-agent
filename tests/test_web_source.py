from __future__ import annotations

import base64
import os
import sys
from types import ModuleType, SimpleNamespace

from market_gap_agent.config import Settings
from market_gap_agent.models import CompanyProfile
from market_gap_agent.sources.crawl4ai_source import (
    Crawl4AIWebSource,
    _DuckDuckGoResultParser,
)


def test_unwraps_bing_result_redirect() -> None:
    target = "https://www.atlassian.com/software/jira"
    encoded = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    redirect = f"https://www.bing.com/ck/a?u=a1{encoded}&ver=2"

    assert Crawl4AIWebSource._unwrap_search_url(redirect) == target


def test_selects_decoded_bing_company_link() -> None:
    target = "https://www.atlassian.com/software/jira"
    encoded = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")

    class Result:
        links = {
            "external": [],
            "internal": [
                {
                    "href": f"https://www.bing.com/ck/a?u=a1{encoded}",
                    "text": "Jira official product page",
                }
            ],
        }

    assert Crawl4AIWebSource._external_links(Result(), "Jira") == [target]


def test_allows_public_review_pages_from_bing_results() -> None:
    class Result:
        links = {
            "external": [
                {"href": "https://www.g2.com/products/jira/reviews", "text": "Jira reviews"},
                {
                    "href": "https://www.capterra.com/p/jira/reviews/",
                    "text": "Jira reviews",
                },
            ],
            "internal": [],
        }

    assert Crawl4AIWebSource._external_links(Result(), "Jira") == [
        "https://www.g2.com/products/jira/reviews",
        "https://www.capterra.com/p/jira/reviews/",
    ]


def test_excludes_reddit_linkedin_and_search_loops() -> None:
    class Result:
        links = {
            "external": [
                {"href": "https://www.reddit.com/r/jira", "text": "Jira"},
                {"href": "https://linkedin.com/company/jira", "text": "Jira"},
                {"href": "https://bing.com/search?q=jira", "text": "Jira"},
            ],
            "internal": [],
        }

    assert Crawl4AIWebSource._external_links(Result(), "Jira") == []


def test_excludes_generic_name_match_without_research_relevance() -> None:
    class Result:
        links = {
            "external": [
                {
                    "href": "https://example.com/linear-algebra",
                    "text": "Introduction to linear algebra",
                }
            ],
            "internal": [],
        }

    assert Crawl4AIWebSource._external_links(Result(), "Linear") == []


def test_unwraps_protocol_relative_duckduckgo_result() -> None:
    target = "https://example.com/linear-alternatives"
    wrapped = (
        "//duckduckgo.com/l/?uddg="
        "https%3A%2F%2Fexample.com%2Flinear-alternatives"
    )

    assert Crawl4AIWebSource._select_links(
        [{"href": wrapped, "title": "Best Linear alternatives"}], "Linear"
    ) == [target]


def test_parses_duckduckgo_html_result_anchors() -> None:
    parser = _DuckDuckGoResultParser()
    parser.feed(
        '<a class="result__a" href="//duckduckgo.com/l/?uddg='
        'https%3A%2F%2Fexample.com%2Flinear-alternatives">'
        "Best Linear alternatives</a>"
    )

    assert parser.results == [
        {
            "href": (
                "//duckduckgo.com/l/?uddg="
                "https%3A%2F%2Fexample.com%2Flinear-alternatives"
            ),
            "title": "Best Linear alternatives",
        }
    ]


async def test_collect_uses_playwright_default_browser_location(
    tmp_path, monkeypatch
) -> None:
    class FakeCrawler:
        def __init__(self, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback) -> None:
            pass

        async def arun(self, url: str, config):
            return SimpleNamespace(
                success=False,
                markdown="",
                error_message="synthetic empty page",
                url=url,
            )

    fake_crawl4ai = ModuleType("crawl4ai")
    fake_crawl4ai.AsyncWebCrawler = FakeCrawler
    fake_crawl4ai.BrowserConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    fake_crawl4ai.CacheMode = SimpleNamespace(ENABLED="enabled")
    fake_crawl4ai.CrawlerRunConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "crawl4ai", fake_crawl4ai)
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    monkeypatch.delenv("CRAWL4_AI_BASE_DIRECTORY", raising=False)
    source = Crawl4AIWebSource(Settings(_env_file=None, data_dir=tmp_path))
    company = CompanyProfile(
        name="Example",
        url="https://example.com",
        description="Example product",
    )

    await source.collect(company)

    assert "PLAYWRIGHT_BROWSERS_PATH" not in os.environ
    assert os.environ["CRAWL4_AI_BASE_DIRECTORY"] == str(tmp_path / "crawl4ai")
