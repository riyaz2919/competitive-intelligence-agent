from __future__ import annotations

import base64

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
