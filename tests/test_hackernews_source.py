from __future__ import annotations

from market_gap_agent.models import CompanyProfile
from market_gap_agent.sources.hackernews import HackerNewsSource


def test_parses_matching_hacker_news_comment_and_strips_html() -> None:
    company = CompanyProfile(name="Acme", description="A test product")
    payload = {
        "hits": [
            {
                "objectID": "123",
                "story_title": "Project tools",
                "comment_text": "Acme is fast.<p>But setup is difficult.",
                "created_at": "2026-01-02T03:04:05Z",
            },
            {
                "objectID": "456",
                "story_title": "Unrelated",
                "comment_text": "Another product is useful.",
            },
        ]
    }

    documents = HackerNewsSource._parse(company, payload)

    assert len(documents) == 1
    assert documents[0].platform == "hacker_news"
    assert documents[0].url == "https://news.ycombinator.com/item?id=123"
    assert "Acme is fast. But setup is difficult." in documents[0].text
