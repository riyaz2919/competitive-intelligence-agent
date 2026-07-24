from __future__ import annotations

from market_gap_agent.models import CompanyProfile
from market_gap_agent.sources.reddit import RedditSource


def test_parses_successful_public_reddit_json() -> None:
    company = CompanyProfile(name="Acme", description="A test product")
    payload = {
        "data": {
            "children": [
                {
                    "data": {
                        "name": "t3_example",
                        "title": "Acme onboarding is confusing",
                        "selftext": "The setup took our team several days.",
                        "permalink": "/r/example/comments/abc/acme_onboarding/",
                        "created_utc": 1_700_000_000,
                    }
                }
            ]
        }
    }

    documents = RedditSource._parse(company, '"Acme" software', payload)

    assert len(documents) == 1
    assert documents[0].platform == "reddit"
    assert documents[0].url.endswith("/r/example/comments/abc/acme_onboarding/")
    assert "setup took our team" in documents[0].text
