from __future__ import annotations

import asyncio
import hashlib
import html
import re
from datetime import UTC, datetime

import httpx

from ..config import Settings
from ..models import CompanyProfile, SourceDocument, SourceFailure
from ..text import text_hash
from .base import SourceResult


class HackerNewsSource:
    """No-auth community evidence from the public HN Algolia search API."""

    platform = "hacker_news"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self.client = client

    async def collect(
        self, company: CompanyProfile, query: str | None = None
    ) -> SourceResult:
        query = query or company.domain or company.name
        params = {
            "query": query,
            "tags": "comment",
            "hitsPerPage": self.settings.hackernews_results_per_company,
        }
        endpoint = "https://hn.algolia.com/api/v1/search_by_date"
        owned_client = self.client is None
        client = self.client or httpx.AsyncClient(
            timeout=self.settings.http_timeout_seconds,
            headers={"User-Agent": self.settings.community_user_agent},
            follow_redirects=True,
        )
        try:
            for attempt in range(1, self.settings.source_retries + 1):
                try:
                    response = await client.get(endpoint, params=params)
                    if response.status_code == 429 and attempt < self.settings.source_retries:
                        await asyncio.sleep(min(2**attempt, 4))
                        continue
                    if response.status_code in {401, 403, 429}:
                        status = "rate_limited" if response.status_code == 429 else "blocked"
                        return SourceResult(
                            failures=[
                                self._failure(
                                    company,
                                    endpoint,
                                    f"HTTP {response.status_code}",
                                    status,
                                    attempt,
                                )
                            ]
                        )
                    response.raise_for_status()
                    documents = self._parse(company, response.json(), query=query)
                    if not documents:
                        return SourceResult(
                            failures=[
                                self._failure(
                                    company,
                                    endpoint,
                                    "no matching comments",
                                    "empty",
                                    attempt,
                                )
                            ]
                        )
                    return SourceResult(documents=documents)
                except (httpx.HTTPError, ValueError) as exc:
                    if attempt == self.settings.source_retries:
                        return SourceResult(
                            failures=[
                                self._failure(
                                    company,
                                    endpoint,
                                    type(exc).__name__,
                                    "unreachable",
                                    attempt,
                                )
                            ]
                        )
                    await asyncio.sleep(min(2**attempt, 4))
        finally:
            if owned_client:
                await client.aclose()
        return SourceResult()

    @staticmethod
    def _parse(
        company: CompanyProfile, payload: dict, query: str | None = None
    ) -> list[SourceDocument]:
        documents: list[SourceDocument] = []
        company_key = company.name.casefold()
        for hit in payload.get("hits", []):
            object_id = str(hit.get("objectID") or "").strip()
            raw_comment = str(hit.get("comment_text") or "").strip()
            comment = _plain_text(raw_comment)
            if not object_id or not comment or company_key not in comment.casefold():
                continue
            title = str(hit.get("story_title") or "Hacker News discussion").strip()
            created_at = hit.get("created_at")
            try:
                published_at = (
                    datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
                    if created_at
                    else None
                )
            except ValueError:
                published_at = None
            url = f"https://news.ycombinator.com/item?id={object_id}"
            text = f"{title}\n\n{comment}"
            documents.append(
                SourceDocument(
                    document_id=(
                        "hn_" + hashlib.sha1(object_id.encode()).hexdigest()[:16]
                    ),
                    company=company.name,
                    platform="hacker_news",
                    source_type="community_comment",
                    url=url,
                    title=title,
                    text=text,
                    published_at=published_at,
                    retrieved_at=datetime.now(UTC),
                    external_id=object_id,
                    content_hash=text_hash(text),
                    query=query or company.name,
                )
            )
        return documents

    @staticmethod
    def _failure(
        company: CompanyProfile,
        endpoint: str,
        reason: str,
        status: str,
        attempts: int = 1,
    ) -> SourceFailure:
        return SourceFailure(
            company=company.name,
            platform="hacker_news",
            query_or_url=endpoint,
            reason=reason,
            attempts=attempts,
            status=status,
        )


def _plain_text(value: str) -> str:
    with_breaks = re.sub(r"<(?:p|br)\s*/?>", "\n", value, flags=re.IGNORECASE)
    without_tags = re.sub(r"<[^>]+>", "", with_breaks)
    return " ".join(html.unescape(without_tags).split())
