from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime

import httpx

from ..config import Settings
from ..models import CompanyProfile, SourceDocument, SourceFailure
from ..text import text_hash
from .base import SourceResult


class RedditSource:
    platform = "reddit"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self.client = client

    async def collect(
        self, company: CompanyProfile, query: str | None = None
    ) -> SourceResult:
        query = query or f'"{company.name}" {company.product_category}'
        params = {
            "q": query,
            "limit": self.settings.reddit_results_per_company,
            "sort": "relevance",
            "raw_json": 1,
        }
        owned_client = self.client is None
        client = self.client or httpx.AsyncClient(
            timeout=self.settings.http_timeout_seconds,
            headers={"User-Agent": self.settings.reddit_user_agent},
            follow_redirects=True,
        )
        try:
            for attempt in range(1, self.settings.source_retries + 1):
                try:
                    response = await client.get("https://www.reddit.com/search.json", params=params)
                    if response.status_code == 429:
                        if attempt < self.settings.source_retries:
                            await asyncio.sleep(min(2**attempt, 4))
                            continue
                        return SourceResult(
                            failures=[
                                self._failure(
                                    company, query, "rate limited", attempt, "rate_limited"
                                )
                            ]
                        )
                    if response.status_code in {401, 403}:
                        return SourceResult(
                            failures=[
                                self._failure(
                                    company,
                                    query,
                                    f"HTTP {response.status_code}",
                                    attempt,
                                    "blocked",
                                )
                            ]
                        )
                    response.raise_for_status()
                    documents = self._parse(company, query, response.json())
                    if not documents:
                        return SourceResult(
                            failures=[
                                self._failure(company, query, "no matching posts", attempt, "empty")
                            ]
                        )
                    return SourceResult(documents=documents)
                except (httpx.HTTPError, ValueError) as exc:
                    if attempt == self.settings.source_retries:
                        return SourceResult(
                            failures=[
                                self._failure(
                                    company, query, type(exc).__name__, attempt, "unreachable"
                                )
                            ]
                        )
                    await asyncio.sleep(min(2**attempt, 4))
        finally:
            if owned_client:
                await client.aclose()
        return SourceResult()

    @staticmethod
    def _failure(
        company: CompanyProfile, query: str, reason: str, attempts: int, status: str
    ) -> SourceFailure:
        return SourceFailure(
            company=company.name,
            platform="reddit",
            query_or_url=query,
            reason=reason,
            attempts=attempts,
            status=status,
        )

    @staticmethod
    def _parse(company: CompanyProfile, query: str, payload: dict) -> list[SourceDocument]:
        documents: list[SourceDocument] = []
        children = payload.get("data", {}).get("children", [])
        for child in children:
            data = child.get("data", {})
            external_id = data.get("name") or data.get("id")
            title = str(data.get("title") or "").strip()
            body = str(data.get("selftext") or "").strip()
            text = "\n\n".join(value for value in (title, body) if value)
            permalink = data.get("permalink")
            if not text or not permalink or not external_id:
                continue
            url = f"https://www.reddit.com{permalink}"
            created = data.get("created_utc")
            documents.append(
                SourceDocument(
                    document_id=f"reddit_{hashlib.sha1(str(external_id).encode()).hexdigest()[:16]}",
                    company=company.name,
                    platform="reddit",
                    source_type="community_post",
                    url=url,
                    title=title or None,
                    text=text,
                    published_at=datetime.fromtimestamp(created, UTC) if created else None,
                    retrieved_at=datetime.now(UTC),
                    external_id=str(external_id),
                    content_hash=text_hash(text),
                    query=query,
                )
            )
        return documents
