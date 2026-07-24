from __future__ import annotations

import asyncio
import base64
import hashlib
import os
from collections import Counter
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, unquote, urlsplit

import httpx

from ..config import Settings
from ..models import CompanyProfile, SourceDocument, SourceFailure
from ..text import text_hash
from .base import SourceResult


class Crawl4AIWebSource:
    platform = "web"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.semaphore = asyncio.Semaphore(2)

    async def collect(
        self, company: CompanyProfile, query: str | None = None
    ) -> SourceResult:
        os.environ.setdefault("CRAWL4_AI_BASE_DIRECTORY", str(self.settings.data_dir / "crawl4ai"))
        os.environ.setdefault(
            "PLAYWRIGHT_BROWSERS_PATH", str(self.settings.data_dir / "ms-playwright")
        )
        direct_urls: list[str] = []
        if company.url and query is None:
            direct_urls.append(company.url)
        search_name = company.name.removesuffix(".com")
        queries = (
            [query]
            if query
            else [
                f'"{search_name}" features pricing official',
                f'"{search_name}" reviews alternatives',
                f'"{search_name}" customer feedback complaints',
            ]
        )
        search_urls = [
            self.settings.search_url_template.format(query=quote_plus(q)) for q in queries
        ]
        urls = [*direct_urls, *search_urls]
        documents: list[SourceDocument] = []
        failures: list[SourceFailure] = []
        fallback_links: list[str] = []
        if query:
            try:
                fallback_links = await self._duckduckgo_result_links(
                    company.name, query
                )
            except httpx.HTTPError:
                pass
        try:
            from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
        except ImportError:
            return SourceResult(
                failures=[
                    SourceFailure(
                        company=company.name,
                        platform="web",
                        query_or_url=urls[0],
                        reason="crawl4ai is not installed",
                        attempts=1,
                        status="unreachable",
                    )
                ]
            )

        browser_config = BrowserConfig(
            browser_type="chromium",
            headless=True,
            text_mode=True,
            light_mode=True,
        )
        run_config = CrawlerRunConfig(
            cache_mode=CacheMode.ENABLED,
            wait_until="domcontentloaded",
            page_timeout=self.settings.http_timeout_seconds * 1000,
            word_count_threshold=30,
        )
        try:
            async with self.semaphore:
                async with AsyncWebCrawler(config=browser_config) as crawler:
                    discovered_urls: list[str] = list(fallback_links)
                    for url in urls:
                        try:
                            result = await crawler.arun(url=url, config=run_config)
                            markdown = self._markdown(result)
                            blocked_reason = self._blocked_reason(markdown)
                            if blocked_reason:
                                failures.append(
                                    self._failure(company, url, blocked_reason, "blocked")
                                )
                                continue
                            if not getattr(result, "success", False) or not markdown.strip():
                                failures.append(
                                    self._failure(
                                        company,
                                        url,
                                        getattr(result, "error_message", "empty page"),
                                        "empty",
                                    )
                                )
                                continue
                            final_url = str(getattr(result, "url", url))
                            documents.append(self._document(company, final_url, markdown, url))
                            if url in search_urls:
                                discovered_urls.extend(self._external_links(result, company.name))
                        except Exception as exc:  # third-party browser errors vary by version
                            failures.append(
                                self._failure(company, url, type(exc).__name__, "unreachable")
                            )
                    followed = 0
                    domain_counts: Counter[str] = Counter()
                    follow_limit = (
                        self.settings.web_results_per_reasoning_action
                        if query
                        else self.settings.web_results_per_company
                    )
                    for url in dict.fromkeys(discovered_urls):
                        if followed >= follow_limit:
                            break
                        host = urlsplit(url).netloc.casefold().removeprefix("www.")
                        if domain_counts[host] >= self.settings.max_web_results_per_domain:
                            continue
                        try:
                            result = await crawler.arun(url=url, config=run_config)
                            markdown = self._markdown(result)
                            blocked_reason = self._blocked_reason(markdown)
                            if blocked_reason:
                                failures.append(
                                    self._failure(company, url, blocked_reason, "blocked")
                                )
                                continue
                            if not getattr(result, "success", False) or not markdown.strip():
                                failures.append(
                                    self._failure(
                                        company,
                                        url,
                                        getattr(result, "error_message", "empty page"),
                                        "empty",
                                    )
                                )
                                continue
                            final_url = str(getattr(result, "url", url))
                            documents.append(self._document(company, final_url, markdown, url))
                            followed += 1
                            domain_counts[host] += 1
                        except Exception as exc:
                            failures.append(
                                self._failure(company, url, type(exc).__name__, "unreachable")
                            )
        except Exception as exc:
            failures.append(
                self._failure(
                    company, urls[0], f"browser startup: {type(exc).__name__}", "unreachable"
                )
            )
        return SourceResult(documents=documents, failures=failures)

    @staticmethod
    def _markdown(result: object) -> str:
        value = getattr(result, "markdown", "")
        if isinstance(value, str):
            return value
        return str(getattr(value, "raw_markdown", "") or getattr(value, "fit_markdown", ""))

    @staticmethod
    def _document(company: CompanyProfile, url: str, text: str, query_url: str) -> SourceDocument:
        digest = hashlib.sha1(url.encode()).hexdigest()[:16]
        return SourceDocument(
            document_id=f"web_{digest}",
            company=company.name,
            platform=urlsplit(url).netloc or "web",
            source_type="web_page",
            url=url,
            title=None,
            text=text,
            retrieved_at=datetime.now(UTC),
            content_hash=text_hash(text),
            query=query_url,
        )

    @staticmethod
    def _external_links(result: object, company_name: str) -> list[str]:
        links = getattr(result, "links", {}) or {}
        # DuckDuckGo wraps outbound URLs in same-domain redirect links, so Crawl4AI
        # classifies them as internal. Inspect both groups and unwrap `uddg` below.
        candidates = (
            [*links.get("external", []), *links.get("internal", [])]
            if isinstance(links, dict)
            else []
        )
        return Crawl4AIWebSource._select_links(candidates, company_name)

    @staticmethod
    def _select_links(candidates: list[object], company_name: str) -> list[str]:
        company_tokens = {
            token for token in company_name.casefold().replace(".com", "").split() if len(token) > 2
        }
        excluded = {
            "duckduckgo.com",
            "google.com",
            "bing.com",
            "reddit.com",
            "linkedin.com",
        }
        selected: list[tuple[int, str]] = []
        for item in candidates:
            if isinstance(item, str):
                href, label = item, item
            else:
                href = str(item.get("href") or item.get("url") or "")
                label = " ".join(
                    str(item.get(key) or "") for key in ("text", "title", "description")
                )
            if href.startswith("//"):
                href = f"https:{href}"
            if not href.startswith(("http://", "https://")):
                continue
            href = Crawl4AIWebSource._unwrap_search_url(href)
            parts = urlsplit(href)
            host = parts.netloc.casefold().removeprefix("www.")
            if any(host == domain or host.endswith(f".{domain}") for domain in excluded):
                continue
            path = parts.path.casefold().rstrip("/")
            if host.endswith("app.link") or any(
                marker in path for marker in ("/login", "/download", "/sign-in", "/signin")
            ):
                continue
            haystack = f"{href} {label}".casefold()
            if company_tokens and not any(token in haystack for token in company_tokens):
                continue
            priority_terms = (
                "review",
                "pricing",
                "feature",
                "alternative",
                "comparison",
                "changelog",
                "news",
                "official",
                "product",
            )
            score = sum(2 for term in priority_terms if term in haystack)
            if company_tokens and any(token in host for token in company_tokens):
                score += 5
            if host.endswith(("g2.com", "capterra.com")):
                score += 3
            if score == 0:
                continue
            selected.append((score, href))
        return [href for _, href in sorted(selected, key=lambda item: item[0], reverse=True)]

    @staticmethod
    def _unwrap_search_url(href: str) -> str:
        parts = urlsplit(href)
        host = parts.netloc.casefold().removeprefix("www.")
        query = parse_qs(parts.query)
        if host.endswith("duckduckgo.com"):
            target = query.get("uddg", [""])[0]
            return unquote(target) if target else href
        if host.endswith("bing.com") and parts.path == "/ck/a":
            encoded = query.get("u", [""])[0]
            if encoded.startswith("a1"):
                payload = encoded[2:]
                try:
                    padding = "=" * (-len(payload) % 4)
                    target = base64.urlsafe_b64decode(payload + padding).decode("utf-8")
                    if target.startswith(("http://", "https://")):
                        return target
                except (ValueError, UnicodeDecodeError):
                    pass
        return href

    async def _duckduckgo_result_links(
        self, company_name: str, query: str
    ) -> list[str]:
        async with httpx.AsyncClient(
            timeout=self.settings.http_timeout_seconds,
            headers={"User-Agent": "Mozilla/5.0"},
            follow_redirects=True,
        ) as client:
            response = await client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
            )
            response.raise_for_status()
        parser = _DuckDuckGoResultParser()
        parser.feed(response.text)
        return self._select_links(parser.results, company_name)

    @staticmethod
    def _blocked_reason(markdown: str) -> str | None:
        lowered = markdown.casefold()
        markers = {
            "complete the following challenge": "anti-bot challenge",
            "verify you are human": "human verification challenge",
            "select all squares": "image CAPTCHA",
            "blocked by anti-bot": "anti-bot protection",
            "performing security verification": "security verification challenge",
        }
        return next((reason for marker, reason in markers.items() if marker in lowered), None)

    @staticmethod
    def _failure(company: CompanyProfile, url: str, reason: str, status: str) -> SourceFailure:
        return SourceFailure(
            company=company.name,
            platform="web",
            query_or_url=url,
            reason=str(reason)[:300],
            attempts=1,
            status=status,
        )


class _DuckDuckGoResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            self._href = attributes.get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._href is None:
            return
        self.results.append(
            {"href": self._href, "title": " ".join(self._text).strip()}
        )
        self._href = None
        self._text = []
