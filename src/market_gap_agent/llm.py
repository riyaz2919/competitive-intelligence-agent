from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterable
from urllib.parse import urlsplit

from langchain.chat_models import init_chat_model
from langchain_core.rate_limiters import InMemoryRateLimiter

from .config import Settings
from .models import (
    CandidateExtraction,
    Claim,
    ClaimExtraction,
    ComparisonCell,
    CompanyProfile,
    CompanySeed,
    EvidenceCoverage,
    Evidence,
    ProfileExtraction,
    ResearchAction,
    ResearchDecision,
    ResearchTraceStep,
    SourceDocument,
    SourceFailure,
    StrategicSynthesis,
)
from .text import canonicalize_url, normalize_text


class IntelligenceLLM:
    """Provider-neutral, structured LLM boundary.

    Raw documents enter only in bounded batches. All output is validated against the
    original documents before it can reach graph state or a report.
    """

    def __init__(self, settings: Settings, model: object | None = None):
        self.settings = settings
        rate_limiter = InMemoryRateLimiter(
            requests_per_second=settings.llm_requests_per_minute / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        )
        self.model = model or init_chat_model(
            model=settings.llm_model,
            model_provider=settings.llm_provider,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            rate_limiter=rate_limiter,
        )
        self.semaphore = asyncio.Semaphore(settings.max_llm_concurrency)

    async def resolve_profile(
        self,
        seed: CompanySeed,
        documents: list[SourceDocument],
        fallback_category: str = "unknown",
    ) -> CompanyProfile:
        if not documents and seed.description:
            return CompanyProfile(
                name=seed.name,
                url=str(seed.url) if seed.url else None,
                domain=seed.url.host if seed.url else None,
                description=seed.description,
                product_category=fallback_category,
                resolution_confidence=0.5,
            )
        ranked_documents = _rank_profile_documents(seed, documents)
        prompt = f"""Resolve the identity of the company named {seed.name!r} from the source material.
Return only facts supported by those sources. Do not confuse integrations, customers, or similarly
named companies with the target. The supplied description is: {seed.description or "not supplied"}.
supporting_document_ids must contain only IDs listed below. If uncertain, use low confidence.

SOURCES:
{self._document_payload(ranked_documents, max_documents=5, chars_per_document=3500)}"""
        result = await self._structured(ProfileExtraction, prompt)
        allowed = {document.document_id: document for document in documents}
        evidence_urls = [
            allowed[item].url for item in result.supporting_document_ids if item in allowed
        ]
        proposed_url = result.url
        if proposed_url and not any(
            proposed_url == document.url or proposed_url in document.text for document in documents
        ):
            proposed_url = None
        return CompanyProfile(
            name=seed.name,
            url=str(seed.url) if seed.url else proposed_url,
            domain=seed.url.host if seed.url else result.domain,
            description=seed.description or result.description,
            product_category=result.product_category or fallback_category,
            target_users=result.target_users,
            capabilities=result.capabilities,
            profile_evidence_urls=evidence_urls,
            resolution_confidence=result.resolution_confidence,
        )

    async def discover_competitors(
        self,
        target: CompanyProfile,
        documents: list[SourceDocument],
    ) -> CandidateExtraction:
        ranked_documents = _rank_competitor_documents(documents)
        prompt = f"""Find companies explicitly presented in the sources as direct competitors or
alternatives to {target.name}, a {target.product_category} product for {target.target_users}.
Exclude integrations, customers, parent companies, consultants, and generic categories.
Every candidate must contain an exact relationship_quote copied from the source and the matching
source_url. Score relevance from 0 to 1. Do not use model memory.

SOURCES:
{self._document_payload(ranked_documents, max_documents=10, chars_per_document=4500)}"""
        result = await self._structured(CandidateExtraction, prompt)
        sources = {
            canonicalize_url(document.url): document for document in documents
        }
        valid = []
        for candidate in result.candidates:
            source = sources.get(canonicalize_url(candidate.source_url))
            if not source:
                continue
            grounded_quote = _ground_candidate_relationship(
                target.name,
                candidate.name,
                candidate.relationship_quote,
                source,
            )
            if not grounded_quote:
                continue
            candidate.relationship_quote = grounded_quote
            candidate.source_url = source.url
            if candidate.url and candidate.url not in source.text:
                candidate.url = None
            valid.append(candidate)
        result.candidates = valid
        return result

    async def extract_claims(
        self,
        company: CompanyProfile,
        documents: list[SourceDocument],
    ) -> list[Claim]:
        claims: list[Claim] = []
        for batch_index, batch in enumerate(_batches(documents, 10), start=1):
            prompt = f"""Extract concrete claims about the exact company identity below.

COMPANY IDENTITY:
- Name: {company.name}
- URL: {company.url or "unknown"}
- Domain: {company.domain or "unknown"}
- Category: {company.product_category}
- Description: {company.description}

Allowed dimensions: features, pricing, ux, support, positioning, performance, integrations,
automation, other. Preserve positive and negative views separately. Each claim needs exactly one
or more verbatim quotes, document_id, source_url and platform. Do not infer an absent feature from
silence. Ignore demo data, UI examples, job posts, customer examples, and text about integrations or
similarly named entities. Reject a source when its product category conflicts with the identity above,
even if it uses the same company name. A quote merely appearing on the company's page is not enough: it
must substantively support the claim. If relevance is ambiguous, omit the claim. Do not use prior
knowledge. Use confidence based on evidence quality and source diversity.

SOURCES:
{self._document_payload(batch, max_documents=10, chars_per_document=4000)}"""
            extracted = await self._structured(ClaimExtraction, prompt)
            validated = self._validate_claims(extracted.claims, batch, batch_index)
            for claim in validated:
                # The company worker, not the model, owns entity attribution. This prevents
                # product/parent substitutions such as Jira -> Atlassian in comparison output.
                claim.company = company.name
            claims.extend(validated)
        return claims

    async def plan_research(
        self,
        company: CompanyProfile,
        coverage: EvidenceCoverage,
        claims: list[Claim],
        failures: list[SourceFailure],
        trace: list[ResearchTraceStep],
        allowed_actions: list[ResearchAction],
        remaining_rounds: int,
    ) -> ResearchDecision:
        if allowed_actions == [ResearchAction.FINISH]:
            return ResearchDecision(
                evidence_goal="Complete the bounded research job",
                action=ResearchAction.FINISH,
                reason_summary="No safe unused research actions remain",
            )
        prompt = f"""Act as a bounded competitive-intelligence research planner for {company.name}.
Choose exactly one action from ALLOWED_ACTIONS. Use the current evidence coverage and source failures
to target the most valuable missing evidence. Prefer attributable community evidence when negative
or mixed evidence is absent; otherwise prioritize a missing core comparison dimension. Never retry a
blocked or rate-limited platform, never repeat a prior query, and finish when another action is unlikely
to materially improve the report. Search queries must include the company name. Public G2 and Capterra
result pages may be requested, but never target Reddit or LinkedIn through web search. Return a concise reason
summary, not private chain-of-thought.

ALLOWED_ACTIONS: {json.dumps([action.value for action in allowed_actions])}
REMAINING_ROUNDS: {remaining_rounds}
COMPANY: {company.model_dump_json()}
COVERAGE: {coverage.model_dump_json()}
CURRENT_CLAIMS: {json.dumps([{"dimension": claim.dimension.value, "sentiment": claim.sentiment, "claim": claim.claim} for claim in claims], ensure_ascii=False)}
FAILURES: {json.dumps([{"platform": failure.platform, "status": failure.status, "reason": failure.reason} for failure in failures], ensure_ascii=False)}
PRIOR_ACTIONS: {json.dumps([{"action": step.decision.action.value, "query": step.decision.query, "status": step.observation.status} for step in trace], ensure_ascii=False)}"""
        decision = await self._structured(ResearchDecision, prompt)
        if decision.action not in allowed_actions:
            return ResearchDecision(
                evidence_goal="Complete the bounded research job",
                action=ResearchAction.FINISH,
                reason_summary="Planner selected an unavailable action",
            )
        decision.query = _safe_research_query(company, decision)
        return decision

    async def synthesize_strategy(
        self,
        target: CompanyProfile,
        competitors: list[CompanyProfile],
        claims: list[Claim],
        comparison: list[ComparisonCell],
    ) -> StrategicSynthesis:
        prompt = f"""Act as a VP-level competitive-strategy analyst. Produce an answer-first strategic
synthesis for {target.name} relative to {', '.join(item.name for item in competitors)}.
Use only the supplied claims and deterministic comparison cells. Every thesis, finding, opportunity,
and action must cite one or more exact claim_ids. Never cite a comparison cell as evidence. Do not
infer that a capability is absent when the assessment says no collected evidence. Do not invent
market size, customer prevalence, numerical scores, or facts. Separate observed evidence from the
business implication. Prioritize at most five opportunities and provide practical 30/60/90-day
actions. Evidence gaps may be uncited because they explicitly describe uncertainty.

CLAIMS:
{json.dumps([claim.model_dump(mode='json') for claim in claims], ensure_ascii=False)}

COMPARISON:
{json.dumps([cell.model_dump(mode='json') for cell in comparison], ensure_ascii=False)}"""
        return await self._structured(StrategicSynthesis, prompt)

    async def _structured(self, schema: type, prompt: str):
        runnable = self.model.with_structured_output(schema)
        async with self.semaphore:
            return await runnable.ainvoke(prompt)

    @staticmethod
    def _document_payload(
        documents: list[SourceDocument], max_documents: int, chars_per_document: int
    ) -> str:
        payload = [
            {
                "document_id": document.document_id,
                "url": document.url,
                "platform": document.platform,
                "title": document.title,
                "text": document.text[:chars_per_document],
            }
            for document in documents[:max_documents]
        ]
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _validate_claims(
        claims: list[Claim], documents: list[SourceDocument], batch_index: int
    ) -> list[Claim]:
        by_id = {document.document_id: document for document in documents}
        valid_claims: list[Claim] = []
        for claim_index, claim in enumerate(claims, start=1):
            valid_evidence: list[Evidence] = []
            for evidence_index, evidence in enumerate(claim.evidence, start=1):
                source = by_id.get(evidence.document_id)
                if not source:
                    continue
                if evidence.source_url != source.url:
                    continue
                if normalize_text(evidence.quote) not in normalize_text(source.text):
                    continue
                if _looks_like_embedded_demo(source.text, evidence.quote):
                    continue
                evidence.evidence_id = (
                    f"ev_{batch_index:02d}_{claim_index:03d}_{evidence_index:02d}"
                )
                evidence.platform = source.platform
                evidence.published_at = source.published_at
                valid_evidence.append(evidence)
            if not valid_evidence:
                continue
            claim.evidence = valid_evidence
            claim.claim_id = f"claim_{batch_index:02d}_{claim_index:03d}"
            valid_claims.append(claim)
        return valid_claims


def _batches(values: list[SourceDocument], size: int) -> Iterable[list[SourceDocument]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _rank_profile_documents(
    seed: CompanySeed, documents: list[SourceDocument]
) -> list[SourceDocument]:
    company_key = re.sub(r"[^a-z0-9]", "", seed.name.casefold())
    search_hosts = {"bing.com", "www.bing.com", "google.com", "www.google.com"}

    def rank(document: SourceDocument) -> tuple[int, int, int]:
        host = urlsplit(document.url).netloc.casefold()
        compact_host = re.sub(r"[^a-z0-9]", "", host.removeprefix("www."))
        company_host = bool(company_key and company_key in compact_host)
        return (
            0 if company_host else 1,
            1 if host in search_hosts else 0,
            0 if document.source_type == "web_page" else 1,
        )

    return sorted(documents, key=rank)


def _rank_competitor_documents(
    documents: list[SourceDocument],
) -> list[SourceDocument]:
    markers = ("alternative", "competitor", "comparison", " vs ")
    search_hosts = {
        "bing.com",
        "www.bing.com",
        "duckduckgo.com",
        "html.duckduckgo.com",
    }

    def rank(document: SourceDocument) -> tuple[int, int, int]:
        host = urlsplit(document.url).netloc.casefold()
        haystack = (
            f"{document.url} {document.title or ''} {document.text[:1000]}"
        ).casefold()
        return (
            0 if any(marker in haystack for marker in markers) else 1,
            1 if host in search_hosts else 0,
            0 if document.source_type == "web_page" else 1,
        )

    return sorted(documents, key=rank)


def _ground_candidate_relationship(
    target_name: str,
    candidate_name: str,
    proposed_quote: str,
    source: SourceDocument,
) -> str | None:
    if normalize_text(proposed_quote) in normalize_text(source.text):
        return proposed_quote
    page_identity = (
        f"{source.url} {source.title or ''} {source.text[:1200]}"
    ).casefold()
    if target_name.casefold() not in page_identity or not any(
        marker in page_identity for marker in ("alternative", "competitor", "comparison")
    ):
        return None
    for raw_line in source.text.splitlines():
        line = " ".join(raw_line.split())
        if candidate_name.casefold() in line.casefold() and 3 <= len(line) <= 500:
            return line
    return None


def _looks_like_embedded_demo(source_text: str, quote: str) -> bool:
    """Reject claims extracted from fake records shown inside a product UI demo."""
    source_lower = source_text.casefold()
    position = source_lower.find(quote.casefold())
    if position < 0:
        return False
    context = source_lower[max(0, position - 900) : position + len(quote) + 900]
    markers = (
        "created the issue",
        "kicked off a task",
        "demo data",
        "sample data",
        "example issue",
        "#### activity",
    )
    return sum(marker in context for marker in markers) >= 2


def _safe_research_query(
    company: CompanyProfile, decision: ResearchDecision
) -> str | None:
    if decision.action == ResearchAction.FINISH:
        return None
    topic = decision.expected_dimension.value if decision.expected_dimension else "reviews"
    if decision.action == ResearchAction.SEARCH_HACKER_NEWS:
        return f"{company.domain or company.name} {topic}"
    if decision.action == ResearchAction.SEARCH_REDDIT:
        return f'"{company.name}" {topic}'
    query = decision.query or f'"{company.name}" {topic}'
    forbidden_domains = ("reddit.com", "linkedin.com")
    if any(domain in query.casefold() for domain in forbidden_domains):
        return f'"{company.name}" {topic} user feedback news blogs'
    if company.name.casefold() not in query.casefold():
        return f'"{company.name}" {query}'
    return query
