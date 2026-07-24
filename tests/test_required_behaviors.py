from datetime import UTC, datetime

import pytest

from market_gap_agent.config import Settings
from market_gap_agent.graph import AgentServices
from market_gap_agent.models import (
    Claim,
    ClaimDimension,
    CompanyProfile,
    Evidence,
    SourceDocument,
    SourceFailure,
)
from market_gap_agent.sources.base import SourceResult
from market_gap_agent.text import (
    deduplicate_claims,
    deduplicate_documents,
    detect_conflicts,
    text_hash,
)


def make_document(document_id: str, text: str, url: str) -> SourceDocument:
    return SourceDocument(
        document_id=document_id,
        company="Acme",
        platform="reddit",
        source_type="community_post",
        url=url,
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )


def make_claim(claim_id: str, statement: str, sentiment: str, evidence_id: str) -> Claim:
    return Claim(
        claim_id=claim_id,
        company="Acme",
        dimension=ClaimDimension.PRICING,
        claim=statement,
        sentiment=sentiment,
        evidence=[
            Evidence(
                evidence_id=evidence_id,
                quote=statement,
                document_id=f"doc_{evidence_id}",
                source_url=f"https://example.com/{evidence_id}",
                platform="test",
            )
        ],
        confidence=0.7,
    )


class EmptySource:
    platform = "empty-review-site"

    async def collect(self, company):
        return SourceResult(
            failures=[
                SourceFailure(
                    company=company.name,
                    platform=self.platform,
                    query_or_url="https://blocked.example",
                    reason="HTTP 403",
                    attempts=2,
                    status="blocked",
                )
            ]
        )


class WorkingSource:
    platform = "working-source"

    async def collect(self, company):
        return SourceResult(
            documents=[
                make_document(
                    "doc_working",
                    "Acme has a useful automation feature.",
                    "https://example.com/review",
                )
            ]
        )


class UnusedLLM:
    pass


@pytest.mark.asyncio
async def test_blocked_source_is_logged_without_crashing(tmp_path):
    services = AgentServices(
        Settings(data_dir=tmp_path),
        llm=UnusedLLM(),
        sources=[EmptySource(), WorkingSource()],
    )
    company = CompanyProfile(name="Acme", description="A product")

    result = await services.collect(company)

    assert len(result.documents) == 1
    assert result.failures[0].status == "blocked"
    assert result.failures[0].attempts == 2


def test_duplicate_documents_and_claims_merge_evidence():
    first_document = make_document(
        "doc_1",
        "Acme pricing becomes expensive for large teams.",
        "https://example.com/a?utm_source=x",
    )
    duplicate_document = make_document(
        "doc_2", "  acme PRICING becomes expensive for large teams. ", "https://example.com/a"
    )
    assert len(deduplicate_documents([first_document, duplicate_document])) == 1

    first = make_claim(
        "claim_1", "Acme pricing becomes expensive for large teams", "negative", "ev_1"
    )
    second = make_claim(
        "claim_2", "Acme pricing becomes expensive for large teams", "negative", "ev_2"
    )
    merged = deduplicate_claims([first, second])

    assert len(merged) == 1
    assert {item.evidence_id for item in merged[0].evidence} == {"ev_1", "ev_2"}


def test_conflicting_viewpoints_are_preserved():
    praise = make_claim("claim_positive", "Acme pricing is affordable", "positive", "ev_positive")
    criticism = make_claim("claim_negative", "Acme pricing is expensive", "negative", "ev_negative")

    claims = deduplicate_claims([praise, criticism])
    conflicts = detect_conflicts(claims)

    assert len(claims) == 2
    assert len(conflicts) == 1
    assert conflicts[0].positive_claim_ids == ["claim_positive"]
    assert conflicts[0].negative_claim_ids == ["claim_negative"]
