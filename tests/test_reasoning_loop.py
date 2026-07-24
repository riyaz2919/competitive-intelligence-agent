from __future__ import annotations

from datetime import UTC, datetime

import pytest

from market_gap_agent.config import Settings
from market_gap_agent.graph import AgentServices, run_reasoning_loop
from market_gap_agent.models import (
    Claim,
    ClaimDimension,
    CompanyProfile,
    Evidence,
    ResearchAction,
    ResearchDecision,
    SourceDocument,
    SourceFailure,
)
from market_gap_agent.sources.base import SourceResult
from market_gap_agent.text import text_hash


def document(document_id: str, platform: str, text: str) -> SourceDocument:
    return SourceDocument(
        document_id=document_id,
        company="Acme",
        platform=platform,
        source_type="test",
        url=f"https://example.com/{document_id}",
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )


def claim(
    claim_id: str,
    source: SourceDocument,
    dimension: ClaimDimension,
    sentiment: str,
) -> Claim:
    return Claim(
        claim_id=claim_id,
        company="Acme",
        dimension=dimension,
        claim=source.text,
        sentiment=sentiment,
        evidence=[
            Evidence(
                evidence_id=f"ev_{claim_id}",
                quote=source.text,
                document_id=source.document_id,
                source_url=source.url,
                platform=source.platform,
            )
        ],
    )


class AdaptiveLLM:
    def __init__(self) -> None:
        self.allowed_history: list[list[ResearchAction]] = []

    async def plan_research(
        self,
        company,
        coverage,
        claims,
        failures,
        trace,
        allowed_actions,
        remaining_rounds,
    ):
        self.allowed_history.append(allowed_actions)
        if not trace:
            return ResearchDecision(
                evidence_goal="Find community UX complaints",
                action=ResearchAction.SEARCH_HACKER_NEWS,
                query='"Acme" difficult setup',
                reason_summary="Reddit is blocked and negative community evidence is missing",
                expected_dimension=ClaimDimension.UX,
            )
        return ResearchDecision(
            evidence_goal="Complete research",
            action=ResearchAction.FINISH,
            reason_summary="Community evidence was found",
        )

    async def extract_claims(self, company, documents):
        return [
            claim("community", documents[0], ClaimDimension.UX, "negative")
        ] if documents else []


class HackerNewsTool:
    platform = "hacker_news"

    async def collect(self, company, query=None):
        text = "Acme users say setup is difficult."
        return SourceResult(documents=[document("hn_followup", self.platform, text)])


class NeverCalledTool:
    def __init__(self, platform: str) -> None:
        self.platform = platform
        self.calls = 0

    async def collect(self, company, query=None):
        self.calls += 1
        return SourceResult()


@pytest.mark.asyncio
async def test_blocked_reddit_causes_agent_to_choose_hacker_news(tmp_path):
    llm = AdaptiveLLM()
    reddit = NeverCalledTool("reddit")
    web = NeverCalledTool("web")
    services = AgentServices(
        Settings(data_dir=tmp_path, max_research_rounds=2),
        llm=llm,
        sources=[reddit, HackerNewsTool(), web],
    )
    company = CompanyProfile(name="Acme", description="A project tool")
    baseline = document("official", "acme.example", "Acme provides project planning.")
    baseline_claim = claim("baseline", baseline, ClaimDimension.FEATURES, "positive")
    failures = [
        SourceFailure(
            company="Acme",
            platform="reddit",
            query_or_url="Acme",
            reason="HTTP 403",
            status="blocked",
        )
    ]

    _, claims, _, trace = await run_reasoning_loop(
        services, company, [baseline], [baseline_claim], failures
    )

    assert ResearchAction.SEARCH_REDDIT not in llm.allowed_history[0]
    assert trace[0].decision.action == ResearchAction.SEARCH_HACKER_NEWS
    assert trace[0].observation.status == "success"
    assert trace[1].decision.action == ResearchAction.FINISH
    assert any(item.sentiment == "negative" for item in claims)
    assert reddit.calls == 0


class AlwaysSearchPlanner:
    def __init__(self) -> None:
        self.calls = 0

    async def plan_research(self, *args):
        self.calls += 1
        return ResearchDecision(
            evidence_goal="Find another feature page",
            action=ResearchAction.SEARCH_WEB,
            query='"Acme" features',
            reason_summary="Feature coverage can be improved",
        )

    async def extract_claims(self, company, documents):
        return []


@pytest.mark.asyncio
async def test_reasoning_loop_respects_maximum_rounds(tmp_path):
    planner = AlwaysSearchPlanner()
    web = NeverCalledTool("web")
    services = AgentServices(
        Settings(data_dir=tmp_path, max_research_rounds=1),
        llm=planner,
        sources=[web],
    )
    company = CompanyProfile(name="Acme", description="A project tool")

    _, _, _, trace = await run_reasoning_loop(services, company, [], [], [])

    assert planner.calls == 1
    assert web.calls == 1
    assert len(trace) == 1


class StopWhenCoveredPlanner:
    async def plan_research(
        self,
        company,
        coverage,
        claims,
        failures,
        trace,
        allowed_actions,
        remaining_rounds,
    ):
        assert coverage.has_community_evidence
        assert coverage.has_negative_evidence
        return ResearchDecision(
            evidence_goal="Complete research",
            action=ResearchAction.FINISH,
            reason_summary="Positive and negative community evidence is already present",
        )


@pytest.mark.asyncio
async def test_agent_stops_when_evidence_is_sufficient(tmp_path):
    community = document(
        "community", "hacker_news", "Acme users report difficult onboarding."
    )
    negative = claim("negative", community, ClaimDimension.UX, "negative")
    web = NeverCalledTool("web")
    services = AgentServices(
        Settings(data_dir=tmp_path, max_research_rounds=2),
        llm=StopWhenCoveredPlanner(),
        sources=[web],
    )

    _, _, _, trace = await run_reasoning_loop(
        services,
        CompanyProfile(name="Acme", description="A project tool"),
        [community],
        [negative],
        [],
    )

    assert trace[0].decision.action == ResearchAction.FINISH
    assert web.calls == 0
