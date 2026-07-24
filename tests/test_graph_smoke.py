from datetime import UTC, datetime

import pytest

from market_gap_agent.config import Settings
from market_gap_agent.graph import AgentServices, build_graph
from market_gap_agent.models import (
    AgentInput,
    Claim,
    ClaimDimension,
    CompanyProfile,
    Evidence,
    SourceDocument,
)
from market_gap_agent.sources.base import SourceResult
from market_gap_agent.text import text_hash


class FakeSource:
    platform = "fake"

    async def collect(self, company):
        text = f"{company.name} teams say the interface is easy to use."
        slug = company.name.casefold().replace(" ", "-")
        return SourceResult(
            documents=[
                SourceDocument(
                    document_id=f"doc_{slug}",
                    company=company.name,
                    platform="fake",
                    source_type="test",
                    url=f"https://example.com/{slug}",
                    text=text,
                    retrieved_at=datetime.now(UTC),
                    content_hash=text_hash(text),
                )
            ]
        )


class FakeLLM:
    async def resolve_profile(self, seed, documents, fallback_category="unknown"):
        return CompanyProfile(
            name=seed.name,
            url=str(seed.url) if seed.url else f"https://{seed.name.casefold()}.example",
            domain=f"{seed.name.casefold()}.example",
            description=seed.description or f"{seed.name} test product",
            product_category=fallback_category
            if fallback_category != "unknown"
            else "project management",
            target_users=["software teams"],
            resolution_confidence=0.9,
        )

    async def extract_claims(self, company, documents):
        document = documents[0]
        quote = f"{company.name} teams say the interface is easy to use."
        return [
            Claim(
                claim_id="temporary",
                company=company.name,
                dimension=ClaimDimension.UX,
                claim=f"Users describe {company.name} as easy to use.",
                sentiment="positive",
                evidence=[
                    Evidence(
                        evidence_id="temporary",
                        quote=quote,
                        document_id=document.document_id,
                        source_url=document.url,
                        platform=document.platform,
                    )
                ],
                confidence=0.8,
            )
        ]

    async def synthesize_strategy(self, target, competitors, claims, comparison):
        raise RuntimeError("exercise deterministic fallback")


class TimeoutForOneCompanyLLM(FakeLLM):
    async def extract_claims(self, company, documents):
        if company.name == "Alpha":
            raise TimeoutError
        return await super().extract_claims(company, documents)


@pytest.mark.parametrize(
    ("target_name", "competitors"),
    [
        ("Monday.com", ["Asana", "ClickUp", "Jira", "Linear"]),
        ("Figma", ["Sketch", "Penpot", "Canva", "Adobe XD"]),
        (
            "Slack",
            ["Microsoft Teams", "Discord", "Mattermost", "Google Chat"],
        ),
    ],
)
@pytest.mark.asyncio
async def test_full_seeded_graph_runs_and_writes_reports(
    tmp_path, target_name, competitors
):
    settings = Settings(data_dir=tmp_path / "data", output_dir=tmp_path / "outputs")
    services = AgentServices(settings, llm=FakeLLM(), sources=[FakeSource()])
    graph = build_graph(services)
    agent_input = AgentInput(
        company_name=target_name,
        description=f"{target_name} collaboration product",
        competitors=competitors,
    )

    state = await graph.ainvoke(
        {"input": agent_input, "run_id": "smoke"},
        config={"configurable": {"thread_id": "smoke"}},
    )

    assert state["final_result"].target.name == target_name
    assert len(state["final_result"].competitors) == 4
    assert len(state["final_result"].claims) == 5
    assert (tmp_path / "outputs" / "competitive_brief.md").exists()
    assert (tmp_path / "outputs" / "evidence.json").exists()


@pytest.mark.asyncio
async def test_one_company_llm_timeout_is_logged_without_aborting_graph(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        enable_reasoning_loop=False,
    )
    graph = build_graph(
        AgentServices(
            settings,
            llm=TimeoutForOneCompanyLLM(),
            sources=[FakeSource()],
        )
    )

    state = await graph.ainvoke(
        {
            "input": AgentInput(
                company_name="Target",
                description="Target workflow product",
                competitors=["Alpha", "Beta", "Gamma", "Delta"],
            ),
            "run_id": "timeout",
        },
        config={"configurable": {"thread_id": "timeout"}},
    )

    result = state["final_result"]
    assert {claim.company for claim in result.claims} == {
        "Target",
        "Alpha",
        "Beta",
        "Gamma",
        "Delta",
    }
    assert any(
        failure.company == "Alpha"
        and failure.platform == "llm"
        and failure.reason == "TimeoutError"
        for failure in result.failures
    )
