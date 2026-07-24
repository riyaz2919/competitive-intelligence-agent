from datetime import UTC, datetime

import pytest

from market_gap_agent.config import Settings
from market_gap_agent.graph import (
    AgentServices,
    _competitor_discovery_queries,
    build_graph,
)
from market_gap_agent.models import (
    AgentInput,
    CandidateExtraction,
    Claim,
    ClaimDimension,
    CompanyProfile,
    CompetitorCandidate,
    Evidence,
    SourceDocument,
)
from market_gap_agent.sources.base import SourceResult
from market_gap_agent.text import text_hash


class DiscoveryWebSource:
    platform = "web"

    async def collect(self, company, query=None):
        suffix = "discovery" if query else "baseline"
        text = (
            f"{company.name} is a project management product. "
            "Alpha, Beta, Gamma, and Delta are direct alternatives."
        )
        return SourceResult(
            documents=[
                SourceDocument(
                    document_id=f"doc_{company.name.casefold()}_{suffix}",
                    company=company.name,
                    platform="web",
                    source_type="web_page",
                    url=f"https://example.com/{company.name.casefold()}/{suffix}",
                    text=text,
                    retrieved_at=datetime.now(UTC),
                    content_hash=text_hash(text),
                    query=query,
                )
            ]
        )


class DiscoveryLLM:
    def __init__(self, candidate_count=4):
        self.candidate_count = candidate_count
        self.discovery_calls = 0

    async def resolve_profile(self, seed, documents, fallback_category="unknown"):
        return CompanyProfile(
            name=seed.name,
            url=f"https://{seed.name.casefold()}.example",
            domain=f"{seed.name.casefold()}.example",
            description=f"{seed.name} project management product",
            product_category=(
                fallback_category
                if fallback_category != "unknown"
                else "project management"
            ),
            target_users=["software teams"],
            resolution_confidence=0.9,
        )

    async def discover_competitors(self, target, documents):
        self.discovery_calls += 1
        names = ["Alpha", "Beta", "Gamma", "Delta"][: self.candidate_count]
        source = next(document for document in documents if "alternatives" in document.text)
        return CandidateExtraction(
            candidates=[
                CompetitorCandidate(
                    name=name,
                    description=f"{name} project management product",
                    relationship_quote=(
                        "Alpha, Beta, Gamma, and Delta are direct alternatives."
                    ),
                    source_url=source.url,
                    category_similarity=0.9,
                    target_user_similarity=0.9,
                    capability_overlap=0.9,
                    directness=0.9,
                )
                for name in names
            ]
        )

    async def extract_claims(self, company, documents):
        document = documents[0]
        quote = document.text
        return [
            Claim(
                claim_id="temporary",
                company=company.name,
                dimension=ClaimDimension.POSITIONING,
                claim=f"{company.name} is positioned as a project management product.",
                sentiment="neutral",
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


class AmbiguousProfileLLM(DiscoveryLLM):
    async def resolve_profile(self, seed, documents, fallback_category="unknown"):
        return CompanyProfile(
            name=seed.name,
            description="A company with an unresolved identity",
            product_category="unknown",
            resolution_confidence=0.2,
        )


def test_discovery_query_uses_resolved_url_and_description_when_category_is_unknown():
    target = CompanyProfile(
        name="Target",
        url="https://target.example/product",
        description="Target is a workflow platform for software delivery teams.",
        product_category="Unknown",
    )

    queries = _competitor_discovery_queries(target)

    assert queries[0].startswith("target.example alternatives competitors")
    assert "Unknown" not in " ".join(queries)
    assert "workflow platform" in queries[0]


@pytest.mark.asyncio
async def test_name_only_input_discovers_four_competitors_and_continues(tmp_path):
    llm = DiscoveryLLM()
    settings = Settings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        enable_reasoning_loop=False,
    )
    graph = build_graph(
        AgentServices(settings, llm=llm, sources=[DiscoveryWebSource()])
    )

    state = await graph.ainvoke(
        {
            "input": AgentInput(company_name="Target", desired_competitors=4),
            "run_id": "discovery",
        },
        config={"configurable": {"thread_id": "discovery"}},
    )

    result = state["final_result"]
    assert llm.discovery_calls == 1
    assert [competitor.name for competitor in result.competitors] == [
        "Alpha",
        "Beta",
        "Gamma",
        "Delta",
    ]
    assert {claim.company for claim in result.claims} == {
        "Target",
        "Alpha",
        "Beta",
        "Gamma",
        "Delta",
    }


@pytest.mark.asyncio
async def test_name_only_input_fails_transparently_when_candidates_are_insufficient(
    tmp_path,
):
    settings = Settings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        enable_reasoning_loop=False,
    )
    graph = build_graph(
        AgentServices(
            settings,
            llm=DiscoveryLLM(candidate_count=2),
            sources=[DiscoveryWebSource()],
        )
    )

    with pytest.raises(RuntimeError, match="Insufficient evidence-backed competitors"):
        await graph.ainvoke(
            {
                "input": AgentInput(company_name="Target", desired_competitors=4),
                "run_id": "insufficient",
            },
            config={"configurable": {"thread_id": "insufficient"}},
        )


@pytest.mark.asyncio
async def test_partial_duplicate_seeds_are_completed_by_discovery(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        enable_reasoning_loop=False,
    )
    graph = build_graph(
        AgentServices(
            settings,
            llm=DiscoveryLLM(),
            sources=[DiscoveryWebSource()],
        )
    )

    state = await graph.ainvoke(
        {
            "input": AgentInput(
                company_name="Target",
                competitors=["Alpha", "Alpha", "Target"],
                desired_competitors=4,
            ),
            "run_id": "partial",
        },
        config={"configurable": {"thread_id": "partial"}},
    )

    result = state["final_result"]
    assert [competitor.name for competitor in result.competitors] == [
        "Alpha",
        "Beta",
        "Gamma",
        "Delta",
    ]
    intake_failures = [
        failure for failure in result.failures if failure.platform == "intake"
    ]
    assert len(intake_failures) == 2


@pytest.mark.asyncio
async def test_ambiguous_name_only_target_requires_description_or_url(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        enable_reasoning_loop=False,
    )
    graph = build_graph(
        AgentServices(
            settings,
            llm=AmbiguousProfileLLM(),
            sources=[DiscoveryWebSource()],
        )
    )

    with pytest.raises(RuntimeError, match="Target identity remains ambiguous"):
        await graph.ainvoke(
            {
                "input": AgentInput(company_name="Nova"),
                "run_id": "ambiguous",
            },
            config={"configurable": {"thread_id": "ambiguous"}},
        )
