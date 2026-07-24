from datetime import UTC, datetime

from market_gap_agent.llm import (
    IntelligenceLLM,
    _ground_candidate_relationship,
    _rank_competitor_documents,
    _rank_profile_documents,
)
from market_gap_agent.models import (
    Claim,
    ClaimDimension,
    CompanySeed,
    CompetitorCandidate,
    Evidence,
    SourceDocument,
)
from market_gap_agent.text import text_hash


def test_claim_with_quote_absent_from_source_is_rejected():
    document = SourceDocument(
        document_id="doc_1",
        company="Acme",
        platform="reddit",
        source_type="community_post",
        url="https://example.com/post",
        text="The interface is fast and easy to understand.",
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash("The interface is fast and easy to understand."),
    )
    fabricated = Claim(
        claim_id="temporary",
        company="Acme",
        dimension=ClaimDimension.PRICING,
        claim="Acme is cheap",
        sentiment="positive",
        evidence=[
            Evidence(
                evidence_id="temporary",
                quote="Acme costs only one dollar.",
                document_id="doc_1",
                source_url="https://example.com/post",
                platform="reddit",
            )
        ],
    )

    assert IntelligenceLLM._validate_claims([fabricated], [document], 1) == []


def test_verified_quote_is_retained():
    text = "The interface is fast and easy to understand."
    document = SourceDocument(
        document_id="doc_1",
        company="Acme",
        platform="reddit",
        source_type="community_post",
        url="https://example.com/post",
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )
    grounded = Claim(
        claim_id="temporary",
        company="Acme",
        dimension=ClaimDimension.UX,
        claim="Users describe the interface as easy to understand",
        sentiment="positive",
        evidence=[
            Evidence(
                evidence_id="temporary",
                quote="The interface is fast and easy to understand.",
                document_id="doc_1",
                source_url="https://example.com/post",
                platform="reddit",
            )
        ],
    )

    assert len(IntelligenceLLM._validate_claims([grounded], [document], 1)) == 1


def test_quote_inside_embedded_ui_demo_is_rejected():
    quote = "Render UI before vehicle state sync during startup."
    text = (
        "Product overview\n#### Activity\nAlex created the issue via Slack.\n"
        f"{quote}\nThe agent kicked off a task in the sample repository."
    )
    document = SourceDocument(
        document_id="doc_demo",
        company="Acme",
        platform="acme.example",
        source_type="web_page",
        url="https://acme.example",
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )
    claim = Claim(
        claim_id="temporary",
        company="Acme",
        dimension=ClaimDimension.PERFORMANCE,
        claim="Acme improved application startup performance",
        sentiment="positive",
        evidence=[
            Evidence(
                evidence_id="temporary",
                quote=quote,
                document_id="doc_demo",
                source_url="https://acme.example",
                platform="acme.example",
            )
        ],
    )

    assert IntelligenceLLM._validate_claims([claim], [document], 1) == []


def test_profile_documents_prioritize_company_domain_over_community_order():
    community = SourceDocument(
        document_id="community",
        company="Linear",
        platform="hacker_news",
        source_type="community_comment",
        url="https://news.ycombinator.com/item?id=1",
        text="A discussion mentioning Linear.",
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash("A discussion mentioning Linear."),
    )
    official = SourceDocument(
        document_id="official",
        company="Linear",
        platform="linear.app",
        source_type="web_page",
        url="https://linear.app/",
        text="Linear is a product development system.",
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash("Linear is a product development system."),
    )

    ranked = _rank_profile_documents(
        CompanySeed(name="Linear"), [community, official]
    )

    assert ranked[0].document_id == "official"


def test_competitor_documents_prioritize_alternative_pages():
    official = SourceDocument(
        document_id="official",
        company="Linear",
        platform="linear.app",
        source_type="web_page",
        url="https://linear.app/",
        text="Linear is a product development system.",
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash("Linear is a product development system."),
    )
    alternatives = SourceDocument(
        document_id="alternatives",
        company="Linear",
        platform="example.com",
        source_type="web_page",
        url="https://example.com/linear-alternatives",
        text="The best Linear alternatives include several competing products.",
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(
            "The best Linear alternatives include several competing products."
        ),
    )

    ranked = _rank_competitor_documents([official, alternatives])

    assert ranked[0].document_id == "alternatives"


def test_candidate_relationship_uses_exact_line_from_explicit_alternatives_page():
    source = SourceDocument(
        document_id="alternatives",
        company="Linear",
        platform="example.com",
        source_type="web_page",
        url="https://example.com/linear-alternatives/",
        title="Best Linear alternatives",
        text="# Best Linear alternatives\n## Jira\nJira supports complex project workflows.",
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(
            "# Best Linear alternatives\n## Jira\nJira supports complex project workflows."
        ),
    )
    candidate = CompetitorCandidate(
        name="Jira",
        description="A project tool",
        relationship_quote="Jira is a competing product.",
        source_url="https://example.com/linear-alternatives",
        category_similarity=0.8,
        target_user_similarity=0.8,
        capability_overlap=0.8,
        directness=0.8,
    )

    quote = _ground_candidate_relationship(
        "Linear", candidate.name, candidate.relationship_quote, source
    )

    assert quote == "## Jira"
