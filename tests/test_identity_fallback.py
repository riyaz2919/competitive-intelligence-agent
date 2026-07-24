from datetime import UTC, datetime

from market_gap_agent.graph import _fallback_grounded_identity_claim
from market_gap_agent.models import ClaimDimension, CompanyProfile, SourceDocument
from market_gap_agent.text import text_hash


def test_neutral_identity_fallback_uses_exact_official_source_line() -> None:
    text = "# Jira - Project management software for agile teams"
    document = SourceDocument(
        document_id="jira_official",
        company="Jira",
        platform="www.atlassian.com",
        source_type="web_page",
        url="https://www.atlassian.com/software/jira",
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )
    company = CompanyProfile(
        name="Jira",
        url="https://www.atlassian.com/software/jira",
        domain="atlassian.com",
        description="Project management software",
    )

    claim = _fallback_grounded_identity_claim(company, [document])

    assert claim is not None
    assert claim.dimension == ClaimDimension.POSITIONING
    assert claim.sentiment == "neutral"
    assert claim.evidence[0].quote == text
    assert claim.evidence[0].source_url == document.url


def test_identity_fallback_rejects_uninformative_company_mention() -> None:
    text = "Jira login"
    document = SourceDocument(
        document_id="jira_login",
        company="Jira",
        platform="example.com",
        source_type="web_page",
        url="https://example.com/login",
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )

    assert _fallback_grounded_identity_claim(
        CompanyProfile(name="Jira", description="Project software"), [document]
    ) is None


def test_identity_fallback_ignores_company_name_inside_navigation_url() -> None:
    text = "[Skip to content](https://www.atlassian.com/software/jira#content)"
    document = SourceDocument(
        document_id="jira_navigation",
        company="Jira",
        platform="www.atlassian.com",
        source_type="web_page",
        url="https://www.atlassian.com/software/jira",
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )

    assert _fallback_grounded_identity_claim(
        CompanyProfile(name="Jira", description="Project software"), [document]
    ) is None


def test_identity_fallback_rejects_standalone_navigation_link() -> None:
    text = "* [Jira Service Management templates](https://example.com/templates)"
    document = SourceDocument(
        document_id="jira_template_link",
        company="Jira",
        platform="www.atlassian.com",
        source_type="web_page",
        url="https://www.atlassian.com/software/jira",
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )

    assert _fallback_grounded_identity_claim(
        CompanyProfile(name="Jira", description="Project software"), [document]
    ) is None
