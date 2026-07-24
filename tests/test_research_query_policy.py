from market_gap_agent.llm import _safe_research_query
from market_gap_agent.models import (
    ClaimDimension,
    CompanyProfile,
    ResearchAction,
    ResearchDecision,
)


def test_hacker_news_query_uses_domain_and_dimension_without_site_filter() -> None:
    company = CompanyProfile(
        name="Linear", domain="linear.app", description="A project tool"
    )
    decision = ResearchDecision(
        evidence_goal="Find pricing complaints",
        action=ResearchAction.SEARCH_HACKER_NEWS,
        query="Linear pricing complaints site:news.ycombinator.com",
        reason_summary="Pricing evidence is missing",
        expected_dimension=ClaimDimension.PRICING,
    )

    assert _safe_research_query(company, decision) == "linear.app pricing"


def test_web_query_targeting_restricted_sites_is_rewritten() -> None:
    company = CompanyProfile(name="ClickUp", description="A project tool")
    decision = ResearchDecision(
        evidence_goal="Find UX complaints",
        action=ResearchAction.SEARCH_WEB,
        query="ClickUp complaints site:g2.com OR site:reddit.com",
        reason_summary="Community evidence is missing",
        expected_dimension=ClaimDimension.UX,
    )

    query = _safe_research_query(company, decision)

    assert query == '"ClickUp" ux user feedback news blogs'
    assert "g2.com" not in query
    assert "reddit.com" not in query


def test_web_query_can_target_public_g2_page() -> None:
    company = CompanyProfile(name="ClickUp", description="A project tool")
    decision = ResearchDecision(
        evidence_goal="Find review evidence",
        action=ResearchAction.SEARCH_WEB,
        query="ClickUp reviews site:g2.com",
        reason_summary="Independent evidence is missing",
    )

    assert _safe_research_query(company, decision) == "ClickUp reviews site:g2.com"
