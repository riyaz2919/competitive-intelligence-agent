from datetime import UTC, datetime

from market_gap_agent.analysis import build_comparison, validate_strategy
from market_gap_agent.models import (
    Claim,
    ClaimDimension,
    CompanyProfile,
    Evidence,
    FinalResult,
    StrategicStatement,
    StrategicSynthesis,
)
from market_gap_agent.report import render_markdown


def _claim(company: str, claim_id: str, sentiment: str = "positive") -> Claim:
    return Claim(
        claim_id=claim_id,
        company=company,
        dimension=ClaimDimension.UX,
        claim=f"{company} has collected UX evidence.",
        sentiment=sentiment,
        evidence=[
            Evidence(
                evidence_id=f"ev_{claim_id}",
                quote=f"{company} has collected UX evidence.",
                document_id=f"doc_{claim_id}",
                source_url=f"https://example.com/{claim_id}",
                platform="web",
            )
        ],
        confidence=0.8,
    )


def test_comparison_uses_qualitative_assessments() -> None:
    companies = [CompanyProfile(name="Target", description="Product")]
    cells = build_comparison(companies, [_claim("Target", "claim_0001")])
    ux = next(cell for cell in cells if cell.dimension == ClaimDimension.UX)
    pricing = next(cell for cell in cells if cell.dimension == ClaimDimension.PRICING)

    assert ux.assessment.value == "positive evidence"
    assert pricing.assessment.value == "no collected evidence"


def test_invalid_strategy_references_do_not_reach_report() -> None:
    claim = _claim("Target", "claim_0001")
    strategy = StrategicSynthesis(
        executive_thesis=StrategicStatement(
            title="Invalid",
            finding="Unsupported",
            implication="Unsupported",
            claim_ids=["invented_claim"],
        ),
        key_findings=[
            StrategicStatement(
                title="Also invalid",
                finding="Unsupported",
                implication="Unsupported",
                claim_ids=["invented_claim"],
            )
        ],
    )
    validated = validate_strategy(strategy, [claim])

    assert validated.executive_thesis.claim_ids == ["claim_0001"]
    assert validated.key_findings == []


def test_report_is_answer_first_and_has_real_matrix() -> None:
    target = CompanyProfile(name="Target", description="Product", product_category="work")
    claim = _claim("Target", "claim_0001")
    strategy = StrategicSynthesis(
        executive_thesis=StrategicStatement(
            title="Lead with the evidence",
            finding=claim.claim,
            implication="Validate before investing.",
            claim_ids=[claim.claim_id],
        )
    )
    result = FinalResult(
        run_id="test",
        target=target,
        competitors=[],
        claims=[claim],
        pain_points=[],
        conflicts=[],
        comparison=build_comparison([target], [claim]),
        strategy=strategy,
        failures=[],
        generated_at=datetime.now(UTC),
    )

    report = render_markdown(result)

    assert report.index("## Executive answer") < report.index("## Evidence appendix")
    assert "## Competitive matrix" in report
    assert "Target has collected UX evidence." in report
    assert "## Evidence coverage" in report
    assert "#### C1" in report
    assert '<a id="' not in report
    assert "claim(s):" not in report
