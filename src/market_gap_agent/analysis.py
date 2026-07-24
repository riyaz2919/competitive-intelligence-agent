from __future__ import annotations

from collections import defaultdict

from .models import (
    Claim,
    ClaimDimension,
    ComparisonAssessment,
    ComparisonCell,
    CompanyProfile,
    PainPoint,
    RecommendedAction,
    StrategicOpportunity,
    StrategicStatement,
    StrategicSynthesis,
)


COMPARISON_DIMENSIONS = [
    ClaimDimension.POSITIONING,
    ClaimDimension.FEATURES,
    ClaimDimension.AUTOMATION,
    ClaimDimension.INTEGRATIONS,
    ClaimDimension.PRICING,
    ClaimDimension.UX,
    ClaimDimension.PERFORMANCE,
    ClaimDimension.SUPPORT,
]


def build_comparison(
    companies: list[CompanyProfile], claims: list[Claim]
) -> list[ComparisonCell]:
    cells: list[ComparisonCell] = []
    for company in companies:
        for dimension in COMPARISON_DIMENSIONS:
            matching = [
                claim
                for claim in claims
                if claim.company.casefold() == company.name.casefold()
                and claim.dimension == dimension
            ]
            sentiments = {claim.sentiment for claim in matching}
            source_hosts = {
                item.source_url.split("/", 3)[2].casefold()
                for claim in matching
                for item in claim.evidence
                if "/" in item.source_url
            }
            if not matching:
                assessment = ComparisonAssessment.NO_EVIDENCE
                summary = "No relevant evidence was collected; this is not evidence of absence."
            elif sentiments & {"negative", "mixed"} and sentiments & {"positive"}:
                assessment = ComparisonAssessment.MIXED_EVIDENCE
                summary = _claim_summary(matching)
            elif sentiments & {"negative", "mixed"}:
                assessment = ComparisonAssessment.OBSERVED_CONCERN
                summary = _claim_summary(matching)
            elif sentiments == {"positive"} and len(source_hosts) >= 2:
                assessment = ComparisonAssessment.DEMONSTRATED_STRENGTH
                summary = _claim_summary(matching)
            elif "positive" in sentiments:
                assessment = ComparisonAssessment.POSITIVE_EVIDENCE
                summary = _claim_summary(matching)
            else:
                assessment = ComparisonAssessment.LIMITED_EVIDENCE
                summary = _claim_summary(matching)
            cells.append(
                ComparisonCell(
                    company=company.name,
                    dimension=dimension,
                    assessment=assessment,
                    summary=summary,
                    claim_ids=[claim.claim_id for claim in matching],
                    confidence=(
                        round(sum(claim.confidence for claim in matching) / len(matching), 2)
                        if matching
                        else 0.0
                    ),
                )
            )
    return cells


def _claim_summary(claims: list[Claim]) -> str:
    return " ".join(claim.claim.rstrip(". ") + "." for claim in claims[:2])


def validate_strategy(
    strategy: StrategicSynthesis, claims: list[Claim]
) -> StrategicSynthesis:
    """Drop ungrounded synthesis items instead of letting invalid citations reach the report."""
    valid_ids = {claim.claim_id for claim in claims}

    def valid_refs(ids: list[str]) -> list[str]:
        return list(dict.fromkeys(item for item in ids if item in valid_ids))

    strategy.executive_thesis.claim_ids = valid_refs(strategy.executive_thesis.claim_ids)
    if not strategy.executive_thesis.claim_ids:
        strategy.executive_thesis = _fallback_strategy(claims).executive_thesis
    validated_findings = []
    for item in strategy.key_findings:
        item.claim_ids = valid_refs(item.claim_ids)
        if item.claim_ids:
            validated_findings.append(item)
    strategy.key_findings = validated_findings
    validated_opportunities = []
    for item in strategy.opportunities:
        item.claim_ids = valid_refs(item.claim_ids)
        if item.claim_ids:
            validated_opportunities.append(item)
    strategy.opportunities = validated_opportunities
    validated_actions = []
    for item in strategy.recommended_actions:
        item.claim_ids = valid_refs(item.claim_ids)
        if item.claim_ids:
            validated_actions.append(item)
    strategy.recommended_actions = validated_actions
    return strategy


def _fallback_strategy(claims: list[Claim]) -> StrategicSynthesis:
    if not claims:
        raise ValueError("A strategic synthesis requires at least one grounded claim")
    anchor = claims[0]
    thesis = StrategicStatement(
        title="Evidence-led market position",
        finding=anchor.claim,
        implication="Treat this as an initial directional finding until broader evidence is collected.",
        claim_ids=[anchor.claim_id],
        confidence="low",
    )
    negative = next(
        (claim for claim in claims if claim.sentiment in {"negative", "mixed"}), None
    )
    opportunities = []
    actions = []
    if negative:
        opportunities.append(
            StrategicOpportunity(
                priority=1,
                title=f"Investigate {negative.dimension.value} friction",
                rationale=negative.claim,
                potential_impact="medium",
                evidence_strength="low",
                next_step="Validate the issue with customer interviews and product telemetry.",
                claim_ids=[negative.claim_id],
            )
        )
        actions.append(
            RecommendedAction(
                horizon="30 days",
                action=f"Validate the observed {negative.dimension.value} concern",
                rationale="Confirm prevalence before committing roadmap capacity.",
                claim_ids=[negative.claim_id],
            )
        )
    return StrategicSynthesis(
        executive_thesis=thesis,
        opportunities=opportunities,
        recommended_actions=actions,
        evidence_gaps=["Broaden independent customer and pricing evidence before final decisions."],
    )


def build_fallback_strategy(claims: list[Claim]) -> StrategicSynthesis:
    return _fallback_strategy(claims)


def build_pain_points(claims: list[Claim]) -> list[PainPoint]:
    """Cluster negative claims by dimension without inventing new evidence."""
    groups: dict[object, list[Claim]] = defaultdict(list)
    for claim in claims:
        if claim.sentiment in {"negative", "mixed"}:
            groups[claim.dimension].append(claim)

    pain_points: list[PainPoint] = []
    for dimension, group in groups.items():
        companies = sorted({claim.company for claim in group})
        evidence = []
        seen = set()
        for claim in group:
            for item in claim.evidence:
                if item.evidence_id not in seen:
                    evidence.append(item)
                    seen.add(item.evidence_id)
        scope = "domain_wide" if len(companies) >= 2 else "company_specific"
        title = f"Recurring {dimension.value} concerns"
        description = (
            f"Collected negative or mixed evidence links {dimension.value} concerns to "
            f"{', '.join(companies)}. See the attached quotes; no stronger conclusion is inferred."
        )
        source_diversity = len({item.source_url for item in evidence})
        confidence = min(0.95, 0.45 + 0.1 * len(companies) + 0.05 * source_diversity)
        pain_points.append(
            PainPoint(
                pain_point_id=f"pain_{len(pain_points) + 1:03d}",
                title=title,
                description=description,
                scope=scope,
                companies=companies,
                claim_ids=[claim.claim_id for claim in group],
                evidence=evidence,
                confidence=confidence,
            )
        )
    return pain_points
