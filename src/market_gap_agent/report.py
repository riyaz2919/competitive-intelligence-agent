from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .models import Claim, ClaimDimension, FinalResult
from .storage import write_json


def write_reports(result: FinalResult, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "evidence.json"
    markdown_path = output_dir / "competitive_brief.md"
    write_json(json_path, result)
    markdown_path.write_text(render_markdown(result), encoding="utf-8")
    return markdown_path, json_path


def render_markdown(result: FinalResult) -> str:
    companies = [result.target, *result.competitors]
    claims_by_company: dict[str, list] = defaultdict(list)
    for claim in result.claims:
        claims_by_company[claim.company].append(claim)
    strategy = result.strategy

    lines = [
        "# Competitive Intelligence & Market Gap Brief",
        "",
        f"**Decision scope:** {result.target.name} versus {', '.join(c.name for c in result.competitors)}  ",
        f"**Generated:** {result.generated_at.isoformat()}  ",
        f"**Evidence base:** {len(result.claims)} grounded claims across "
        f"{len({e.source_url for c in result.claims for e in c.evidence})} source pages",
        "",
        "## Executive answer",
        "",
    ]
    if strategy:
        thesis = strategy.executive_thesis
        lines.extend(
            [
                f"### {thesis.title}",
                "",
                f"**Finding.** {thesis.finding} {_refs(thesis.claim_ids)}",
                "",
                f"**Implication.** {thesis.implication}",
                "",
            ]
        )
        if strategy.key_findings:
            lines.extend(["### What leadership should take away", ""])
            for item in strategy.key_findings:
                lines.append(
                    f"- **{item.title}:** {item.finding} **So what:** {item.implication} "
                    f"{_refs(item.claim_ids)}"
                )
            lines.append("")
    else:
        lines.extend(["The evidence base was insufficient for a grounded strategic synthesis.", ""])

    lines.extend(["## Market landscape", ""])
    for company in companies:
        role = "Target" if company.name == result.target.name else "Competitor"
        lines.append(
            f"- **{company.name} ({role}):** {_clean(company.description)} "
            f"Category: {_clean(company.product_category)}."
        )

    lines.extend(
        [
            "",
            "## Competitive matrix",
            "",
            "This matrix compares what the collected evidence actually establishes. "
            "\"Not established\" means the research did not find sufficient evidence; it does not mean "
            "the capability is absent.",
            "",
        ]
    )
    header = [
        "Company",
        "Positioning",
        "Capability differentiation",
        "Commercial signal",
        "User and service signal",
        "Observed concern",
    ]
    lines.append("| " + " | ".join(_cell(item) for item in header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for company in companies:
        company_claims = claims_by_company.get(company.name, [])
        row = [
            company.name,
            _claim_cell(company_claims, {ClaimDimension.POSITIONING}),
            _claim_cell(
                company_claims,
                {
                    ClaimDimension.FEATURES,
                    ClaimDimension.AUTOMATION,
                    ClaimDimension.INTEGRATIONS,
                },
                excluded_sentiments={"negative", "mixed"},
            ),
            _claim_cell(
                company_claims,
                {ClaimDimension.PRICING},
                excluded_sentiments={"negative", "mixed"},
            ),
            _claim_cell(
                company_claims,
                {
                    ClaimDimension.UX,
                    ClaimDimension.SUPPORT,
                    ClaimDimension.PERFORMANCE,
                },
                excluded_sentiments={"negative", "mixed"},
            ),
            _claim_cell(
                company_claims,
                set(ClaimDimension),
                included_sentiments={"negative", "mixed"},
            ),
        ]
        lines.append("| " + " | ".join(_cell(item) for item in row) + " |")

    lines.extend(["## Customer pain points", ""])
    if not result.pain_points:
        lines.extend(["No defensible pain point was found in the collected evidence.", ""])
    for point in result.pain_points:
        scope = "Cross-market" if point.scope == "domain_wide" else "Company-specific"
        lines.append(
            f"- **{point.title} ({scope}):** {point.description} {_refs(point.claim_ids)}"
        )
    lines.append("")

    lines.extend(["## Prioritized opportunities", ""])
    if strategy and strategy.opportunities:
        lines.extend(
            [
                "| Priority | Opportunity | Why it matters | Impact | Evidence | Next validation |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in sorted(strategy.opportunities, key=lambda value: value.priority):
            lines.append(
                "| "
                + " | ".join(
                    _cell(value)
                    for value in (
                        item.priority,
                        item.title,
                        f"{item.rationale} {_refs(item.claim_ids)}",
                        item.potential_impact.title(),
                        item.evidence_strength.title(),
                        item.next_step,
                    )
                )
                + " |"
            )
    else:
        lines.append("No grounded opportunity was strong enough to prioritize.")

    lines.extend(["", "## 30 / 60 / 90-day actions", ""])
    if strategy and strategy.recommended_actions:
        for item in strategy.recommended_actions:
            lines.append(
                f"- **{item.horizon}:** {_sentence(item.action)} "
                f"{_sentence(item.rationale)} {_refs(item.claim_ids)}"
            )
    else:
        lines.append("- Validate the evidence gaps before committing product or go-to-market resources.")

    lines.extend(["", "## Evidence gaps and decision guardrails", ""])
    gaps = strategy.evidence_gaps if strategy else []
    for gap in gaps:
        lines.append(f"- {gap}")
    if not gaps:
        lines.append("- Evidence coverage varies by company and dimension.")
    lines.append("- 'No collected evidence' means unknown, not absent or inferior.")
    lines.append("- Company pages support advertised capability claims; community posts are individual views.")

    if result.conflicts:
        lines.extend(["", "## Conflicting viewpoints", ""])
        for conflict in result.conflicts:
            lines.append(
                f"- **{conflict.company} / {conflict.dimension.value}:** positive evidence "
                f"{_refs(conflict.positive_claim_ids)} conflicts with concern evidence "
                f"{_refs(conflict.negative_claim_ids)}."
            )

    lines.extend(["", "## Evidence coverage", ""])
    lines.extend(
        [
            "This table shows research depth separately from the competitive conclusions above.",
            "",
            "| Company | Grounded claims | Source pages | Community claims | Dimensions covered |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for company in companies:
        company_claims = claims_by_company.get(company.name, [])
        source_pages = {
            evidence.source_url for claim in company_claims for evidence in claim.evidence
        }
        community_claims = sum(
            any(
                evidence.platform in {"reddit", "hacker_news"}
                for evidence in claim.evidence
            )
            for claim in company_claims
        )
        dimensions = {claim.dimension for claim in company_claims}
        lines.append(
            f"| {_cell(company.name)} | {len(company_claims)} | {len(source_pages)} | "
            f"{community_claims} | {len(dimensions)} |"
        )

    lines.extend(["", "## Evidence appendix", ""])
    for company in companies:
        lines.extend([f"### {company.name}", ""])
        company_claims = claims_by_company.get(company.name, [])
        if not company_claims:
            lines.extend(["Insufficient discoverable evidence.", ""])
            continue
        for claim in company_claims:
            label = _ref_label(claim.claim_id)
            lines.extend(
                [
                    f"#### {label}",
                    "",
                    f"**{claim.company} - {claim.dimension.value} / {claim.sentiment}.** "
                    f"{_sentence(claim.claim)} _(confidence {claim.confidence:.2f})_",
                ]
            )
            for evidence in claim.evidence:
                quote = _clean(evidence.quote)
                lines.append(f'- "{quote}" - [{evidence.platform}]({evidence.source_url})')
            lines.append("")
        lines.append("")

    if result.research_trace:
        lines.extend(["## Agent research log", ""])
        for step in result.research_trace:
            query = f" Query: `{step.decision.query}`." if step.decision.query else ""
            lines.append(
                f"- **{step.company}, step {step.step}:** `{step.decision.action.value}` - "
                f"{step.decision.reason_summary.rstrip('.')}.{query} Result: "
                f"{step.observation.status}; {step.observation.documents_found} new document(s), "
                f"{step.observation.claims_found} grounded claim(s)."
            )

    if result.failures:
        lines.extend(["", "## Source limitations", ""])
        for failure in result.failures:
            lines.append(
                f"- {failure.company} / {failure.platform}: {failure.status} after "
                f"{failure.attempts} attempt(s) - {failure.reason}"
            )

    lines.extend(
        [
            "",
            "## Method",
            "",
            "The agent verifies every evidence quote against its stored source document, deduplicates "
            "documents and claims, labels conflicts, and validates all strategic claim references. "
            "Blocked, empty, and rate-limited sources are logged and excluded without fabrication.",
            "",
        ]
    )
    return "\n".join(lines)


def _refs(claim_ids: list[str]) -> str:
    return " ".join(
        f"[{_ref_label(claim_id)}](#{_ref_label(claim_id).casefold()})"
        for claim_id in claim_ids
    )


def _clean(value: str) -> str:
    return " ".join(str(value).split())


def _cell(value: object) -> str:
    return _clean(str(value)).replace("|", "\\|")


def _ref_label(claim_id: str) -> str:
    suffix = claim_id.rsplit("_", 1)[-1]
    try:
        return f"C{int(suffix)}"
    except ValueError:
        return claim_id.upper()


def _sentence(value: str) -> str:
    cleaned = _clean(value).rstrip(". ")
    return f"{cleaned}." if cleaned else ""


def _claim_cell(
    claims: list[Claim],
    dimensions: set[ClaimDimension],
    included_sentiments: set[str] | None = None,
    excluded_sentiments: set[str] | None = None,
) -> str:
    matching = [
        claim
        for claim in claims
        if claim.dimension in dimensions
        and (
            included_sentiments is None
            or claim.sentiment in included_sentiments
        )
        and (
            excluded_sentiments is None
            or claim.sentiment not in excluded_sentiments
        )
    ]
    if not matching:
        return "Not established"
    selected = matching[:2]
    return " ".join(
        f"{_sentence(claim.claim)} {_refs([claim.claim_id])}" for claim in selected
    )
