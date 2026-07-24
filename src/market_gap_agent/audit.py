from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import COMPARISON_DIMENSIONS
from .models import FinalResult, ResearchAction
from .storage import DocumentStore
from .text import normalize_text


def audit_result(
    result: FinalResult,
    store: DocumentStore,
    markdown: str,
) -> list[str]:
    """Return deterministic acceptance errors; an empty list means the run passed."""
    errors: list[str] = []
    companies = [result.target.name, *(item.name for item in result.competitors)]
    normalized_companies = [name.casefold() for name in companies]
    if len(normalized_companies) != len(set(normalized_companies)):
        errors.append("target and competitor names are not unique")

    claim_ids = [claim.claim_id for claim in result.claims]
    if len(claim_ids) != len(set(claim_ids)):
        errors.append("claim IDs are not unique")
    evidence_ids = [
        evidence.evidence_id
        for claim in result.claims
        for evidence in claim.evidence
    ]
    if len(evidence_ids) != len(set(evidence_ids)):
        errors.append("evidence IDs are not unique")

    claim_companies = {claim.company.casefold() for claim in result.claims}
    for company in companies:
        if company.casefold() not in claim_companies:
            errors.append(f"no grounded claim was retained for {company}")
    unexpected_companies = claim_companies - set(normalized_companies)
    if unexpected_companies:
        errors.append(
            "claims reference unexpected companies: "
            + ", ".join(sorted(unexpected_companies))
        )

    for claim in result.claims:
        for evidence in claim.evidence:
            document = store.get(evidence.document_id)
            if document is None:
                errors.append(
                    f"{claim.claim_id} references missing document {evidence.document_id}"
                )
                continue
            if evidence.source_url != document.url:
                errors.append(
                    f"{claim.claim_id} evidence URL differs from its stored document"
                )
            if normalize_text(evidence.quote) not in normalize_text(document.text):
                errors.append(
                    f"{claim.claim_id} quote is absent from {evidence.document_id}"
                )

    valid_claim_ids = set(claim_ids)
    if result.strategy:
        referenced_ids = [
            *result.strategy.executive_thesis.claim_ids,
            *(
                claim_id
                for item in result.strategy.key_findings
                for claim_id in item.claim_ids
            ),
            *(
                claim_id
                for item in result.strategy.opportunities
                for claim_id in item.claim_ids
            ),
            *(
                claim_id
                for item in result.strategy.recommended_actions
                for claim_id in item.claim_ids
            ),
        ]
        invalid = sorted(set(referenced_ids) - valid_claim_ids)
        if invalid:
            errors.append(
                "strategy references unknown claims: " + ", ".join(invalid)
            )

    expected_cells = len(companies) * len(COMPARISON_DIMENSIONS)
    if len(result.comparison) != expected_cells:
        errors.append(
            f"comparison has {len(result.comparison)} cells; expected {expected_cells}"
        )

    for step in result.research_trace:
        query = (step.decision.query or "").casefold()
        if step.decision.action == ResearchAction.SEARCH_WEB and any(
            domain in query for domain in ("reddit.com", "linkedin.com")
        ):
            errors.append(
                f"restricted web query recorded for {step.company}: {query}"
            )

    required_sections = (
        "## Executive answer",
        "## Competitive matrix",
        "## Evidence coverage",
        "## Evidence appendix",
    )
    for section in required_sections:
        if section not in markdown:
            errors.append(f"Markdown section is missing: {section}")
    if '<a id="' in markdown:
        errors.append("Markdown contains raw HTML claim anchors")
    if any(marker in markdown for marker in ("â€", "Ã", "Â")):
        errors.append("Markdown contains likely mojibake")
    for claim_id in claim_ids:
        suffix = claim_id.rsplit("_", 1)[-1]
        try:
            label = f"C{int(suffix)}"
        except ValueError:
            label = claim_id.upper()
        if f"#### {label}" not in markdown:
            errors.append(f"Markdown evidence appendix is missing {label}")
    return errors


def audit_output(output_dir: Path, data_dir: Path) -> dict[str, object]:
    result = FinalResult.model_validate_json(
        (output_dir / "evidence.json").read_text(encoding="utf-8")
    )
    markdown = (output_dir / "competitive_brief.md").read_text(
        encoding="utf-8"
    )
    store = DocumentStore(data_dir / "evidence.db")
    try:
        errors = audit_result(result, store, markdown)
    finally:
        store.close()
    return {
        "run_id": result.run_id,
        "status": "passed" if not errors else "failed",
        "companies": [
            result.target.name,
            *(company.name for company in result.competitors),
        ],
        "claims": len(result.claims),
        "source_pages": len(
            {
                evidence.source_url
                for claim in result.claims
                for evidence in claim.evidence
            }
        ),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit a completed agent run")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    report = audit_output(args.output_dir, args.data_dir)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
