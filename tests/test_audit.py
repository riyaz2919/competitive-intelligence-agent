from datetime import UTC, datetime

from market_gap_agent.analysis import build_comparison
from market_gap_agent.audit import audit_result
from market_gap_agent.models import (
    Claim,
    ClaimDimension,
    CompanyProfile,
    Evidence,
    FinalResult,
    StrategicStatement,
    StrategicSynthesis,
    SourceDocument,
)
from market_gap_agent.report import render_markdown
from market_gap_agent.storage import DocumentStore
from market_gap_agent.text import text_hash


def _auditable_result(tmp_path):
    text = "Acme provides workflow automation."
    document = SourceDocument(
        document_id="doc_1",
        company="Acme",
        platform="acme.example",
        source_type="web_page",
        url="https://acme.example",
        text=text,
        retrieved_at=datetime.now(UTC),
        content_hash=text_hash(text),
    )
    evidence = Evidence(
        evidence_id="ev_0001_01",
        quote=text,
        document_id=document.document_id,
        source_url=document.url,
        platform=document.platform,
    )
    claim = Claim(
        claim_id="claim_0001",
        company="Acme",
        dimension=ClaimDimension.AUTOMATION,
        claim=text,
        sentiment="positive",
        evidence=[evidence],
        confidence=0.9,
    )
    company = CompanyProfile(name="Acme", description="Workflow product")
    strategy = StrategicSynthesis(
        executive_thesis=StrategicStatement(
            title="Automation position",
            finding=text,
            implication="Validate customer value.",
            claim_ids=[claim.claim_id],
        )
    )
    result = FinalResult(
        run_id="audit",
        target=company,
        competitors=[],
        claims=[claim],
        pain_points=[],
        conflicts=[],
        comparison=build_comparison([company], [claim]),
        strategy=strategy,
        failures=[],
        generated_at=datetime.now(UTC),
    )
    store = DocumentStore(tmp_path / "evidence.db")
    store.put_many([document])
    return result, store


def test_audit_accepts_grounded_complete_output(tmp_path):
    result, store = _auditable_result(tmp_path)
    try:
        errors = audit_result(result, store, render_markdown(result))
    finally:
        store.close()

    assert errors == []


def test_audit_rejects_missing_document_and_raw_anchor(tmp_path):
    result, store = _auditable_result(tmp_path)
    result.claims[0].evidence[0].document_id = "missing"
    markdown = render_markdown(result) + '\n<a id="claim_0001"></a>'
    try:
        errors = audit_result(result, store, markdown)
    finally:
        store.close()

    assert any("missing document" in error for error in errors)
    assert "Markdown contains raw HTML claim anchors" in errors
