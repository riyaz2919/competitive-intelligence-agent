from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .models import Claim, Conflict, Evidence, SourceDocument


TRACKING_KEYS = {
    "fbclid",
    "gclid",
    "ref",
    "source",
    "utm_campaign",
    "utm_content",
    "utm_medium",
    "utm_source",
    "utm_term",
}
TOKEN_RE = re.compile(r"[a-z0-9]+")
SPACE_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    return SPACE_RE.sub(" ", value.casefold()).strip()


def text_hash(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def canonicalize_url(url: str) -> str:
    parts = urlsplit(url)
    query = urlencode(
        sorted((k, v) for k, v in parse_qsl(parts.query) if k.casefold() not in TRACKING_KEYS)
    )
    return urlunsplit(
        (parts.scheme.casefold(), parts.netloc.casefold(), parts.path.rstrip("/"), query, "")
    )


def _merge_document(kept: SourceDocument, duplicate: SourceDocument) -> SourceDocument:
    kept.discovery_urls = sorted(
        set(kept.discovery_urls + duplicate.discovery_urls + [duplicate.url])
    )
    return kept


def deduplicate_documents(
    documents: list[SourceDocument], near_threshold: float = 0.96
) -> list[SourceDocument]:
    kept: list[SourceDocument] = []
    by_key: dict[str, SourceDocument] = {}
    for document in documents:
        keys = [canonicalize_url(document.url), document.content_hash]
        if document.external_id:
            keys.append(f"{document.platform}:{document.external_id}")
        duplicate = next((by_key[key] for key in keys if key in by_key), None)
        if duplicate is None:
            duplicate = next(
                (
                    existing
                    for existing in kept
                    if existing.company.casefold() == document.company.casefold()
                    and SequenceMatcher(
                        None, normalize_text(existing.text), normalize_text(document.text)
                    ).ratio()
                    >= near_threshold
                ),
                None,
            )
        if duplicate:
            _merge_document(duplicate, document)
            continue
        kept.append(document)
        for key in keys:
            by_key[key] = document
    return kept


def _tokens(value: str) -> set[str]:
    stop = {"a", "an", "and", "are", "for", "is", "it", "of", "the", "to", "with"}
    return {token for token in TOKEN_RE.findall(value.casefold()) if token not in stop}


def claim_similarity(left: Claim, right: Claim) -> float:
    a, b = _tokens(left.claim), _tokens(right.claim)
    return len(a & b) / len(a | b) if a | b else 1.0


def deduplicate_claims(claims: list[Claim], threshold: float = 0.58) -> list[Claim]:
    kept: list[Claim] = []
    for claim in claims:
        match = next(
            (
                existing
                for existing in kept
                if existing.company.casefold() == claim.company.casefold()
                and existing.dimension == claim.dimension
                and existing.sentiment == claim.sentiment
                and claim_similarity(existing, claim) >= threshold
            ),
            None,
        )
        if not match:
            kept.append(claim)
            continue
        evidence_by_id: dict[str, Evidence] = {item.evidence_id: item for item in match.evidence}
        evidence_by_id.update({item.evidence_id: item for item in claim.evidence})
        match.evidence = list(evidence_by_id.values())
        match.confidence = max(match.confidence, claim.confidence)
    return kept


def detect_conflicts(claims: list[Claim]) -> list[Conflict]:
    conflicts: list[Conflict] = []
    grouped: dict[tuple[str, object], list[Claim]] = {}
    for claim in claims:
        grouped.setdefault((claim.company.casefold(), claim.dimension), []).append(claim)
    for (_, dimension), group in grouped.items():
        positive = [c for c in group if c.sentiment == "positive"]
        negative = [c for c in group if c.sentiment == "negative"]
        if not positive or not negative:
            continue
        conflicts.append(
            Conflict(
                conflict_id=f"conflict_{len(conflicts) + 1:03d}",
                company=group[0].company,
                dimension=dimension,
                positive_claim_ids=[c.claim_id for c in positive],
                negative_claim_ids=[c.claim_id for c in negative],
            )
        )
    return conflicts
