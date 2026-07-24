from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator

from .encoding import repair_mojibake


class CompanySeed(BaseModel):
    name: str = Field(min_length=1)
    url: HttpUrl | None = None
    description: str | None = None

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        return " ".join(value.split())


class AgentInput(BaseModel):
    company_name: str = Field(min_length=1)
    description: str | None = None
    company_url: HttpUrl | None = None
    competitors: list[str | CompanySeed] = Field(default_factory=list)
    desired_competitors: int = Field(default=4, ge=1, le=8)

    @field_validator("company_name")
    @classmethod
    def clean_company_name(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("competitors", mode="after")
    @classmethod
    def normalize_seeds(cls, values: list[str | CompanySeed]) -> list[CompanySeed]:
        return [CompanySeed(name=v) if isinstance(v, str) else v for v in values]


class CompanyProfile(BaseModel):
    name: str
    url: str | None = None
    domain: str | None = None
    description: str
    product_category: str = "unknown"
    target_users: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    profile_evidence_urls: list[str] = Field(default_factory=list)
    resolution_confidence: float = Field(default=0.0, ge=0, le=1)


class SourceDocument(BaseModel):
    document_id: str
    company: str
    platform: str
    source_type: str
    url: str
    title: str | None = None
    text: str
    published_at: datetime | None = None
    retrieved_at: datetime
    external_id: str | None = None
    content_hash: str
    query: str | None = None
    discovery_urls: list[str] = Field(default_factory=list)

    @field_validator("text", "title", mode="before")
    @classmethod
    def repair_source_encoding(cls, value: object) -> object:
        return repair_mojibake(value) if isinstance(value, str) else value


class SourceFailure(BaseModel):
    company: str
    platform: str
    query_or_url: str
    reason: str
    attempts: int = 1
    status: Literal["empty", "blocked", "rate_limited", "unreachable", "invalid"]


class ClaimDimension(StrEnum):
    FEATURES = "features"
    PRICING = "pricing"
    UX = "ux"
    SUPPORT = "support"
    POSITIONING = "positioning"
    PERFORMANCE = "performance"
    INTEGRATIONS = "integrations"
    AUTOMATION = "automation"
    OTHER = "other"


class ResearchAction(StrEnum):
    SEARCH_REDDIT = "search_reddit"
    SEARCH_HACKER_NEWS = "search_hacker_news"
    SEARCH_WEB = "search_web"
    FINISH = "finish_research"


class EvidenceCoverage(BaseModel):
    document_count: int = 0
    dimensions_present: list[ClaimDimension] = Field(default_factory=list)
    missing_core_dimensions: list[ClaimDimension] = Field(default_factory=list)
    sentiments_present: list[str] = Field(default_factory=list)
    source_platforms: list[str] = Field(default_factory=list)
    has_community_evidence: bool = False
    has_negative_evidence: bool = False


class ResearchDecision(BaseModel):
    evidence_goal: str = Field(min_length=3)
    action: ResearchAction
    query: str | None = None
    reason_summary: str = Field(min_length=3)
    expected_dimension: ClaimDimension | None = None

    @model_validator(mode="after")
    def search_actions_require_query(self) -> "ResearchDecision":
        if self.action != ResearchAction.FINISH and not self.query:
            raise ValueError("Search actions require a query")
        return self


class ResearchObservation(BaseModel):
    status: Literal["success", "empty", "blocked", "rate_limited", "unreachable", "skipped"]
    documents_found: int = 0
    claims_found: int = 0
    failure_reasons: list[str] = Field(default_factory=list)


class ResearchTraceStep(BaseModel):
    company: str
    step: int
    decision: ResearchDecision
    observation: ResearchObservation


class Evidence(BaseModel):
    evidence_id: str
    quote: str = Field(min_length=3)
    document_id: str
    source_url: str
    platform: str
    published_at: datetime | None = None

    @field_validator("quote", mode="before")
    @classmethod
    def repair_quote_encoding(cls, value: object) -> object:
        return repair_mojibake(value) if isinstance(value, str) else value


class Claim(BaseModel):
    claim_id: str
    company: str
    dimension: ClaimDimension
    claim: str
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    evidence: list[Evidence] = Field(min_length=1)
    confidence: float = Field(default=0.5, ge=0, le=1)

    @field_validator("claim", mode="before")
    @classmethod
    def repair_claim_encoding(cls, value: object) -> object:
        return repair_mojibake(value) if isinstance(value, str) else value


class ClaimExtraction(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


class CompetitorCandidate(BaseModel):
    name: str
    url: str | None = None
    description: str
    relationship_quote: str
    source_url: str
    category_similarity: float = Field(ge=0, le=1)
    target_user_similarity: float = Field(ge=0, le=1)
    capability_overlap: float = Field(ge=0, le=1)
    directness: float = Field(ge=0, le=1)

    @property
    def relevance_score(self) -> float:
        return round(
            (
                self.category_similarity
                + self.target_user_similarity
                + self.capability_overlap
                + self.directness
            )
            / 4,
            3,
        )


class CandidateExtraction(BaseModel):
    candidates: list[CompetitorCandidate] = Field(default_factory=list)


class PainPoint(BaseModel):
    pain_point_id: str
    title: str
    description: str
    scope: Literal["company_specific", "domain_wide"]
    companies: list[str]
    claim_ids: list[str]
    evidence: list[Evidence]
    confidence: float = Field(ge=0, le=1)


class PainPointExtraction(BaseModel):
    pain_points: list[PainPoint] = Field(default_factory=list)


class ProfileExtraction(BaseModel):
    name: str
    url: str | None = None
    domain: str | None = None
    description: str
    product_category: str
    target_users: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    supporting_document_ids: list[str] = Field(default_factory=list)
    resolution_confidence: float = Field(ge=0, le=1)


class Conflict(BaseModel):
    conflict_id: str
    company: str
    dimension: ClaimDimension
    positive_claim_ids: list[str]
    negative_claim_ids: list[str]


class ComparisonAssessment(StrEnum):
    DEMONSTRATED_STRENGTH = "demonstrated strength"
    POSITIVE_EVIDENCE = "positive evidence"
    MIXED_EVIDENCE = "mixed evidence"
    OBSERVED_CONCERN = "observed concern"
    LIMITED_EVIDENCE = "limited evidence"
    NO_EVIDENCE = "no collected evidence"


class ComparisonCell(BaseModel):
    company: str
    dimension: ClaimDimension
    assessment: ComparisonAssessment
    summary: str
    claim_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)


class StrategicStatement(BaseModel):
    title: str
    finding: str
    implication: str
    claim_ids: list[str] = Field(min_length=1)
    confidence: Literal["high", "medium", "low"] = "medium"


class StrategicOpportunity(BaseModel):
    priority: int = Field(ge=1, le=5)
    title: str
    rationale: str
    potential_impact: Literal["high", "medium", "low"]
    evidence_strength: Literal["high", "medium", "low"]
    next_step: str
    claim_ids: list[str] = Field(min_length=1)


class RecommendedAction(BaseModel):
    horizon: Literal["30 days", "60 days", "90 days"]
    action: str
    rationale: str
    claim_ids: list[str] = Field(min_length=1)


class StrategicSynthesis(BaseModel):
    executive_thesis: StrategicStatement
    key_findings: list[StrategicStatement] = Field(default_factory=list)
    opportunities: list[StrategicOpportunity] = Field(default_factory=list)
    recommended_actions: list[RecommendedAction] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)


class CompanyResearchResult(BaseModel):
    company: CompanyProfile
    document_ids: list[str]
    claims: list[Claim]
    failures: list[SourceFailure]
    source_platforms: list[str]
    research_trace: list[ResearchTraceStep] = Field(default_factory=list)


class FinalResult(BaseModel):
    run_id: str
    target: CompanyProfile
    competitors: list[CompanyProfile]
    claims: list[Claim]
    pain_points: list[PainPoint]
    conflicts: list[Conflict]
    comparison: list[ComparisonCell] = Field(default_factory=list)
    strategy: StrategicSynthesis | None = None
    failures: list[SourceFailure]
    research_trace: list[ResearchTraceStep] = Field(default_factory=list)
    generated_at: datetime

    @model_validator(mode="after")
    def evidence_is_present(self) -> "FinalResult":
        if any(not claim.evidence for claim in self.claims):
            raise ValueError("All claims must contain evidence")
        return self
