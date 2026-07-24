from __future__ import annotations

import asyncio
import operator
import re
import uuid
from datetime import UTC, datetime
from typing import Annotated, TypedDict
from urllib.parse import urlsplit

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .analysis import (
    build_comparison,
    build_fallback_strategy,
    build_pain_points,
    validate_strategy,
)
from .config import Settings
from .llm import IntelligenceLLM, _safe_research_query
from .models import (
    AgentInput,
    Claim,
    ClaimDimension,
    CompanyProfile,
    CompanyResearchResult,
    CompanySeed,
    EvidenceCoverage,
    Evidence,
    FinalResult,
    ResearchAction,
    ResearchDecision,
    ResearchObservation,
    ResearchTraceStep,
    SourceDocument,
    SourceFailure,
)
from .progress import get_progress_logger
from .report import write_reports
from .sources.base import SourceAdapter, SourceResult
from .sources.crawl4ai_source import Crawl4AIWebSource
from .sources.hackernews import HackerNewsSource
from .sources.reddit import RedditSource
from .storage import DocumentStore
from .text import deduplicate_claims, deduplicate_documents, detect_conflicts

logger = get_progress_logger()


class GraphState(TypedDict, total=False):
    run_id: str
    input: AgentInput
    target: CompanyProfile
    competitor_seeds: list[CompanySeed]
    companies: list[CompanyProfile]
    job: CompanyProfile
    initial_document_ids: list[str]
    company_results: Annotated[list[CompanyResearchResult], operator.add]
    failures: Annotated[list[SourceFailure], operator.add]
    final_result: FinalResult
    output_paths: list[str]


class AgentServices:
    def __init__(
        self,
        settings: Settings,
        llm: IntelligenceLLM | None = None,
        sources: list[SourceAdapter] | None = None,
        store: DocumentStore | None = None,
    ):
        self.settings = settings
        self.llm = llm or IntelligenceLLM(settings)
        self.sources = sources or [
            RedditSource(settings),
            HackerNewsSource(settings),
            Crawl4AIWebSource(settings),
        ]
        self.store = store or DocumentStore(settings.data_dir / "evidence.db")

    async def collect(self, company: CompanyProfile) -> SourceResult:
        results = await asyncio.gather(
            *(source.collect(company) for source in self.sources), return_exceptions=True
        )
        documents = []
        failures = []
        for source, result in zip(self.sources, results, strict=True):
            if isinstance(result, Exception):
                failures.append(
                    SourceFailure(
                        company=company.name,
                        platform=source.platform,
                        query_or_url=company.url or company.name,
                        reason=type(result).__name__,
                        attempts=1,
                        status="unreachable",
                    )
                )
            else:
                documents.extend(result.documents)
                failures.extend(result.failures)
        documents = deduplicate_documents(documents)
        self.store.put_many(documents)
        return SourceResult(documents=documents, failures=failures)

    async def collect_action(
        self, company: CompanyProfile, decision: ResearchDecision
    ) -> SourceResult:
        decision.query = _safe_research_query(company, decision)
        platform_by_action = {
            ResearchAction.SEARCH_REDDIT: "reddit",
            ResearchAction.SEARCH_HACKER_NEWS: "hacker_news",
            ResearchAction.SEARCH_WEB: "web",
        }
        platform = platform_by_action.get(decision.action)
        source = next(
            (candidate for candidate in self.sources if candidate.platform == platform), None
        )
        if source is None or not decision.query:
            return SourceResult(
                failures=[
                    SourceFailure(
                        company=company.name,
                        platform=platform or "research_agent",
                        query_or_url=decision.query or decision.action.value,
                        reason="selected research tool is not configured",
                        attempts=1,
                        status="invalid",
                    )
                ]
            )
        try:
            result = await source.collect(company, query=decision.query)
        except Exception as exc:
            result = SourceResult(
                failures=[
                    SourceFailure(
                        company=company.name,
                        platform=platform,
                        query_or_url=decision.query,
                        reason=type(exc).__name__,
                        attempts=1,
                        status="unreachable",
                    )
                ]
            )
        result.documents = deduplicate_documents(result.documents)
        self.store.put_many(result.documents)
        return result


async def run_reasoning_loop(
    services: AgentServices,
    company: CompanyProfile,
    documents: list[SourceDocument],
    claims: list[Claim],
    failures: list[SourceFailure],
) -> tuple[list[SourceDocument], list[Claim], list[SourceFailure], list[ResearchTraceStep]]:
    trace: list[ResearchTraceStep] = []
    if not services.settings.enable_reasoning_loop or services.settings.max_research_rounds == 0:
        return documents, claims, failures, trace
    planner = getattr(services.llm, "plan_research", None)
    if planner is None:
        return documents, claims, failures, trace

    for round_index in range(1, services.settings.max_research_rounds + 1):
        coverage = _build_coverage(documents, claims)
        allowed_actions = _allowed_actions(services.sources, failures, trace)
        try:
            decision = await planner(
                company,
                coverage,
                claims,
                failures,
                trace,
                allowed_actions,
                services.settings.max_research_rounds - round_index + 1,
            )
        except Exception as exc:
            logger.warning(
                "[%s] Reasoning planner unavailable | round=%d | error=%s",
                company.name,
                round_index,
                type(exc).__name__,
            )
            decision = ResearchDecision(
                evidence_goal="Complete baseline research safely",
                action=ResearchAction.FINISH,
                reason_summary=f"Planner unavailable: {type(exc).__name__}",
            )
            trace.append(
                ResearchTraceStep(
                    company=company.name,
                    step=round_index,
                    decision=decision,
                    observation=ResearchObservation(
                        status="unreachable",
                        failure_reasons=[type(exc).__name__],
                    ),
                )
            )
            break

        if decision.action == ResearchAction.FINISH:
            logger.info(
                "[%s] Reasoning complete | round=%d | action=finish",
                company.name,
                round_index,
            )
            trace.append(
                ResearchTraceStep(
                    company=company.name,
                    step=round_index,
                    decision=decision,
                    observation=ResearchObservation(status="skipped"),
                )
            )
            break

        logger.info(
            "[%s] Reasoning action | round=%d | action=%s | goal=%s",
            company.name,
            round_index,
            decision.action.value,
            decision.evidence_goal,
        )
        prior_queries = {
            (step.decision.action, (step.decision.query or "").casefold()) for step in trace
        }
        if (decision.action, (decision.query or "").casefold()) in prior_queries:
            decision = ResearchDecision(
                evidence_goal="Avoid duplicate collection",
                action=ResearchAction.FINISH,
                reason_summary="Planner repeated an earlier action and query",
            )
            trace.append(
                ResearchTraceStep(
                    company=company.name,
                    step=round_index,
                    decision=decision,
                    observation=ResearchObservation(status="skipped"),
                )
            )
            break

        action_result = await services.collect_action(company, decision)
        known_ids = {document.document_id for document in documents}
        combined_documents = deduplicate_documents([*documents, *action_result.documents])
        new_documents = [
            document for document in combined_documents if document.document_id not in known_ids
        ]
        new_claims: list[Claim] = []
        if new_documents:
            try:
                new_claims = await services.llm.extract_claims(
                    company, new_documents
                )
            except Exception as exc:
                action_result.failures.append(
                    _llm_failure(company.name, "follow-up claim extraction", exc)
                )
        documents = combined_documents
        claims = deduplicate_claims([*claims, *new_claims])
        failures.extend(action_result.failures)
        trace.append(
            ResearchTraceStep(
                company=company.name,
                step=round_index,
                decision=decision,
                observation=_build_observation(action_result, len(new_documents), len(new_claims)),
            )
        )
        logger.info(
            "[%s] Reasoning observation | round=%d | new_documents=%d | "
            "new_claims=%d | failures=%d",
            company.name,
            round_index,
            len(new_documents),
            len(new_claims),
            len(action_result.failures),
        )
    return documents, claims, failures, trace


def _build_coverage(
    documents: list[SourceDocument], claims: list[Claim]
) -> EvidenceCoverage:
    dimensions = sorted({claim.dimension for claim in claims}, key=lambda item: item.value)
    core_dimensions = {
        ClaimDimension.FEATURES,
        ClaimDimension.PRICING,
        ClaimDimension.UX,
        ClaimDimension.SUPPORT,
        ClaimDimension.POSITIONING,
    }
    community_platforms = {"reddit", "hacker_news"}
    return EvidenceCoverage(
        document_count=len(documents),
        dimensions_present=dimensions,
        missing_core_dimensions=sorted(core_dimensions - set(dimensions), key=lambda item: item.value),
        sentiments_present=sorted({claim.sentiment for claim in claims}),
        source_platforms=sorted({document.platform for document in documents}),
        has_community_evidence=any(
            document.platform in community_platforms for document in documents
        ),
        has_negative_evidence=any(
            claim.sentiment in {"negative", "mixed"} for claim in claims
        ),
    )


def _allowed_actions(
    sources: list[SourceAdapter],
    failures: list[SourceFailure],
    trace: list[ResearchTraceStep],
) -> list[ResearchAction]:
    platform_by_action = {
        ResearchAction.SEARCH_REDDIT: "reddit",
        ResearchAction.SEARCH_HACKER_NEWS: "hacker_news",
        ResearchAction.SEARCH_WEB: "web",
    }
    configured = {source.platform for source in sources}
    unavailable = {
        failure.platform
        for failure in failures
        if failure.status in {"blocked", "rate_limited"}
    }
    allowed = [
        action
        for action, platform in platform_by_action.items()
        if platform in configured and platform not in unavailable
    ]
    return [*allowed, ResearchAction.FINISH]


def _build_observation(
    result: SourceResult, document_count: int, claim_count: int
) -> ResearchObservation:
    if document_count:
        status = "success"
    elif result.failures:
        status = result.failures[0].status
    else:
        status = "empty"
    return ResearchObservation(
        status=status,
        documents_found=document_count,
        claims_found=claim_count,
        failure_reasons=[failure.reason for failure in result.failures],
    )


def _competitor_discovery_queries(target: CompanyProfile) -> list[str]:
    resolved_host = urlsplit(target.url).netloc if target.url else ""
    identity = target.domain or resolved_host or target.name
    category = (
        target.product_category
        if target.product_category.casefold() != "unknown"
        else " ".join(target.description.split()[:12]) or "software"
    )
    return [
        f"{identity} alternatives competitors {category}",
        f'best {category} alternatives to "{target.name}"',
    ]


def _fallback_grounded_identity_claim(
    company: CompanyProfile, documents: list[SourceDocument]
) -> Claim | None:
    """Create a neutral claim only from an explicit company/product line."""
    company_host = urlsplit(company.url).netloc.casefold() if company.url else ""
    keywords = {
        "software",
        "platform",
        "project",
        "product",
        "management",
        "workflow",
        "issue",
        "team",
        "work",
    }
    ranked_documents = sorted(
        documents,
        key=lambda document: (
            urlsplit(document.url).netloc.casefold() != company_host,
            document.source_type != "web_page",
            document.platform in {"hacker_news", "reddit"},
        ),
    )
    for document in ranked_documents:
        for raw_line in document.text.splitlines():
            quote = " ".join(raw_line.strip().split())
            lowered = quote.casefold()
            visible_text = re.sub(r"https?://[^)\s]+", "", lowered)
            if not 20 <= len(quote) <= 300:
                continue
            if re.fullmatch(r"[*\s-]*\[[^]]+\]\([^)]+\)", quote):
                continue
            if company.name.casefold() not in visible_text:
                continue
            if visible_text.strip("#*[]()- ") in {"skip to content", "sign in", "log in"}:
                continue
            if not any(keyword in visible_text for keyword in keywords):
                continue
            description = quote.lstrip("#*- ").strip()
            return Claim(
                claim_id="fallback_identity",
                company=company.name,
                dimension=ClaimDimension.POSITIONING,
                claim=f"Source material describes {company.name} as: {description}",
                sentiment="neutral",
                evidence=[
                    Evidence(
                        evidence_id="fallback_identity_evidence",
                        quote=quote,
                        document_id=document.document_id,
                        source_url=document.url,
                        platform=document.platform,
                        published_at=document.published_at,
                    )
                ],
                confidence=0.55,
            )
    return None


def build_graph(services: AgentServices):
    async def validate_input(state: GraphState) -> GraphState:
        agent_input = state["input"]
        seen = {agent_input.company_name.casefold()}
        seeds: list[CompanySeed] = []
        failures: list[SourceFailure] = []
        for raw_seed in agent_input.competitors:
            seed = raw_seed if isinstance(raw_seed, CompanySeed) else CompanySeed(name=raw_seed)
            key = seed.name.casefold()
            if key in seen:
                failures.append(
                    SourceFailure(
                        company=seed.name,
                        platform="intake",
                        query_or_url=seed.name,
                        reason="duplicate of target or another seed",
                        attempts=1,
                        status="invalid",
                    )
                )
                continue
            seen.add(key)
            seeds.append(seed)
        logger.info(
            "Input validated | target=%s | competitor_seeds=%d/%d | rejected=%d",
            agent_input.company_name,
            len(seeds[: agent_input.desired_competitors]),
            agent_input.desired_competitors,
            len(failures),
        )
        return {
            "run_id": state.get("run_id") or uuid.uuid4().hex[:12],
            "competitor_seeds": seeds[: agent_input.desired_competitors],
            "failures": failures,
            "company_results": [],
        }

    async def enrich_target(state: GraphState) -> GraphState:
        agent_input = state["input"]
        logger.info("Target enrichment started | target=%s", agent_input.company_name)
        seed = CompanySeed(
            name=agent_input.company_name,
            url=agent_input.company_url,
            description=agent_input.description,
        )
        provisional = CompanyProfile(
            name=seed.name,
            url=str(seed.url) if seed.url else None,
            domain=seed.url.host if seed.url else None,
            description=seed.description or "Description pending evidence-backed enrichment",
            product_category="unknown",
        )
        collected = await services.collect(provisional)
        if not collected.documents and not seed.description:
            raise RuntimeError(
                "Target name could not be enriched because all discovery sources were unavailable. "
                "Supply a description or retry with network access."
            )
        target = await services.llm.resolve_profile(seed, collected.documents)
        if (
            not agent_input.description
            and not agent_input.company_url
            and not target.url
            and not target.domain
        ):
            raise RuntimeError(
                "Target identity remains ambiguous after public research. "
                "Supply a company URL or one-sentence description."
            )
        logger.info(
            "Target resolved | target=%s | category=%s | documents=%d | failures=%d",
            target.name,
            target.product_category,
            len(collected.documents),
            len(collected.failures),
        )
        return {
            "target": target,
            "initial_document_ids": [document.document_id for document in collected.documents],
            "failures": collected.failures,
        }

    def route_competitor_intake(state: GraphState) -> str:
        desired = state["input"].desired_competitors
        route = (
            "discover_competitors"
            if len(state["competitor_seeds"]) < desired
            else "prepare_research"
        )
        logger.info(
            "Competitor routing | route=%s | supplied=%d | desired=%d",
            route,
            len(state["competitor_seeds"]),
            desired,
        )
        return route

    async def discover_competitors(state: GraphState) -> GraphState:
        target = state["target"]
        existing = state["competitor_seeds"]
        logger.info(
            "Competitor discovery started | target=%s | existing=%d",
            target.name,
            len(existing),
        )
        documents = services.store.get_many(state.get("initial_document_ids", []))
        discovery_failures: list[SourceFailure] = []
        web_source = next(
            (source for source in services.sources if source.platform == "web"), None
        )
        if web_source is not None:
            for query in _competitor_discovery_queries(target):
                try:
                    discovery_result = await web_source.collect(target, query=query)
                    documents = deduplicate_documents(
                        [*documents, *discovery_result.documents]
                    )
                    discovery_failures.extend(discovery_result.failures)
                    services.store.put_many(discovery_result.documents)
                except Exception as exc:
                    discovery_failures.append(
                        SourceFailure(
                            company=target.name,
                            platform="web",
                            query_or_url=query,
                            reason=f"competitor discovery: {type(exc).__name__}",
                            attempts=1,
                            status="unreachable",
                        )
                    )
        extraction = await services.llm.discover_competitors(target, documents)
        seen = {target.name.casefold(), *(seed.name.casefold() for seed in existing)}
        additions: list[CompanySeed] = []
        for candidate in sorted(
            extraction.candidates, key=lambda item: item.relevance_score, reverse=True
        ):
            if candidate.name.casefold() in seen:
                continue
            additions.append(
                CompanySeed(
                    name=candidate.name, url=candidate.url, description=candidate.description
                )
            )
            seen.add(candidate.name.casefold())
            if len(existing) + len(additions) >= state["input"].desired_competitors:
                break
        if len(existing) + len(additions) < state["input"].desired_competitors:
            logger.error(
                "Competitor discovery insufficient | selected=%d | desired=%d | documents=%d",
                len(existing) + len(additions),
                state["input"].desired_competitors,
                len(documents),
            )
            raise RuntimeError(
                "Insufficient evidence-backed competitors were discovered. Supply seed competitors "
                "or configure another search provider."
            )
        logger.info(
            "Competitors selected | names=%s | evidence_documents=%d | failures=%d",
            ", ".join(seed.name for seed in [*existing, *additions]),
            len(documents),
            len(discovery_failures),
        )
        return {
            "competitor_seeds": [*existing, *additions],
            "failures": discovery_failures,
        }

    async def prepare_research(state: GraphState) -> GraphState:
        target = state["target"]
        competitors = []
        for seed in state["competitor_seeds"]:
            inferred_domain = (
                seed.name.casefold()
                if "." in seed.name and " " not in seed.name
                else None
            )
            competitors.append(
                CompanyProfile(
                    name=seed.name,
                    url=(
                        str(seed.url)
                        if seed.url
                        else f"https://{inferred_domain}"
                        if inferred_domain
                        else None
                    ),
                    domain=seed.url.host if seed.url else inferred_domain,
                    description=seed.description or "",
                    product_category=target.product_category,
                    target_users=target.target_users,
                )
            )
        companies = [target, *competitors]
        logger.info(
            "Parallel research prepared | companies=%s",
            ", ".join(company.name for company in companies),
        )
        return {"companies": companies}

    def dispatch_research(state: GraphState):
        return [
            Send(
                "research_company",
                {
                    "run_id": state["run_id"],
                    "input": state["input"],
                    "target": state["target"],
                    "job": company,
                    "initial_document_ids": state.get("initial_document_ids", []),
                    "failures": state.get("failures", []),
                },
            )
            for company in state["companies"]
        ]

    async def research_company(state: GraphState) -> GraphState:
        company = state["job"]
        logger.info("[%s] Research started", company.name)
        is_target = company.name.casefold() == state["target"].name.casefold()
        if is_target:
            collected = SourceResult(
                documents=services.store.get_many(state.get("initial_document_ids", [])),
                failures=[
                    failure
                    for failure in state.get("failures", [])
                    if failure.company.casefold() == company.name.casefold()
                ],
            )
            profile = state["target"]
        else:
            collected = await services.collect(company)
            try:
                profile = await services.llm.resolve_profile(
                    CompanySeed(
                        name=company.name,
                        url=company.url,
                        description=company.description,
                    ),
                    collected.documents,
                    fallback_category=state["target"].product_category,
                )
            except Exception as exc:
                profile = company
                collected.failures.append(
                    _llm_failure(company.name, "profile resolution", exc)
                )
            profile_host = urlsplit(profile.url).netloc if profile.url else ""
            collected_hosts = {urlsplit(document.url).netloc for document in collected.documents}
            if profile_host and profile_host not in collected_hosts:
                web_results = await asyncio.gather(
                    *(
                        source.collect(profile)
                        for source in services.sources
                        if source.platform == "web"
                    )
                )
                for web_result in web_results:
                    collected.documents.extend(web_result.documents)
                    collected.failures.extend(web_result.failures)
                collected.documents = deduplicate_documents(collected.documents)
                services.store.put_many(collected.documents)
        logger.info(
            "[%s] Collection complete | documents=%d | failures=%d | sources=%s",
            profile.name,
            len(collected.documents),
            len(collected.failures),
            ",".join(sorted({document.platform for document in collected.documents})) or "none",
        )
        try:
            claims = await services.llm.extract_claims(
                profile, collected.documents
            )
        except Exception as exc:
            claims = []
            collected.failures.append(
                _llm_failure(profile.name, "baseline claim extraction", exc)
            )
        logger.info(
            "[%s] Baseline extraction complete | claims=%d",
            profile.name,
            len(claims),
        )
        documents, claims, research_failures, research_trace = await run_reasoning_loop(
            services,
            profile,
            collected.documents,
            claims,
            list(collected.failures),
        )
        if not claims:
            fallback_claim = _fallback_grounded_identity_claim(profile, documents)
            if fallback_claim:
                claims = [fallback_claim]
        result = CompanyResearchResult(
            company=profile,
            document_ids=[document.document_id for document in documents],
            claims=claims,
            failures=research_failures,
            source_platforms=sorted({document.platform for document in documents}),
            research_trace=research_trace,
        )
        logger.info(
            "[%s] Research complete | documents=%d | claims=%d | failures=%d | rounds=%d",
            profile.name,
            len(documents),
            len(claims),
            len(research_failures),
            len(research_trace),
        )
        return {"company_results": [result], "failures": research_failures}

    async def synthesize(state: GraphState) -> GraphState:
        target_name = state["target"].name.casefold()
        results = state["company_results"]
        target_result = next(
            (result for result in results if result.company.name.casefold() == target_name), None
        )
        target = target_result.company if target_result else state["target"]
        competitors = [
            result.company for result in results if result.company.name.casefold() != target_name
        ]
        claims = deduplicate_claims([claim for result in results for claim in result.claims])
        logger.info(
            "Synthesis started | companies=%d | claims=%d",
            len(results),
            len(claims),
        )
        _rekey_claims(claims)
        conflicts = detect_conflicts(claims)
        pain_points = build_pain_points(claims)
        comparison = build_comparison([target, *competitors], claims)
        strategy_builder = getattr(services.llm, "synthesize_strategy", None)
        if strategy_builder and claims:
            try:
                strategy = await strategy_builder(target, competitors, claims, comparison)
                strategy = validate_strategy(strategy, claims)
            except Exception:
                strategy = build_fallback_strategy(claims)
        else:
            strategy = build_fallback_strategy(claims) if claims else None
        result = FinalResult(
            run_id=state["run_id"],
            target=target,
            competitors=competitors,
            claims=claims,
            pain_points=pain_points,
            conflicts=conflicts,
            comparison=comparison,
            strategy=strategy,
            failures=_deduplicate_failures(state.get("failures", [])),
            research_trace=[step for result in results for step in result.research_trace],
            generated_at=datetime.now(UTC),
        )
        paths = write_reports(result, services.settings.output_dir)
        logger.info(
            "Synthesis complete | claims=%d | conflicts=%d | pain_points=%d | outputs=%s",
            len(claims),
            len(conflicts),
            len(pain_points),
            ", ".join(str(path) for path in paths),
        )
        return {"final_result": result, "output_paths": [str(path) for path in paths]}

    graph = StateGraph(GraphState)
    graph.add_node("validate_input", validate_input)
    graph.add_node("enrich_target", enrich_target)
    graph.add_node("discover_competitors", discover_competitors)
    graph.add_node("prepare_research", prepare_research)
    graph.add_node("research_company", research_company)
    graph.add_node("synthesize", synthesize)
    graph.add_edge(START, "validate_input")
    graph.add_edge("validate_input", "enrich_target")
    graph.add_conditional_edges(
        "enrich_target",
        route_competitor_intake,
        {
            "discover_competitors": "discover_competitors",
            "prepare_research": "prepare_research",
        },
    )
    graph.add_edge("discover_competitors", "prepare_research")
    graph.add_conditional_edges("prepare_research", dispatch_research, ["research_company"])
    graph.add_edge("research_company", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


def _rekey_claims(claims):
    for claim_index, claim in enumerate(claims, start=1):
        claim.claim_id = f"claim_{claim_index:04d}"
        for evidence_index, evidence in enumerate(claim.evidence, start=1):
            evidence.evidence_id = f"ev_{claim_index:04d}_{evidence_index:02d}"


def _deduplicate_failures(failures: list[SourceFailure]) -> list[SourceFailure]:
    unique: dict[tuple[str, str, str, str, str], SourceFailure] = {}
    for failure in failures:
        key = (
            failure.company.casefold(),
            failure.platform,
            failure.query_or_url,
            failure.reason,
            failure.status,
        )
        unique.setdefault(key, failure)
    return list(unique.values())


def _llm_failure(
    company_name: str, operation: str, exception: Exception
) -> SourceFailure:
    return SourceFailure(
        company=company_name,
        platform="llm",
        query_or_url=operation,
        reason=type(exception).__name__,
        attempts=1,
        status="unreachable",
    )


async def run_agent(agent_input: AgentInput, settings: Settings | None = None) -> FinalResult:
    settings = settings or Settings()
    services = AgentServices(settings)
    graph = build_graph(services)
    run_id = uuid.uuid4().hex[:12]
    logger.info("Graph started | id=%s | target=%s", run_id, agent_input.company_name)
    config = {"configurable": {"thread_id": run_id}}
    state = await graph.ainvoke({"input": agent_input, "run_id": run_id}, config=config)
    return state["final_result"]
