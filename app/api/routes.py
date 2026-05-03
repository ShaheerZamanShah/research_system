"""
app/api/routes.py
FastAPI route definitions for the research system.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Depends

from app.schemas.outputs import ResearchRequest, ResearchResponse, SourceInfo
from app.utils.logger import get_logger
from app.utils.intent import is_research_query, get_direct_response
from app.config.settings import get_settings

log = get_logger("API")
router = APIRouter()


def get_pipeline():
    """Dependency that returns the compiled graph + support objects."""
    from app.main import get_research_pipeline
    return get_research_pipeline()


@router.post("/research", response_model=ResearchResponse)
async def run_research_endpoint(
    request: ResearchRequest,
    pipeline=Depends(get_pipeline),
):
    """
    POST /research

    - If the query is conversational (greeting, chit-chat, simple question),
      the LLM answers directly — no pipeline, response in ~1s.
    - If the query is a genuine research request, the full multi-agent
      pipeline runs and returns a structured, cited report.
    """
    log.info(f"POST /research — query: '{request.query[:80]}'")

    settings = get_settings()

    # ── Intent check ─────────────────────────────────────────────────────────
    research = True if request.force_research else is_research_query(
        query=request.query,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.llm_model,
    )

    if not research:
        # Non-research message: get a direct LLM reply and return immediately
        log.info("Query classified as conversational — skipping pipeline")
        reply = get_direct_response(
            query=request.query,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.llm_model,
        )
        return ResearchResponse(
            report=reply,
            sources=[],
            plan_summary="",
            iteration_count=0,
            token_usage={},
            latency_ms={},
        )
    # ─────────────────────────────────────────────────────────────────────────

    # ── Full research pipeline ────────────────────────────────────────────────
    try:
        graph, memory = pipeline

        from app.graph.research_graph import run_research
        result = run_research(
            query=request.query,
            compiled_graph=graph,
            memory=memory,
            max_iterations=request.max_iterations,
        )

        sources = [
            SourceInfo(
                title=d.title or "Untitled",
                url=d.url,
                source=d.source,
                credibility_score=d.credibility_score,
            )
            for d in result.verified_docs
        ]

        plan_summary = ""
        if result.research_plan:
            plan_summary = (
                f"{result.research_plan.title}: "
                + "; ".join(result.research_plan.sub_queries[:3])
            )

        return ResearchResponse(
            report=result.final_report,
            sources=sources,
            plan_summary=plan_summary,
            iteration_count=result.iteration_count,
            token_usage=result.token_usage,
            latency_ms=result.latency_ms,
        )

    except Exception as e:
        log.error(f"Research pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check():
    """Simple health probe."""
    return {"status": "ok"}