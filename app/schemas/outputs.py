"""
app/schemas/outputs.py
API request/response Pydantic models.
"""

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, description="User message")
    max_iterations: int = Field(default=3, ge=1, le=5)
    force_research: bool = Field(default=False, description="Bypass intent check")


class SourceInfo(BaseModel):
    title: str
    url: str
    source: str
    credibility_score: float


class ResearchResponse(BaseModel):
    report: str
    sources: list[SourceInfo]
    plan_summary: str
    iteration_count: int
    token_usage: dict[str, int]
    latency_ms: dict[str, float]
