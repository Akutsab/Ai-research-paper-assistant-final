"""Pydantic request/response models (these drive the /docs page)."""
from typing import List, Literal

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=20, description="Paper abstract")
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class Prediction(BaseModel):
    label: str
    probability: float


class ClassifyResponse(BaseModel):
    labels: List[str]
    top_predictions: List[Prediction]


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Paper title or abstract")
    k: int = Field(5, ge=1, le=20)


class Recommendation(BaseModel):
    title: str
    score: float


class RecommendResponse(BaseModel):
    recommendations: List[Recommendation]


class PaperAnalysis(BaseModel):
    paper: str
    pages: int
    chunks: int
    title: str
    abstract: str
    classification: ClassifyResponse
    similar_papers: List[Recommendation]


class UploadResponse(BaseModel):
    papers: List[PaperAnalysis]


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = "default"
    mode: Literal["hybrid", "mmr"] = "hybrid"
    use_tools: bool = Field(False, description="Let the LLM call tools (search / classify / recommend)")


class Source(BaseModel):
    id: int
    paper: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    rewritten_query: str = ""
    tools_used: List[str] = []


class ResetRequest(BaseModel):
    session_id: str = "default"
