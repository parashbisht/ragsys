from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = Field(default=None, ge=1, le=20)
   


class Source(BaseModel):
    index: int
    source: str
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    helpful: bool
