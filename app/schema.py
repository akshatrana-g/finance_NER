from pydantic import BaseModel, Field
from typing import List

class InferRequest(BaseModel):
    text: str = Field(..., description="Raw financial statement line-item text")

class Entity(BaseModel):
    token: str
    label: str
    score: float

class InferResponse(BaseModel):
    entities: List[Entity]
    latency_ms: float
