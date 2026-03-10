from pydantic import BaseModel
from typing import Optional, Dict


class CompareRequest(BaseModel):
    image_a_id: int
    image_b_id: int


class CompareResponse(BaseModel):
    image_a_id: Optional[int] = None
    image_b_id: Optional[int] = None
    scores: Dict[str, Optional[float]]
    ensemble_score: float
    confidence: str
    faces_detected_a: int
    faces_detected_b: int
    processing_time_ms: int
