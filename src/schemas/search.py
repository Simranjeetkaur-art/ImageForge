from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime
from src.schemas.common import PaginationMeta


class ScoreBreakdown(BaseModel):
    face: Optional[float] = None
    clip: Optional[float] = None
    dinov2: Optional[float] = None
    siglip2: Optional[float] = None


class SearchMatch(BaseModel):
    image_id: int
    final_score: float
    confidence: str  # DEFINITE, PROBABLE, POSSIBLE, NO_MATCH
    scores: ScoreBreakdown
    faces_detected: Optional[int] = None
    thumbnail_url: Optional[str] = None
    metadata: Optional[Dict] = None


class SearchResponse(BaseModel):
    request_id: str
    query_image_id: Optional[int] = None
    total_matches: int
    results: List[SearchMatch]
    pagination: PaginationMeta
    processing_time_ms: int
    models_used: List[str]


class FaceMatch(BaseModel):
    image_id: int
    similarity: float
    confidence: str
    thumbnail_url: Optional[str] = None


class FaceDetection(BaseModel):
    face_index: int
    bbox: List[float]
    det_score: float
    age: Optional[int]
    gender: Optional[str]


class FaceSearchResponse(BaseModel):
    request_id: str
    faces_detected: List[FaceDetection]
    matches: List[FaceMatch]
    processing_time_ms: int
