from pydantic import BaseModel, Field
from typing import Optional, Any, Dict
from datetime import datetime


class PaginationMeta(BaseModel):
    page: int
    per_page: int
    total_pages: int
    total_items: int


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None


class TaskResponse(BaseModel):
    task_id: str
    status: str
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    components: Dict[str, str]
    timestamp: datetime
