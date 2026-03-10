from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class ImageUploadResponse(BaseModel):
    image_id: int
    task_id: str
    filename: str
    status: str
    message: str


class ImageMetadata(BaseModel):
    id: int
    filename: str
    width: Optional[int]
    height: Optional[int]
    file_size: Optional[int]
    mime_type: Optional[str]
    face_count: int
    status: str
    created_at: datetime
    indexed_at: Optional[datetime]
    thumbnail_url: Optional[str]

    class Config:
        from_attributes = True


class ImageListResponse(BaseModel):
    items: List[ImageMetadata]
    pagination: "PaginationMeta"


from src.schemas.common import PaginationMeta
ImageListResponse.model_rebuild()
