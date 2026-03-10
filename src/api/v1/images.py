import uuid
import time
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import Optional

from src.infrastructure.database import get_db
from src.infrastructure.storage import get_storage, StorageClient
from src.models.image import Image as ImageModel
from src.models.user import User
from src.schemas.image import ImageUploadResponse, ImageMetadata, ImageListResponse
from src.schemas.common import PaginationMeta
from src.core.image_processor import ImageProcessor
from src.dependencies import get_optional_user
from src.workers.embedding_tasks import process_image_task

router = APIRouter(prefix="/images", tags=["images"])
processor = ImageProcessor()


@router.post("/upload", response_model=ImageUploadResponse)
async def upload_image(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    storage: StorageClient = Depends(get_storage),
    user: Optional[User] = Depends(get_optional_user),
):
    """Upload an image for indexing. Returns task_id to track processing status."""
    data = await file.read()

    # Validate
    is_valid, error = processor.validate_upload(data, file.filename)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)

    # Process: strip EXIF, get clean bytes + thumbnail
    img, clean_bytes, thumb_bytes = processor.process(data)
    width, height = img.size

    # Create DB record
    image_record = ImageModel(
        user_id=user.id if user else None,
        filename=file.filename,
        storage_path="",  # will update after upload
        width=width,
        height=height,
        file_size=len(clean_bytes),
        mime_type=file.content_type or "image/jpeg",
        status="pending",
    )
    db.add(image_record)
    await db.flush()
    await db.refresh(image_record)

    # Upload to storage
    storage_key = processor.get_storage_key(image_record.id, file.filename)
    thumb_key = processor.get_thumb_key(image_record.id)

    storage.ensure_bucket_exists()
    storage.upload_file(clean_bytes, storage_key, content_type=file.content_type or "image/jpeg")
    storage.upload_file(thumb_bytes, thumb_key, content_type="image/jpeg")

    # Update storage paths
    image_record.storage_path = storage_key
    image_record.thumb_path = thumb_key
    await db.flush()

    # Queue async embedding computation
    task = process_image_task.delay(image_record.id)

    return ImageUploadResponse(
        image_id=image_record.id,
        task_id=task.id,
        filename=file.filename,
        status="pending",
        message="Image uploaded. Processing will complete shortly.",
    )


@router.get("/{image_id}", response_model=ImageMetadata)
async def get_image(
    image_id: int,
    db: AsyncSession = Depends(get_db),
    storage: StorageClient = Depends(get_storage),
):
    result = await db.execute(select(ImageModel).where(ImageModel.id == image_id))
    image = result.scalar_one_or_none()
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")

    thumbnail_url = None
    if image.thumb_path:
        try:
            thumbnail_url = storage.get_presigned_url(image.thumb_path, expires_in=3600)
        except Exception:
            pass

    meta = ImageMetadata.model_validate(image)
    meta.thumbnail_url = thumbnail_url
    return meta


@router.get("/", response_model=ImageListResponse)
async def list_images(
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    status: Optional[str] = Query(default=None),
    db: AsyncSession = Depends(get_db),
    storage: StorageClient = Depends(get_storage),
    user: Optional[User] = Depends(get_optional_user),
):
    query = select(ImageModel)
    if status:
        query = query.where(ImageModel.status == status)
    if user:
        query = query.where(ImageModel.user_id == user.id)

    # Count
    count_result = await db.execute(select(func.count()).select_from(query.subquery()))
    total = count_result.scalar_one()

    # Paginate
    offset = (page - 1) * per_page
    result = await db.execute(query.offset(offset).limit(per_page))
    images = result.scalars().all()

    items = []
    for img in images:
        thumbnail_url = None
        if img.thumb_path:
            try:
                thumbnail_url = storage.get_presigned_url(img.thumb_path, expires_in=3600)
            except Exception:
                pass
        meta = ImageMetadata.model_validate(img)
        meta.thumbnail_url = thumbnail_url
        items.append(meta)

    return ImageListResponse(
        items=items,
        pagination=PaginationMeta(
            page=page,
            per_page=per_page,
            total_pages=(total + per_page - 1) // per_page,
            total_items=total,
        ),
    )
