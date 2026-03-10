import time
import io
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Form
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import Optional
from PIL import Image

from src.infrastructure.database import get_db
from src.infrastructure.storage import get_storage, StorageClient
from src.models.image import Image as ImageModel
from src.schemas.compare import CompareResponse
from src.core.search_engine import SearchEngine
from src.core.image_processor import ImageProcessor
from src.dependencies import get_search_engine

router = APIRouter(prefix="/compare", tags=["compare"])
processor = ImageProcessor()


@router.post("/", response_model=CompareResponse)
async def compare_images(
    image_a: Optional[UploadFile] = File(default=None),
    image_b: Optional[UploadFile] = File(default=None),
    image_a_id: Optional[int] = Form(default=None),
    image_b_id: Optional[int] = Form(default=None),
    db: AsyncSession = Depends(get_db),
    storage: StorageClient = Depends(get_storage),
    search_engine: SearchEngine = Depends(get_search_engine),
):
    """
    Compare two images. Accepts either:
    - Two uploaded files (image_a + image_b)
    - Two image IDs (image_a_id + image_b_id)
    """
    start = time.perf_counter()

    pil_a: Optional[Image.Image] = None
    pil_b: Optional[Image.Image] = None
    a_id: Optional[int] = image_a_id
    b_id: Optional[int] = image_b_id

    # Load from uploaded files
    if image_a is not None:
        data_a = await image_a.read()
        valid, err = processor.validate_upload(data_a, image_a.filename)
        if not valid:
            raise HTTPException(status_code=400, detail=f"Image A: {err}")
        pil_a = Image.open(io.BytesIO(data_a)).convert("RGB")

    if image_b is not None:
        data_b = await image_b.read()
        valid, err = processor.validate_upload(data_b, image_b.filename)
        if not valid:
            raise HTTPException(status_code=400, detail=f"Image B: {err}")
        pil_b = Image.open(io.BytesIO(data_b)).convert("RGB")

    # Load from database IDs
    if pil_a is None and image_a_id is not None:
        result = await db.execute(select(ImageModel).where(ImageModel.id == image_a_id))
        img_record = result.scalar_one_or_none()
        if img_record is None:
            raise HTTPException(status_code=404, detail=f"Image {image_a_id} not found")
        img_bytes = storage.download_file(img_record.storage_path)
        pil_a = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    if pil_b is None and image_b_id is not None:
        result = await db.execute(select(ImageModel).where(ImageModel.id == image_b_id))
        img_record = result.scalar_one_or_none()
        if img_record is None:
            raise HTTPException(status_code=404, detail=f"Image {image_b_id} not found")
        img_bytes = storage.download_file(img_record.storage_path)
        pil_b = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    if pil_a is None or pil_b is None:
        raise HTTPException(
            status_code=400,
            detail="Provide either two uploaded files or two image IDs",
        )

    result = search_engine.compare_images(pil_a, pil_b)
    processing_ms = int((time.perf_counter() - start) * 1000)

    return CompareResponse(
        image_a_id=a_id,
        image_b_id=b_id,
        scores=result["scores"],
        ensemble_score=result["ensemble_score"],
        confidence=result["confidence"],
        faces_detected_a=result["faces_detected_a"],
        faces_detected_b=result["faces_detected_b"],
        processing_time_ms=processing_ms,
    )
