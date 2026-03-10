import time
import uuid
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional, List
from PIL import Image
import io

from src.infrastructure.database import get_db
from src.infrastructure.storage import get_storage, StorageClient
from src.models.image import Image as ImageModel
from src.models.search_result import SearchHistory
from src.models.user import User
from src.schemas.search import SearchResponse, SearchMatch, ScoreBreakdown, FaceSearchResponse, FaceDetection, FaceMatch
from src.schemas.common import PaginationMeta
from src.core.search_engine import SearchEngine
from src.core.image_processor import ImageProcessor
from src.dependencies import get_search_engine, get_optional_user

router = APIRouter(prefix="/search", tags=["search"])
processor = ImageProcessor()


def _get_thumb_url(image_id: int, storage: StorageClient) -> Optional[str]:
    try:
        return storage.get_presigned_url(f"thumbnails/{image_id}.jpg", expires_in=3600)
    except Exception:
        return None


@router.post("/similar", response_model=SearchResponse)
async def search_similar(
    file: UploadFile = File(...),
    top_k: int = Query(default=20, ge=1, le=100),
    threshold: float = Query(default=0.40, ge=0.0, le=1.0),
    models: str = Query(default="clip,dinov2,siglip2", description="Comma-separated model list"),
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    storage: StorageClient = Depends(get_storage),
    search_engine: SearchEngine = Depends(get_search_engine),
    user: Optional[User] = Depends(get_optional_user),
):
    """Search for visually similar images using multi-model ensemble."""
    start = time.perf_counter()
    request_id = str(uuid.uuid4())

    data = await file.read()
    is_valid, error = processor.validate_upload(data, file.filename)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)

    img = Image.open(io.BytesIO(data)).convert("RGB")
    model_list = [m.strip() for m in models.split(",") if m.strip()]

    results = search_engine.search_similar(
        image=img,
        top_k=top_k,
        models=model_list,
        threshold=threshold,
    )

    processing_ms = int((time.perf_counter() - start) * 1000)

    # Paginate results
    offset = (page - 1) * per_page
    page_results = results[offset:offset + per_page]
    total = len(results)

    matches = []
    for r in page_results:
        matches.append(SearchMatch(
            image_id=r.image_id,
            final_score=r.final_score,
            confidence=r.confidence,
            scores=ScoreBreakdown(
                face=r.face_score,
                clip=r.clip_score,
                dinov2=r.dinov2_score,
                siglip2=r.siglip2_score,
            ),
            thumbnail_url=_get_thumb_url(r.image_id, storage),
        ))

    # Save search history
    models_used = model_list + (["face"] if any(r.face_score is not None for r in results) else [])
    history = SearchHistory(
        user_id=user.id if user else None,
        models_used=models_used,
        top_k=top_k,
        threshold=threshold,
        result_count=total,
        processing_ms=processing_ms,
    )
    db.add(history)

    return SearchResponse(
        request_id=request_id,
        total_matches=total,
        results=matches,
        pagination=PaginationMeta(
            page=page,
            per_page=per_page,
            total_pages=(total + per_page - 1) // per_page,
            total_items=total,
        ),
        processing_time_ms=processing_ms,
        models_used=models_used,
    )


@router.post("/face", response_model=FaceSearchResponse)
async def search_by_face(
    file: UploadFile = File(...),
    top_k: int = Query(default=20, ge=1, le=100),
    threshold: float = Query(default=0.40, ge=0.0, le=1.0),
    db: AsyncSession = Depends(get_db),
    storage: StorageClient = Depends(get_storage),
    search_engine: SearchEngine = Depends(get_search_engine),
    user: Optional[User] = Depends(get_optional_user),
):
    """Search using face recognition only. Raises 422 if no face detected."""
    start = time.perf_counter()
    request_id = str(uuid.uuid4())

    data = await file.read()
    is_valid, error = processor.validate_upload(data, file.filename)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)

    img = Image.open(io.BytesIO(data)).convert("RGB")

    try:
        faces, matches = search_engine.search_face(img, top_k=top_k, threshold=threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    processing_ms = int((time.perf_counter() - start) * 1000)

    face_detections = [
        FaceDetection(
            face_index=f["face_index"],
            bbox=f["bbox"],
            det_score=f["det_score"],
            age=f.get("age"),
            gender=f.get("gender"),
        )
        for f in faces
    ]

    face_matches = []
    for img_id, score in matches:
        conf = "DEFINITE" if score >= 0.6 else "PROBABLE" if score >= 0.4 else "POSSIBLE"
        face_matches.append(FaceMatch(
            image_id=img_id,
            similarity=round(score, 4),
            confidence=conf,
            thumbnail_url=_get_thumb_url(img_id, storage),
        ))

    return FaceSearchResponse(
        request_id=request_id,
        faces_detected=face_detections,
        matches=face_matches,
        processing_time_ms=processing_ms,
    )
