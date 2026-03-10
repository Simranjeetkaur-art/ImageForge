import io
import hashlib
from typing import Tuple, Optional
from PIL import Image
import structlog
from src.config import get_settings
from src.utils.image_utils import load_image, create_thumbnail, validate_image

logger = structlog.get_logger()
settings = get_settings()


class ImageProcessor:
    """Handles image validation, processing, and thumbnail generation."""

    ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}

    def validate_upload(self, data: bytes, filename: str) -> Tuple[bool, str]:
        """Validate uploaded image. Returns (is_valid, error_message)."""
        # Check size
        if len(data) > settings.max_upload_bytes:
            return False, f"File exceeds {settings.api_max_upload_size_mb}MB limit"

        # Check extension
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in settings.allowed_extensions_list:
            return False, f"Extension .{ext} not allowed. Use: {settings.allowed_extensions}"

        # Validate image data
        valid, err = validate_image(data)
        if not valid:
            return False, f"Invalid image data: {err}"

        return True, ""

    def process(self, data: bytes) -> Tuple[Image.Image, bytes, bytes]:
        """
        Process uploaded image.
        Returns: (pil_image, clean_image_bytes, thumbnail_bytes)
        """
        img = load_image(data)

        # Re-encode clean (no EXIF) JPEG
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95, optimize=True)
        clean_bytes = buf.getvalue()

        # Generate thumbnail
        thumb_bytes = create_thumbnail(img)

        return img, clean_bytes, thumb_bytes

    def get_storage_key(self, image_id: int, filename: str) -> str:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "jpg"
        return f"images/{image_id}.{ext}"

    def get_thumb_key(self, image_id: int) -> str:
        return f"thumbnails/{image_id}.jpg"

    def compute_hash(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()
