import io
from typing import Tuple, Optional
from PIL import Image, ImageOps
import structlog

logger = structlog.get_logger()

ALLOWED_MIME_TYPES = {
    "image/jpeg": [".jpg", ".jpeg"],
    "image/png": [".png"],
    "image/webp": [".webp"],
}

MAX_DIMENSION = 4096
THUMB_SIZE = (256, 256)


def validate_image(data: bytes) -> Tuple[bool, str]:
    """Validate image data. Returns (is_valid, error_message)."""
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        return True, ""
    except Exception as e:
        return False, str(e)


def load_image(data: bytes) -> Image.Image:
    """Load image, strip EXIF, convert to RGB."""
    img = Image.open(io.BytesIO(data))

    # Strip EXIF data for privacy
    data_without_exif = io.BytesIO()
    # Use PIL to save without EXIF
    if hasattr(img, '_getexif'):
        # JPEG: save fresh without EXIF
        clean = Image.new(img.mode, img.size)
        clean.putdata(list(img.getdata()))
        img = clean

    # Convert to RGB (drop alpha, handle palette modes)
    if img.mode in ("RGBA", "LA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "RGBA":
            background.paste(img, mask=img.split()[3])
        else:
            background.paste(img, mask=img.split()[1])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")

    return img


def resize_for_processing(img: Image.Image, max_size: int = 1024) -> Image.Image:
    """Resize large images while maintaining aspect ratio."""
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        img = img.resize((new_w, new_h), Image.LANCZOS)
    return img


def create_thumbnail(img: Image.Image, size: Tuple[int, int] = THUMB_SIZE) -> bytes:
    """Create a JPEG thumbnail."""
    thumb = ImageOps.fit(img, size, Image.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()


def get_image_dimensions(data: bytes) -> Tuple[int, int]:
    """Get image dimensions without fully loading it."""
    img = Image.open(io.BytesIO(data))
    return img.size


def image_to_bytes(img: Image.Image, format: str = "JPEG", quality: int = 95) -> bytes:
    """Convert PIL image to bytes."""
    buf = io.BytesIO()
    img.save(buf, format=format, quality=quality)
    return buf.getvalue()
