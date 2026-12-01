"""Image helpers: normalize, resize, base64 data URLs, content hashing."""
from __future__ import annotations

import base64
import hashlib
import io

from PIL import Image, ImageOps


def normalize(img: Image.Image) -> Image.Image:
    """Apply EXIF rotation (phone photos) and convert to RGB."""
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def resize_max_side(img: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = img.size
    scale = max_side / max(w, h)
    if scale >= 1:
        return img
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)


def to_jpeg_bytes(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def to_data_url(img: Image.Image, max_side: int = 1024) -> str:
    """Base64 JPEG data URL for vision LLM APIs."""
    b64 = base64.b64encode(to_jpeg_bytes(resize_max_side(img, max_side))).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def image_hash(img: Image.Image) -> str:
    """SHA-256 of the raw RGB pixels + size, so the same page re-uploaded is detected."""
    rgb = img.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.size}".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()
