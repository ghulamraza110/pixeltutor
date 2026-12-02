"""Turn uploaded PDFs / photos into normalized page images + metadata."""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pymupdf as fitz
from PIL import Image
from pydantic import BaseModel

from src.utils.images import image_hash, normalize, resize_max_side

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = IMAGE_EXTS | PDF_EXTS

# Stored pages are capped so indexing stays fast on CPU; embedders/LLM resize again anyway.
STORE_MAX_SIDE = 1600
PDF_DPI = 150


class PageRecord(BaseModel):
    page_id: str  # first 16 hex chars of the image hash
    image_hash: str
    image_path: str
    source_file: str
    page_num: int  # 1-based
    owner: str = ""  # the user whose library this page is in
    subject: str = ""
    chapter: str = ""

    def label(self) -> str:
        """Human-readable citation, e.g. 'Page 3 of biology_notes.pdf'."""
        return f"Page {self.page_num} of {Path(self.source_file).name}"

    def open_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")


def _pdf_pages(data: bytes) -> list[Image.Image]:
    pages = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=PDF_DPI)
            pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return pages


def load_images(data: bytes, filename: str) -> list[Image.Image]:
    """Raw bytes of one upload -> list of normalized RGB page images."""
    ext = Path(filename).suffix.lower()
    if ext in PDF_EXTS:
        imgs = _pdf_pages(data)
    elif ext in IMAGE_EXTS:
        imgs = [Image.open(io.BytesIO(data))]
    else:
        raise ValueError(f"Unsupported file type: {filename}")
    return [resize_max_side(normalize(im), STORE_MAX_SIDE) for im in imgs]


def load_file(
    data: bytes, filename: str, uploads_dir: Path, subject: str = "", chapter: str = "", owner: str = ""
) -> list[PageRecord]:
    """Split a file into pages, save each page as JPEG under uploads_dir, return records owned by `owner`."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, img in enumerate(load_images(data, filename), start=1):
        h = image_hash(img)
        path = uploads_dir / f"{h[:16]}.jpg"
        if not path.exists():
            img.save(path, format="JPEG", quality=90)
        records.append(
            PageRecord(
                page_id=h[:16],
                image_hash=h,
                image_path=str(path),
                source_file=filename,
                page_num=i,
                owner=owner,
                subject=subject,
                chapter=chapter,
            )
        )
    log.info("Loaded %d page(s) from %s", len(records), filename)
    return records


def iter_folder(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS)
