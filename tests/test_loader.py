import io

import pymupdf as fitz
import pytest
from PIL import Image

from src.ingest.loader import load_file, load_images
from src.utils.images import image_hash, resize_max_side, to_data_url


def _png_bytes(size=(2000, 1000), color="white") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _pdf_bytes(n_pages: int) -> bytes:
    doc = fitz.open()
    for i in range(n_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


def test_image_is_normalized_and_capped():
    [img] = load_images(_png_bytes((4000, 2000)), "note.png")
    assert img.mode == "RGB"
    assert max(img.size) == 1600


def test_pdf_splits_into_pages(tmp_path):
    recs = load_file(_pdf_bytes(3), "book.pdf", tmp_path, subject="Physics", chapter="2")
    assert [r.page_num for r in recs] == [1, 2, 3]
    assert all(r.subject == "Physics" and r.chapter == "2" for r in recs)
    assert len({r.page_id for r in recs}) == 3  # different content -> different ids
    assert all((tmp_path / f"{r.page_id}.jpg").exists() for r in recs)
    assert recs[1].label() == "Page 2 of book.pdf"


def test_same_image_same_hash(tmp_path):
    a = load_file(_png_bytes(color="red"), "a.png", tmp_path)
    b = load_file(_png_bytes(color="red"), "b.png", tmp_path)
    assert a[0].image_hash == b[0].image_hash


def test_unsupported_extension():
    with pytest.raises(ValueError):
        load_images(b"hello", "notes.txt")


def test_resize_and_data_url():
    img = Image.new("RGB", (3000, 1500))
    assert max(resize_max_side(img, 1024).size) == 1024
    assert to_data_url(img).startswith("data:image/jpeg;base64,")
    assert image_hash(img) == image_hash(img.copy())
