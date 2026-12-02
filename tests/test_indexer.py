"""PageIndex with an in-memory Qdrant and a fake embedder: per-user libraries, filters, delete."""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from qdrant_client import QdrantClient

from src.ingest.indexer import PageIndex, make_filter, point_id
from src.ingest.loader import load_file


class FakeEmbedder:
    """Every page/query gets the same 2-token vector, so search just returns what the filter allows."""

    def embed_images(self, images, batch_size=4):
        return [np.ones((2, 4), dtype=np.float32) for _ in images]

    def embed_query(self, text):
        return np.ones((2, 4), dtype=np.float32)


def _png(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def index():
    return PageIndex(QdrantClient(":memory:"), "pages_test")


def _add(index, tmp_path, owner, name, color):
    pages = load_file(_png(color), name, tmp_path / "uploads", owner=owner)
    return index.index_pages(pages, FakeEmbedder())


def test_each_user_has_own_library(index, tmp_path):
    _add(index, tmp_path, "ali", "bio.png", "red")
    _add(index, tmp_path, "sara", "bio.png", "red")  # same photo, other user -> separate page
    _add(index, tmp_path, "sara", "math.png", "blue")
    assert index.count() == 3 and index.count(owner="ali") == 1 and index.count(owner="sara") == 2

    q = FakeEmbedder().embed_query("x")
    assert {p.owner for p, _ in index.search(q, 10, {"owner": "ali"})} == {"ali"}
    hits = index.search(q, 10, {"owner": "sara", "source_file": "math.png"})
    assert [p.source_file for p, _ in hits] == ["math.png"]
    assert index.facets(owner="sara")["source_file"] == ["bio.png", "math.png"]


def test_reupload_is_skipped_per_user(index, tmp_path):
    assert _add(index, tmp_path, "ali", "a.png", "red") == (1, 0)
    assert _add(index, tmp_path, "ali", "a.png", "red") == (0, 1)


def test_delete_document_keeps_images_other_users_need(index, tmp_path):
    _add(index, tmp_path, "ali", "bio.png", "red")
    _add(index, tmp_path, "sara", "bio.png", "red")
    img = next(index.iter_points({"owner": "ali"})).payload["image_path"]

    assert index.delete_document("ali", "bio.png") == 1
    assert index.documents("ali") == [] and index.count(owner="sara") == 1
    assert Path(img).exists()  # sara still uses it

    index.delete_document("sara", "bio.png")
    assert not Path(img).exists()


def test_assign_owner_migrates_old_pages(index, tmp_path):
    _add(index, tmp_path, "", "old.png", "green")  # indexed before owners existed
    assert index.assign_owner("student") == 1
    assert index.count(owner="student") == 1 and index.count() == 1
    h = next(index.iter_points()).payload["image_hash"]
    assert index.existing_ids([point_id("student", h)])


def test_unknown_filter_key_is_rejected():
    assert make_filter({"owner": None}) is None
    with pytest.raises(ValueError):
        make_filter({"colour": "red"})
