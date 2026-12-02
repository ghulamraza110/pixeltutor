"""Recall@k helpers, and moving an index between machines via a zip."""
import io
import zipfile

import pytest
from PIL import Image
from qdrant_client import QdrantClient

from src.ingest.indexer import PageIndex
from src.ingest.loader import PageRecord, load_file
from src.ingest.transfer import export_zip, import_zip
from src.utils.eval_metrics import first_hit_rank, is_hit, parse_expected, recall_at
from tests.test_indexer import FakeEmbedder


def _page(pid, file, num):
    return PageRecord(page_id=pid, image_hash=pid, image_path="x.jpg", source_file=file, page_num=num)


def test_expected_page_formats():
    p = _page("abc123", "Notes/Physics_ch2.pdf", 5)
    assert is_hit(p, "abc123")
    assert is_hit(p, "physics_ch2.pdf:5")  # file name only, case-insensitive
    assert not is_hit(p, "physics_ch2.pdf:4") and not is_hit(p, "other.pdf:5") and not is_hit(p, "5")
    assert parse_expected(" a.pdf:1 | a.pdf:2 ") == ["a.pdf:1", "a.pdf:2"]


def test_rank_and_recall():
    pages = [_page("p1", "a.pdf", 1), _page("p2", "a.pdf", 2), _page("p3", "a.pdf", 3)]
    assert first_hit_rank(pages, ["a.pdf:2", "a.pdf:3"]) == 2
    assert first_hit_rank(pages, ["a.pdf:9"]) is None
    ranks = [1, 3, None, 2]
    assert recall_at(ranks, 1) == 0.25 and recall_at(ranks, 3) == 0.75 and recall_at([], 3) == 0.0


def _png(color):
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color).save(buf, format="PNG")
    return buf.getvalue()


def _index_at(data_dir, owner, name, color):
    client = QdrantClient(path=str(data_dir / "qdrant"))
    try:
        pages = load_file(_png(color), name, data_dir / "uploads", owner=owner)
        PageIndex(client, "pages__test").index_pages(pages, FakeEmbedder())
    finally:
        client.close()


def test_export_then_import_merges_and_fixes_image_paths(tmp_path):
    colab, laptop = tmp_path / "colab", tmp_path / "laptop"
    _index_at(colab, "ali", "a.png", "red")
    _index_at(colab, "ali", "b.png", "blue")
    _index_at(laptop, "ali", "a.png", "red")  # already on the laptop
    _index_at(laptop, "sara", "c.png", "green")  # must survive the import

    zip_path = export_zip(colab, tmp_path / "index.zip")
    assert not any(n.endswith(".lock") for n in zipfile.ZipFile(zip_path).namelist())

    (res,) = import_zip(zip_path, laptop)
    assert (res.collection, res.added, res.skipped) == ("pages__test", 1, 1)
    assert import_zip(zip_path, laptop)[0].added == 0  # importing twice is a no-op

    client = QdrantClient(path=str(laptop / "qdrant"))
    try:
        index = PageIndex(client, "pages__test")
        assert index.count(owner="ali") == 2 and index.count(owner="sara") == 1
        for p in index.iter_points():
            path = p.payload["image_path"]
            assert path.startswith(str(laptop / "uploads")) and PageRecord(**p.payload).open_image()
    finally:
        client.close()


def test_import_rejects_unexpected_files(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.py", "print('hi')")
    with pytest.raises(ValueError):
        import_zip(bad, tmp_path / "data")
