"""Tiny JSON-file cache for generated quizzes, so the free LLM quota isn't spent twice on the same pages."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel


class QuizCache:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(kind: str, n: int, page_ids: list[str], focus: str | None) -> str:
        """Same pages (any order) + same kind/n/focus -> same quiz."""
        raw = f"{kind}|{n}|{','.join(sorted(page_ids))}|{(focus or '').strip().lower()}"
        return f"{kind}_{n}_{hashlib.sha1(raw.encode()).hexdigest()[:12]}"

    def _path(self, key: str) -> Path:
        return self.folder / f"{key}.json"

    def get(self, key: str):
        from src.agents.quiz import MCQ, Flashcard  # local import: avoids a cycle

        p = self._path(key)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        model = MCQ if data["kind"] == "mcq" else Flashcard
        return [model.model_validate(i) for i in data["items"]]

    def put(self, key: str, kind: str, items: list[BaseModel]) -> None:
        payload = {"kind": kind, "items": [i.model_dump() for i in items]}
        self._path(key).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
