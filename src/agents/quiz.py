"""Quiz agent: page images -> validated MCQs or flashcards (JSON), with one cheap repair retry."""
from __future__ import annotations

import json
import logging
import random
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from src.agents.retriever import RetrievedPage
from src.llm.base import VisionLLM, extract_json
from src.utils.quiz_cache import QuizCache

log = logging.getLogger(__name__)

QuizKind = Literal["mcq", "flashcard"]


def normalize_topic(t: str) -> str:
    """'  Newton's Laws ' -> "newton's laws" so mastery stats group cleanly."""
    return " ".join(t.lower().split())


class MCQ(BaseModel):
    question: str = Field(min_length=5)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str
    topic: str
    source_page_id: str

    @field_validator("topic")
    @classmethod
    def _norm_topic(cls, v: str) -> str:
        return normalize_topic(v)

    @field_validator("options")
    @classmethod
    def _distinct(cls, v: list[str]) -> list[str]:
        v = [o.strip() for o in v]
        if any(not o for o in v) or len({o.lower() for o in v}) != 4:
            raise ValueError("options must be 4 distinct non-empty strings")
        return v


class Flashcard(BaseModel):
    front: str = Field(min_length=2)
    back: str = Field(min_length=1)
    topic: str
    source_page_id: str

    @field_validator("topic")
    @classmethod
    def _norm_topic(cls, v: str) -> str:
        return normalize_topic(v)


class Quiz(BaseModel):
    kind: QuizKind
    items: list[MCQ] | list[Flashcard]
    from_cache: bool = False

    @model_validator(mode="after")
    def _kind_matches(self) -> Quiz:
        want = MCQ if self.kind == "mcq" else Flashcard
        if not all(isinstance(i, want) for i in self.items):
            raise ValueError("items do not match quiz kind")
        return self


SYSTEM = """You write study questions for a student, using ONLY the content visible on the provided page images.
Never ask about anything that is not on the pages. Output JSON only."""

# Length limits keep a batch of 5 under Groq's free 1000-output-tokens-per-minute cap.
SCHEMAS = {
    "mcq": """{"items": [{"question": str (max 30 words), "options": [str, str, str, str] (each max 12 words),
  "correct_index": 0-3, "explanation": str (ONE sentence, max 25 words), "topic": str,
  "source_page": "P1" | "P2" | ...}]}
Rules: exactly 4 distinct options, one correct; wrong options must be plausible; test understanding, not trivia.""",
    "flashcard": """{"items": [{"front": str (a term or short question, max 15 words),
  "back": str (concise answer/definition, max 30 words), "topic": str, "source_page": "P1" | "P2" | ...}]}""",
}
# Topics drive mastery tracking, so they must be broad and reused across quizzes.
TOPIC_RULE = """"topic" = the BROAD concept the item tests, 1-3 words, usually the section heading on the page
(e.g. "acceleration", "displacement", "vectors and scalars"). Several items may share a topic.
Do NOT describe the specific question in the topic (bad: "sign of acceleration in horse example")."""
BATCH = 5  # items per LLM call
TOKENS_PER_ITEM = {"mcq": 170, "flashcard": 90}


def build_prompt(
    pages: list[RetrievedPage],
    n: int,
    kind: QuizKind,
    focus: str | None,
    avoid: list[str] | None = None,
    known_topics: list[str] | None = None,
) -> str:
    lines = ["The page images are, in order:"]
    lines += [f"P{i} = {rp.page.label()}" for i, rp in enumerate(pages, 1)]
    noun = "multiple-choice questions" if kind == "mcq" else "flashcards"
    lines += ["", f"Write exactly {n} {noun}" + (f" focused on: {focus}" if focus else "") + ".",
              "Spread them across the pages. Return JSON with this shape:", SCHEMAS[kind], TOPIC_RULE]
    if known_topics:
        lines.append("Reuse one of these existing topic names when it fits: " + ", ".join(known_topics[:30]))
    if avoid:
        lines += ["", "Do NOT repeat these, already asked:"] + [f"- {a}" for a in avoid]
    return "\n".join(lines)


def _item_text(item: MCQ | Flashcard) -> str:
    return item.question if isinstance(item, MCQ) else item.front


def parse_items(
    raw: str, kind: QuizKind, page_ids: list[str], rng: random.Random | None = None
) -> tuple[list[MCQ] | list[Flashcard], list[str]]:
    """Parse LLM JSON into validated items. Returns (valid_items, error_messages).

    Maps "source_page": "P2" -> real page id, and shuffles MCQ options (LLMs over-use position A).
    """
    errors: list[str] = []
    try:
        data = json.loads(extract_json(raw))
    except json.JSONDecodeError as e:
        return [], [f"invalid JSON: {e}"]
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return [], ['top level must be {"items": [...]}']

    rng = rng or random.Random()
    model = MCQ if kind == "mcq" else Flashcard
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"item {i}: not an object")
            continue
        ref = str(item.pop("source_page", item.get("source_page_id", ""))).strip().upper().lstrip("[").rstrip("]")
        try:
            idx = int(ref.lstrip("P")) - 1
            if not 0 <= idx < len(page_ids):
                raise ValueError
        except ValueError:
            # A single-page quiz can't be ambiguous; otherwise the reference is required.
            if len(page_ids) != 1:
                errors.append(f"item {i}: source_page must be one of P1..P{len(page_ids)}, got {ref!r}")
                continue
            idx = 0
        item["source_page_id"] = page_ids[idx]
        try:
            obj = model.model_validate(item)
        except ValidationError as e:
            errors.append(f"item {i}: " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
            continue
        if isinstance(obj, MCQ):
            order = list(range(4))
            rng.shuffle(order)
            correct = obj.options[obj.correct_index]
            obj.options = [obj.options[j] for j in order]
            obj.correct_index = obj.options.index(correct)
        out.append(obj)
    return out, errors


class QuizAgent:
    def __init__(self, llm: VisionLLM, cache: QuizCache | None = None):
        self.llm = llm
        self.cache = cache

    def generate(
        self,
        pages: list[RetrievedPage],
        n: int = 5,
        kind: QuizKind = "mcq",
        focus: str | None = None,
        use_cache: bool = True,
        known_topics: list[str] | None = None,
    ) -> Quiz:
        """known_topics: topic names already in the progress DB, so the model reuses them."""
        visible = pages[: self.llm.max_images]
        if not visible:
            raise ValueError("No pages to make a quiz from. Index some notes first.")
        page_ids = [rp.page.page_id for rp in visible]

        key = QuizCache.key(kind, n, page_ids, focus)
        if use_cache and self.cache and (hit := self.cache.get(key)) is not None:
            log.info("Quiz cache hit (%s)", key)
            return Quiz(kind=kind, items=hit, from_cache=True)

        images = [rp.page.open_image() for rp in visible]
        items: list = []
        while len(items) < n:
            want = min(BATCH, n - len(items))
            batch = self._one_batch(
                visible, images, page_ids, want, kind, focus, [_item_text(i) for i in items], known_topics
            )
            if not batch:
                break  # model can't produce more valid items; return what we have
            items += batch

        if not items:
            raise ValueError("The model did not return any valid questions. Try again in a minute.")
        items = items[:n]
        if self.cache:
            self.cache.put(key, kind, items)
        return Quiz(kind=kind, items=items)

    def _one_batch(self, visible, images, page_ids, n, kind, focus, avoid, known_topics=None) -> list:
        max_tokens = 150 + TOKENS_PER_ITEM[kind] * n
        raw = self.llm.generate(
            build_prompt(visible, n, kind, focus, avoid, known_topics), images,
            json_mode=True, system=SYSTEM, max_tokens=max_tokens, temperature=0.4,
        )
        items, errors = parse_items(raw, kind, page_ids)
        if not errors and len(items) >= n:
            return items[:n]

        # One repair attempt WITHOUT images: just the broken output + what was wrong. Cheap on tokens.
        log.warning("Quiz output had problems (%d valid of %d): %s", len(items), n, errors[:3])
        problems = errors or [f"only {len(items)} valid items, need {n}"]
        repair = (
            "Your previous JSON had problems:\n- " + "\n- ".join(problems)
            + f"\n\nPrevious output:\n{raw}\n\nReturn corrected JSON with exactly {n} items, same shape:\n{SCHEMAS[kind]}"
            + f"\nValid source_page values: {', '.join(f'P{i}' for i in range(1, len(page_ids) + 1))}."
        )
        raw2 = self.llm.generate(repair, None, json_mode=True, system=SYSTEM, max_tokens=max_tokens)
        items2, errors2 = parse_items(raw2, kind, page_ids)
        if errors2:
            log.warning("Quiz still has problems after retry: %s", errors2[:3])
        return (items2 if len(items2) >= len(items) else items)[:n]
