"""Intent router: cheap keyword rules first, LLM only when the rules can't decide (saves free-tier calls)."""
from __future__ import annotations

import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, Field

from src.llm.base import VisionLLM

log = logging.getLogger(__name__)

Intent = Literal["explain", "quiz", "revise", "progress"]

# Checked in this order: the more specific intents first.
_RULES: list[tuple[Intent, re.Pattern]] = [
    ("progress", re.compile(r"\b(progress|mastery|weak (topics?|areas?|points?)|how am i doing|my (stats|score|results)|dashboard|report)\b", re.I)),
    ("revise", re.compile(r"\b(revise|revision|review|due (cards|reviews|today)|spaced repetition)\b", re.I)),
    ("quiz", re.compile(r"\b(quiz|test me|mcqs?|flash ?cards?|practice questions?|ask me|questions? (on|about))\b", re.I)),
    ("explain", re.compile(r"(^|\b)(explain|what|why|how|when|where|which|who|define|definition|describe|difference|meaning|tell me|summari[sz]e|derive|solve|calculate)\b|\?\s*$", re.I)),
]

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_N_RE = re.compile(r"\b(\d{1,2}|" + "|".join(_NUM_WORDS) + r")\s+(?:\w+\s+)?(questions?|mcqs?|flash ?cards?|cards?)\b", re.I)
_TOPIC_RE = re.compile(r"\b(?:on|about|for|from|covering)\s+(.+?)\s*[?.!]*$", re.I)
_FILLER = re.compile(r"\b(quiz|test|me|my|please|mcqs?|flash ?cards?|cards?|questions?|make|give|create|some|a|an|the|\d+)\b", re.I)


class Route(BaseModel):
    intent: Intent
    topic: str | None = None
    n: int = Field(default=5, ge=1, le=20)
    quiz_kind: Literal["mcq", "flashcard"] = "mcq"
    routed_by: Literal["rules", "llm", "default"] = "rules"


def _quiz_details(text: str) -> tuple[str | None, int, Literal["mcq", "flashcard"]]:
    kind: Literal["mcq", "flashcard"] = "flashcard" if re.search(r"flash ?cards?|\bcards?\b", text, re.I) else "mcq"
    n = 5
    if m := _N_RE.search(text):
        raw = m.group(1).lower()
        n = max(1, min(20, int(raw) if raw.isdigit() else _NUM_WORDS[raw]))
    topic = None
    if m := _TOPIC_RE.search(text):
        topic = m.group(1).strip()
    else:
        rest = " ".join(_FILLER.sub(" ", text).split()).strip(" ?.!,")
        topic = rest or None
    if topic and re.fullmatch(r"(my )?weak(est)? (topics?|areas?)", topic, re.I):
        topic = None  # "quiz me on my weak topics" -> let the Progress agent pick
    return topic, n, kind


def route_by_rules(text: str) -> Route | None:
    for intent, pattern in _RULES:
        if pattern.search(text):
            if intent == "quiz":
                topic, n, kind = _quiz_details(text)
                return Route(intent="quiz", topic=topic, n=n, quiz_kind=kind)
            return Route(intent=intent)
    return None


LLM_PROMPT = """Classify the student's message for a study assistant. Intents:
- explain: wants a concept explained or a question answered
- quiz: wants to be tested (multiple-choice or flashcards)
- revise: wants to review previously studied material that is due
- progress: wants to see their scores, mastery or weak topics
Return JSON: {"intent": "explain"|"quiz"|"revise"|"progress", "topic": str or null, "n": int (quiz size, default 5),
"quiz_kind": "mcq"|"flashcard"}

Message: """


def route(text: str, llm: VisionLLM | None = None) -> Route:
    """Keyword rules first; if none match, ask the LLM (text only, tiny request); else default to explain."""
    if r := route_by_rules(text):
        return r
    if llm is not None:
        try:
            raw = llm.generate(LLM_PROMPT + json.dumps(text), None, json_mode=True, max_tokens=80, temperature=0)
            data = {k: v for k, v in json.loads(raw).items() if v is not None and k in Route.model_fields}
            return Route.model_validate({**data, "routed_by": "llm"})
        except Exception as e:  # noqa: BLE001 - routing must never crash the app
            log.warning("LLM routing failed (%s), defaulting to explain", e)
    return Route(intent="explain", routed_by="default")
