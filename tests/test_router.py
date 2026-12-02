import pytest

from src.graph.router import route, route_by_rules
from src.llm.base import VisionLLM


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Explain displacement", "explain"),
        ("what is acceleration?", "explain"),
        ("difference between speed and velocity", "explain"),
        ("quiz me on vectors", "quiz"),
        ("give me 3 MCQs about acceleration", "quiz"),
        ("make flashcards for kinematics", "quiz"),
        ("let's revise", "revise"),
        ("show my due reviews", "revise"),
        ("how am I doing?", "progress"),
        ("show my weak topics", "progress"),
    ],
)
def test_rules(text, intent):
    r = route_by_rules(text)
    assert r is not None and r.intent == intent


def test_quiz_details_extracted():
    r = route_by_rules("give me 3 MCQs about acceleration")
    assert (r.topic, r.n, r.quiz_kind) == ("acceleration", 3, "mcq")
    r = route_by_rules("make five flashcards on scalars and vectors")
    assert (r.topic, r.n, r.quiz_kind) == ("scalars and vectors", 5, "flashcard")
    r = route_by_rules("quiz me")
    assert r.topic is None and r.n == 5
    r = route_by_rules("quiz me on my weak topics")
    assert r.topic is None


class JsonLLM(VisionLLM):
    def __init__(self, reply: str):
        super().__init__()
        self.reply, self.calls = reply, 0

    def generate(self, *a, **k):
        self.calls += 1
        return self.reply

    def stream(self, *a, **k):
        raise NotImplementedError


def test_llm_fallback_only_when_rules_fail():
    llm = JsonLLM('{"intent": "quiz", "topic": "momentum", "n": null, "quiz_kind": "mcq"}')
    assert route("Explain momentum", llm).routed_by == "rules" and llm.calls == 0
    r = route("momentum pls", llm)
    assert (r.intent, r.topic, r.n, r.routed_by) == ("quiz", "momentum", 5, "llm")


def test_bad_llm_output_defaults_to_explain():
    r = route("hmm", JsonLLM("not json"))
    assert (r.intent, r.routed_by) == ("explain", "default")
