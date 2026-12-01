import json
from collections.abc import Iterator

import pytest

from config import Settings
from src.llm import get_llm
from src.llm.base import VisionLLM, extract_json
from src.llm.fallback import FallbackLLM


class Fake(VisionLLM):
    def __init__(self, name: str, fail: bool = False, max_images: int = 3):
        super().__init__(max_images=max_images)
        self.name, self.fail = name, fail

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2):
        if self.fail:
            raise RuntimeError(f"{self.name} down")
        return f"from {self.name}"

    def stream(self, prompt, images=None, system=None, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        if self.fail:
            raise RuntimeError(f"{self.name} down")
        yield f"from {self.name}"


def test_primary_used_when_healthy():
    llm = FallbackLLM(Fake("glm"), Fake("groq"))
    assert llm.generate("q") == "from glm"
    assert "".join(llm.stream("q")) == "from glm"
    assert llm.last_used == "glm"


def test_falls_back_on_error():
    llm = FallbackLLM(Fake("glm", fail=True), Fake("groq"))
    assert llm.generate("q") == "from groq"
    assert "".join(llm.stream("q")) == "from groq"
    assert llm.last_used == "groq"


def test_primary_skipped_during_cooldown():
    primary = Fake("glm", fail=True)
    llm = FallbackLLM(primary, Fake("groq"), cooldown=60)
    llm.generate("q")  # fails -> cooldown starts
    primary.fail = False  # healthy again, but still cooling down
    assert llm.generate("q") == "from groq"
    llm._skip_primary_until = 0  # cooldown over
    assert llm.generate("q") == "from glm"


class Busy(Exception):
    status_code = 429


class Flaky(Fake):
    """Fails with a 429 the first `fails` times, then works."""

    def __init__(self, name, fails):
        super().__init__(name)
        self.fails = fails

    def generate(self, *a, **k):
        if self.fails > 0:
            self.fails -= 1
            raise Busy("rate limited")
        return f"from {self.name}"


def test_both_busy_waits_then_retries():
    slept = []
    llm = FallbackLLM(Flaky("groq", fails=1), Flaky("glm", fails=5), sleep=slept.append)
    assert llm.generate("q") == "from groq"
    assert len(slept) == 1  # one pause between rounds


def test_non_transient_errors_do_not_wait():
    slept = []
    llm = FallbackLLM(Fake("groq", fail=True), Fake("glm", fail=True), sleep=slept.append)
    with pytest.raises(RuntimeError):
        llm.generate("q")
    assert slept == []


def test_image_cap_is_the_stricter_one():
    p, s = Fake("glm", max_images=5), Fake("groq", max_images=3)
    llm = FallbackLLM(p, s)
    assert llm.max_images == p.max_images == s.max_images == 3


def test_missing_primary_key_uses_fallback_only():
    s = Settings(_env_file=None, llm_backend="glm", llm_fallback="groq", glm_api_key="", groq_api_key="x")
    llm = get_llm(s)
    assert llm.name == "groq"


def test_no_fallback_and_no_key_raises():
    s = Settings(_env_file=None, llm_backend="glm", llm_fallback="", glm_api_key="")
    with pytest.raises(ValueError):
        get_llm(s)


@pytest.mark.parametrize(
    "raw",
    ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! Here it is: {"a": 1} Hope that helps.'],
)
def test_extract_json(raw):
    assert json.loads(extract_json(raw)) == {"a": 1}
