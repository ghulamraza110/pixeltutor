"""Check each configured vision LLM backend (keys, model names) with one tiny image request.

Usage:  python scripts\\check_llm.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
from PIL import Image, ImageDraw

from config import get_settings
from src.llm import _build
from src.utils.timing import setup_logging

PROMPT = 'What formula is written in the image? Reply as JSON {"formula": "..."}'


def _explain(e: Exception) -> str:
    msg = str(e)
    if "1305" in msg or "overloaded" in msg:
        return "Z.ai free server is overloaded (code 1305). Your key is fine; try again later. Groq will be used meanwhile."
    if "OTPM" in msg or "TPM" in msg or "tokens per minute" in msg:
        return "Groq per-minute token limit reached. Wait ~1 minute and run again."
    if "401" in msg or "invalid" in msg.lower() and "key" in msg.lower():
        return "API key rejected. Check the key in .env."
    return msg[:300]


def main() -> None:
    setup_logging()
    s = get_settings()
    img = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(img).text((20, 80), "F = m * a", fill="black")

    backends = [b for b in dict.fromkeys([s.llm_backend, s.llm_fallback]) if b]
    print(f"Order: {' -> '.join(backends)}")
    ok = 0
    for i, b in enumerate(backends):
        role = "primary" if i == 0 else "fallback"
        try:
            llm = _build(b, s, retries=3)
            out = llm.generate(PROMPT, [img], json_mode=True, max_tokens=100)
            print(f"  [OK]   {role:8s} {b:6s} {getattr(llm, 'model', '')}: {out}")
            ok += 1
        except Exception as e:  # noqa: BLE001 - report and keep checking the others
            print(f"  [FAIL] {role:8s} {b:6s} {type(e).__name__}: {_explain(e)}")
    if not ok:
        raise SystemExit("No working LLM backend. Add GLM_API_KEY or GROQ_API_KEY to .env")


if __name__ == "__main__":
    main()
