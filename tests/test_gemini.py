"""gemini.py with real SDK response objects (google.genai Interaction) from a fake client, offline."""
from __future__ import annotations

import base64
import io
import wave
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai.interactions import Interaction

from pipeline.common import gemini, retry

TEXT_MODEL, TTS_MODEL = "gemini-3.8-flash", "gemini-3.8-flash-tts"  # both in config's price table
USAGE = {"total_input_tokens": 1000, "total_output_tokens": 200, "total_thought_tokens": 50, "total_tokens": 1250}


def wav_b64(seconds: float = 0.5, rate: int = 24000) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))
    return base64.b64encode(buf.getvalue()).decode()


def response(content: dict[str, Any], *, status: str = "completed", usage: dict[str, int] | None = None) -> Interaction:
    data: dict[str, Any] = {"status": status, "steps": [{"type": "model_output", "content": [content]}]}
    if usage is not None:
        data["usage"] = usage
    return Interaction.model_validate(data)


def client(reply: object) -> Any:
    return SimpleNamespace(interactions=SimpleNamespace(create=lambda **kw: reply))


def text(reply: object) -> retry.Result[str]:
    return gemini.generate_text(client(reply), TEXT_MODEL, "prompt", params={}, seed=1)


def speech(reply: object) -> retry.Result[bytes]:
    return gemini.generate_speech(client(reply), TTS_MODEL, "ሰላም", voice="v", style="calm")


def test_text_with_usage_is_priced() -> None:
    r = text(response({"type": "text", "text": " hello "}, usage=USAGE))
    assert r.value == "hello"
    assert r.extra["tokens"] == {"input": 1000, "output": 200, "thought": 50, "total": 1250}
    assert r.cost_equiv_usd is not None and r.cost_equiv_usd > 0


def test_text_without_usage_keeps_the_answer() -> None:
    # The SDK types usage as optional. A paid call that succeeded must not be thrown away for it.
    r = text(response({"type": "text", "text": "hello"}))
    assert r.value == "hello"
    assert r.extra["tokens"] is None and r.cost_equiv_usd is None


def test_speech_without_usage_keeps_the_audio() -> None:
    r = speech(response({"type": "audio", "data": wav_b64(0.5), "mime_type": "audio/wav"}))
    assert r.value.startswith(b"RIFF")
    assert r.extra["audio_s"] == 0.5
    assert r.extra["tokens"] is None and r.cost_equiv_usd is None


def test_speech_with_usage_is_priced() -> None:
    r = speech(response({"type": "audio", "data": wav_b64(), "mime_type": "audio/wav"}, usage=USAGE))
    assert r.extra["tokens"] == {"input": 1000, "output": 200}
    assert r.cost_equiv_usd is not None and r.cost_equiv_usd > 0


def test_an_unfinished_interaction_fails() -> None:
    with pytest.raises(ValueError, match="in_progress"):
        text(response({"type": "text", "text": "hello"}, status="in_progress"))


def test_a_stream_is_refused_and_not_retried() -> None:
    with pytest.raises(TypeError, match="finished interaction") as exc:
        text(iter([]))  # what create() returns when asked to stream
    assert not retry.is_retryable(exc.value)
