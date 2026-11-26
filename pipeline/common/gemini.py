"""Gemini client plus one text call and one speech call, shared by every Gemini stage.

Each function makes exactly one request; wrap it in call_with_retry / call_with_fallback.
"""
from __future__ import annotations

import base64
import io
import wave
from typing import Any

from google import genai
from google.genai import types

from pipeline.common import config
from pipeline.common.retry import Result

TIMEOUT_S = 120


def client() -> genai.Client:
    # The TTS docs require v1beta. SDK retries are off so every attempt goes
    # through call_with_retry and gets its own log line.
    return genai.Client(
        api_key=config.secret("GEMINI_API_KEY"),
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=TIMEOUT_S * 1000,  # milliseconds
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _check_status(interaction: Any) -> None:
    if interaction.status != "completed":
        raise ValueError(f"interaction ended with status {interaction.status!r}")


def generate_text(
    client: genai.Client,
    model: str,
    prompt: str,
    *,
    params: dict[str, Any],
    seed: int | None,
    system_instruction: str | None = None,
    json_schema: dict[str, Any] | None = None,
) -> Result[str]:
    """One text call. With json_schema the reply is JSON that follows it (not fully enforced)."""
    request: dict[str, Any] = {
        "model": model,
        "input": prompt,
        "generation_config": {**params, **({"seed": seed} if seed is not None else {})},
        "store": False,  # keep nothing server-side
    }
    if system_instruction:
        request["system_instruction"] = system_instruction
    if json_schema is not None:
        request["response_format"] = {"type": "text", "mime_type": "application/json", "schema": json_schema}
    interaction = client.interactions.create(**request)
    _check_status(interaction)
    text = (interaction.output_text or "").strip()
    if not text:
        raise ValueError("empty text response")
    usage = interaction.usage
    tokens = {
        "input": usage.total_input_tokens or 0,
        "output": usage.total_output_tokens or 0,
        "thought": usage.total_thought_tokens or 0,
        "total": usage.total_tokens,
    }
    # Thinking tokens are billed at the output rate.
    cost = config.gemini_cost(model, tokens["input"], tokens["output"] + tokens["thought"])
    return Result(text, cost, extra={"tokens": tokens})


def generate_speech(
    client: genai.Client,
    model: str,
    text: str,
    *,
    voice: str,
    style: str,
    mime_type: str = "audio/wav",
) -> Result[bytes]:
    """One TTS call returning WAV bytes. Style goes in a speech_metadata annotation:
    anything in the text itself is spoken."""
    interaction = client.interactions.create(
        model=model,
        input=[{
            "type": "user_input",
            "content": [{
                "type": "text",
                "text": text,
                "annotations": [{"type": "speech_metadata", "style": style}],
            }],
        }],
        response_format={"type": "audio", "mime_type": mime_type},
        generation_config={"speech_config": [{"voice": voice}]},
        store=False,
    )
    _check_status(interaction)
    if interaction.output_audio is None or not interaction.output_audio.data:
        raise ValueError("no audio in response")
    audio = base64.b64decode(interaction.output_audio.data)
    with wave.open(io.BytesIO(audio)) as w:  # raises if it is not a WAV
        duration_s = w.getnframes() / w.getframerate()
        fmt = f"{w.getframerate()} Hz, {w.getnchannels()} ch, {8 * w.getsampwidth()}-bit"
    usage = interaction.usage
    tokens = {"input": usage.total_input_tokens or 0, "output": usage.total_output_tokens or 0}
    cost = config.gemini_cost(model, tokens["input"], tokens["output"])
    return Result(audio, cost, extra={"tokens": tokens, "audio_s": round(duration_s, 3), "format": fmt})
