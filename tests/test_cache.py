"""The cache key decides whether a model is called, so it must change exactly when an input does."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pipeline.common import cache, config

BASE = {"stage": "narration", "model": "model-a", "prompt": "ሰላም", "seed": 7, "params": {"voice": "v", "rate": 1.0}}


def key(upstream: list[Path] | None = None, **changes: Any) -> str:
    kw = {**BASE, **changes}
    return cache.cache_key(kw["stage"], kw["model"], kw["prompt"], kw["seed"], kw["params"],
                           upstream=upstream or [])


def test_known_key_is_stable() -> None:
    # Every committed output is named by this function. If this value changes, every file in
    # outputs/ becomes a cache miss and `make film` on a fresh clone needs keys again.
    assert key() == "a621a2f5e5031b7d8f89ea834338f9f5819b548f0b756364875d6809244de8a8"


@pytest.mark.parametrize("field, value", [
    ("stage", "keyframes"),
    ("model", "model-b"),
    ("prompt", "ሰላም።"),
    ("seed", 8),
    ("seed", None),
    ("params", {"voice": "w", "rate": 1.0}),
])
def test_each_input_changes_the_key(field: str, value: Any) -> None:
    assert key(**{field: value}) != key()


def test_param_order_does_not_matter() -> None:
    assert key(params={"rate": 1.0, "voice": "v"}) == key()


def test_upstream_content_matters_not_its_name(tmp_path: Path) -> None:
    a, b, c = tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "c.wav"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    c.write_bytes(b"different")
    assert key([a]) == key([b])
    assert key([a]) != key([c])
    assert key([a]) != key()


def test_upstream_order_matters(tmp_path: Path) -> None:
    # Reference images go into numbered slots, so swapping them is a different request.
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    a.write_bytes(b"first")
    b.write_bytes(b"second")
    assert key([a, b]) != key([b, a])


def test_output_path_uses_the_first_eight_hex_digits() -> None:
    k = key()
    assert cache.output_path("narration", "s03", k, "wav") == config.OUTPUTS / "narration" / f"s03-{k[:8]}.wav"


def test_write_atomic_leaves_no_temp_file(tmp_path: Path) -> None:
    out = tmp_path / "deep" / "s01-12345678.wav"
    cache.write_atomic(out, b"audio")
    assert out.read_bytes() == b"audio"
    assert [p.name for p in out.parent.iterdir()] == [out.name]


def test_version_zero_leaves_every_existing_key_alone() -> None:
    assert cache.cache_key("s", "m", "p", 1, {}, version=0) == cache.cache_key("s", "m", "p", 1, {})


def test_a_version_bump_changes_the_key() -> None:
    keys = {cache.cache_key("s", "m", "p", 1, {}, version=v) for v in (0, 1, 2)}
    assert len(keys) == 3
