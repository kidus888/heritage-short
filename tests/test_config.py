"""Secrets handling and the price table behind cost_equiv_usd."""
from __future__ import annotations

from datetime import date

import pytest

from pipeline.common import config
from pipeline.common.config import secret as real_secret  # bound before the offline fixture patches it


def test_secret_comes_from_the_loaded_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_SECRETS", {"GEMINI_API_KEY": "sk-test"})
    assert real_secret("GEMINI_API_KEY") == "sk-test"


def test_missing_secret_names_the_variable_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_SECRETS", {"OTHER": "sk-other"})
    with pytest.raises(config.MissingSecret, match="GEMINI_API_KEY") as caught:
        real_secret("GEMINI_API_KEY")
    assert "sk-other" not in str(caught.value)


def test_scrub_replaces_every_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_SECRETS", {"A": "sk-aaa", "B": "tok-bbb"})
    assert config.scrub("a=sk-aaa b=tok-bbb") == "a=[redacted] b=[redacted]"


def test_gemini_price_follows_the_date() -> None:
    model = "gemini-3.8-flash"
    now = config.gemini_cost(model, 1_000_000, 1_000_000, today=date(2026, 12, 1))
    later = config.gemini_cost(model, 1_000_000, 1_000_000, today=date(2027, 1, 1))
    assert now == pytest.approx(0.75 + 3.75)
    assert later == pytest.approx(1.50 + 7.50)


def test_unknown_gemini_model_has_no_price() -> None:
    assert config.gemini_cost("gemini-unknown", 10, 10) is None


def test_flux_cost_counts_512_tiles() -> None:
    assert config.flux_klein_cost(1024, 576) == pytest.approx(4 * config.FLUX_USD_PER_OUTPUT_TILE)
    assert config.flux_klein_cost(1024, 576, input_images=2) == pytest.approx(
        4 * config.FLUX_USD_PER_OUTPUT_TILE + 2 * config.FLUX_USD_PER_INPUT_TILE)


@pytest.mark.parametrize("gpus, seconds, usd", [
    (["Tesla T4"], 3600, 0.35),
    (["Tesla T4", "Tesla T4"], 1800, 0.35),
    (["NVIDIA L4"], 3600, 0.56),
    (["Unknown GPU"], 3600, None),
    ([], 3600, None),
])
def test_gpu_cost(gpus: list[str], seconds: float, usd: float | None) -> None:
    assert config.gpu_cost(gpus, seconds) == (pytest.approx(usd) if usd is not None else None)
