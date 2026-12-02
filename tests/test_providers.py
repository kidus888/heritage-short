"""Request shapes and response handling for the providers, with the network replaced by fakes."""
from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from pipeline import smoke_test
from pipeline.common import cloudflare, config, kaggle, retry

JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 32
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32
WEBP = b"RIFF\0\0\0\0WEBPVP8 " + b"\0" * 32


@pytest.fixture
def fake_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "secret", lambda name: f"<{name}>")


@pytest.fixture
def posted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture requests.post; reply with a JPEG the way Workers AI does."""
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kw: Any) -> SimpleNamespace:
        calls.append({"url": url, **kw})
        body = {"success": True, "result": {"image": base64.b64encode(JPEG).decode()}}
        return SimpleNamespace(ok=True, status_code=200, text="", json=lambda: body)

    monkeypatch.setattr(requests, "post", fake_post)
    return calls


@pytest.mark.parametrize("data, ext", [(JPEG, "jpg"), (PNG, "png"), (WEBP, "webp")])
def test_image_ext(data: bytes, ext: str) -> None:
    assert cloudflare.image_ext(data) == ext


def test_image_ext_rejects_other_bytes() -> None:
    with pytest.raises(ValueError):
        cloudflare.image_ext(b"<html>error page</html>")


def test_flux_request_shape(fake_keys: None, posted: list[dict[str, Any]], tmp_path: Path) -> None:
    refs = [tmp_path / "ref_a.jpg", tmp_path / "ref_b.png"]
    refs[0].write_bytes(JPEG)
    refs[1].write_bytes(PNG)
    image = cloudflare.flux("@cf/model", {"prompt": "a donkey", "seed": 7, "width": 1280}, refs)
    assert image == JPEG
    (call,) = posted
    assert call["url"] == "https://api.cloudflare.com/client/v4/accounts/<CLOUDFLARE_ACCOUNT_ID>/ai/run/@cf/model"
    assert call["headers"] == {"Authorization": "Bearer <CLOUDFLARE_API_TOKEN>"}
    files = call["files"]
    # Multipart form even for text fields, every value a string.
    assert files["prompt"] == (None, "a donkey") and files["seed"] == (None, "7") and files["width"] == (None, "1280")
    # References in slot order, each with its MIME type.
    assert files["input_image_0"] == ("ref_a.jpg", JPEG, "image/jpeg")
    assert files["input_image_1"] == ("ref_b.png", PNG, "image/png")
    assert call["timeout"] == cloudflare.TIMEOUT_S


def test_flux_refuses_too_many_references(fake_keys: None, posted: list[dict[str, Any]], tmp_path: Path) -> None:
    refs = [tmp_path / f"r{i}.jpg" for i in range(cloudflare.MAX_REFERENCES + 1)]
    with pytest.raises(ValueError, match="at most"):
        cloudflare.flux("@cf/model", {"prompt": "x"}, refs)
    assert posted == []  # refused before sending anything


@pytest.mark.parametrize("status, retryable", [(429, True), (503, True), (400, False)])
def test_flux_http_errors_are_classified_for_retry(fake_keys: None, monkeypatch: pytest.MonkeyPatch,
                                                   status: int, retryable: bool) -> None:
    resp = requests.Response()
    resp.status_code = status
    resp._content = b'{"errors": ["nope"]}'
    monkeypatch.setattr(requests, "post", lambda url, **kw: resp)
    with pytest.raises(requests.HTTPError) as caught:
        cloudflare.flux("@cf/model", {"prompt": "x"})
    assert retry.is_retryable(caught.value) is retryable


def test_flux_reports_api_errors(fake_keys: None, monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"success": False, "errors": [{"message": "bad input"}]}
    monkeypatch.setattr(requests, "post",
                        lambda url, **kw: SimpleNamespace(ok=True, status_code=200, json=lambda: body))
    with pytest.raises(ValueError, match="bad input"):
        cloudflare.flux("@cf/model", {"prompt": "x"})


def test_smoke_image_uses_the_shared_flux_client(monkeypatch: pytest.MonkeyPatch, runs_log: Path) -> None:
    # The smoke test must exercise the code keyframes.py uses, not a copy of it.
    sent: list[tuple[str, dict[str, Any]]] = []

    def flux(model: str, fields: dict[str, Any], refs: Any = ()) -> bytes:
        sent.append((model, fields))
        return JPEG
    monkeypatch.setattr(cloudflare, "flux", flux)
    written: list[Path] = []
    monkeypatch.setattr(smoke_test, "write_atomic", lambda path, data: written.append(path))
    cfg = smoke_test.load_settings()["image"]
    r = smoke_test.smoke_image(cfg)
    assert sent == [(cfg["model"], {"prompt": cfg["prompt"], "seed": cfg["seed"], **cfg["params"]})]
    assert written[0].suffix == ".jpg"
    assert r.attempt == 1 and runs_log.exists()


@pytest.mark.parametrize("cli_output, state", [
    ('heritage-short-wan has status "KernelWorkerStatus.RUNNING"', "running"),
    ('heritage-short-wan has status "KernelWorkerStatus.COMPLETE"', "complete"),
    ('heritage-short-wan has status "queued"', "queued"),
])
def test_kaggle_status_parsing(monkeypatch: pytest.MonkeyPatch, cli_output: str, state: str) -> None:
    monkeypatch.setattr(kaggle, "cli", lambda *args, **kw: cli_output)
    assert kaggle.status("user/heritage-short-wan") == state


def test_kaggle_status_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "cli", lambda *args, **kw: "404 - Not Found")
    with pytest.raises(kaggle.KaggleError):
        kaggle.status("user/heritage-short-wan")
