"""privacy_check.py: what blocks a commit. Uses throwaway git repos with fake keys, never the real .env."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from pipeline import privacy_check as pc

FAKE_KEY = "sk-test-0123456789"
NOREPLY_EMAIL = "1+someone@users.noreply.github.com"


def needles(secrets: dict[str, str] | None = None, terms: dict[int, str] | None = None) -> pc.Needles:
    return pc.Needles({k: v.lower().encode() for k, v in (secrets or {}).items()},
                      {n: t.lower().encode() for n, t in (terms or {}).items()}, [])


def test_a_clean_file_passes() -> None:
    assert pc.problems("pipeline/x.py", b"print('hello')", needles({"GEMINI_API_KEY": FAKE_KEY})) == []


def test_an_env_value_is_found_and_named_not_shown() -> None:
    line = f'{{"error": "bad key {FAKE_KEY}"}}'.encode()
    found = pc.problems("runs.jsonl", line, needles({"GEMINI_API_KEY": FAKE_KEY}))
    assert found == ["contains the value of GEMINI_API_KEY from .env"]
    assert FAKE_KEY not in found[0]


def test_terms_ignore_case_and_work_in_amharic() -> None:
    n = needles(terms={3: "Almaz Test", 4: "አልማዝ"})
    assert pc.problems("story/notes.md", b"by ALMAZ test", n) == [
        "contains the private term on line 3 of .private-terms"]
    assert pc.problems("story/notes.md", "ስለ አልማዝ".encode(), n) == [
        "contains the private term on line 4 of .private-terms"]


def test_binary_files_are_searched_too() -> None:
    data = b"\x00\x01ftypmp42" + b"\x00" * 16 + b"username/heritage-short-wan" + b"\xff" * 8
    assert pc.problems("outputs/x.mp4", data, needles(terms={1: "username/"})) != []


@pytest.mark.parametrize("path", [".env", "sub/.env", ".env.local", "kaggle.json", "home/.kaggle/kaggle.json",
                                  "id_ed25519", "certs/server.key", "server.pem", ".claude/settings.local.json",
                                  ".private-terms"])
def test_files_that_must_never_be_committed(path: str) -> None:
    assert pc.problems(path, b"", needles()) != []


@pytest.mark.parametrize("path", [".env.example", ".private-terms.example", "id_ed25519.pub", "notes.env.md",
                                  "pipeline/keyframes.py"])
def test_look_alikes_are_allowed(path: str) -> None:
    assert pc.problems(path, b"", needles()) == []


def test_size_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pc, "MAX_OUTSIDE_OUTPUTS", 10)
    monkeypatch.setattr(pc, "MAX_ANY", 100)
    assert pc.problems("outputs/assemble/film.mp4", b"x" * 50, needles()) == []  # films live in outputs/
    assert pc.problems("film.mp4", b"x" * 50, needles())[0].endswith("outside outputs/ (limit 0 MB)")
    assert "GitHub refuses" in pc.problems("outputs/huge.mp4", b"x" * 101, needles())[0]


@pytest.mark.parametrize("url, owner", [
    ("git@github.com:someone/heritage-short.git", "someone"),
    ("https://github.com/someone/heritage-short", "someone"),
    (f"https://x-access-token:{FAKE_KEY}@github.com/someone/heritage-short.git", "someone"),
    ("https://gitlab.com/someone/heritage-short.git", None),
])
def test_github_owner(tmp_path: Path, url: str, owner: str | None) -> None:
    repo = new_repo(tmp_path)
    git(repo, "remote", "add", "origin", url)
    assert pc.github_owner(repo) == owner


# --- with a real git repository ------------------------------------------------------------------

def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def new_repo(tmp_path: Path, email: str = NOREPLY_EMAIL) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", email)
    (repo / ".env").write_text(f"GEMINI_API_KEY={FAKE_KEY}\nKAGGLE_USERNAME=someone\nSHORT=ab\n", encoding="utf-8")
    (repo / ".private-terms").write_text("# family\n\nAlmaz Test\n", encoding="utf-8")
    return repo


def stage(repo: Path, name: str, text: str, force: bool = False) -> None:
    (repo / name).write_text(text, encoding="utf-8")
    git(repo, "add", *(["-f"] if force else []), name)


def test_needles_from_env_and_terms_file(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    n = pc.load_needles(repo)
    assert set(n.secrets) == {"GEMINI_API_KEY", "KAGGLE_USERNAME"}  # SHORT is too short to search for
    assert n.terms == {3: b"almaz test"}  # comment and blank lines skipped, line numbers kept


def test_the_github_owner_is_not_treated_as_secret(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    git(repo, "remote", "add", "origin", "git@github.com:someone/heritage-short.git")
    n = pc.load_needles(repo)
    assert n.public == ["KAGGLE_USERNAME"] and "KAGGLE_USERNAME" not in n.secrets
    assert "GEMINI_API_KEY" in n.secrets


def test_staged_key_blocks_the_commit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = new_repo(tmp_path)
    stage(repo, "notes.md", f"debugging with {FAKE_KEY}\n")
    assert pc.run(repo, staged=True) == 1
    out = capsys.readouterr().out
    assert "BLOCK notes.md: contains the value of GEMINI_API_KEY" in out
    assert FAKE_KEY not in out


def test_staged_term_blocks_the_commit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = new_repo(tmp_path)
    stage(repo, "story.md", "A story about almaz test.\n")
    assert pc.run(repo, staged=True) == 1
    assert "private term on line 3" in capsys.readouterr().out


def test_a_clean_commit_passes(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    stage(repo, "story.md", "A story about grandmother.\n")
    assert pc.run(repo, staged=True) == 0


def test_the_index_is_checked_not_the_disk(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    stage(repo, "story.md", "clean\n")
    (repo / "story.md").write_text(f"{FAKE_KEY}\n", encoding="utf-8")  # changed on disk, not staged
    assert pc.run(repo, staged=True) == 0


def test_force_added_env_file_is_blocked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = new_repo(tmp_path)
    git(repo, "add", "-f", ".env")
    assert pc.run(repo, staged=True) == 1
    assert "BLOCK .env: is an .env file" in capsys.readouterr().out


def test_a_personal_author_email_is_blocked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = new_repo(tmp_path, email="someone@gmail.example")
    stage(repo, "story.md", "clean\n")
    assert pc.run(repo, staged=True) == 1
    assert "not a GitHub no-reply address" in capsys.readouterr().out


def test_the_full_audit_checks_every_tracked_file(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    stage(repo, "a.md", "clean\n")
    git(repo, "commit", "-q", "-m", "a", "--no-verify")
    stage(repo, "b.md", f"{FAKE_KEY}\n")
    git(repo, "commit", "-q", "-m", "b", "--no-verify")
    assert pc.paths(repo, staged=True) == []  # nothing staged
    assert pc.run(repo, staged=False) == 1   # but b.md is tracked
