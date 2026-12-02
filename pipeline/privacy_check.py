"""Block a commit that would publish a key or a private family detail. Local only, no model calls.

  python -m pipeline.privacy_check            every tracked file (make privacy)
  python -m pipeline.privacy_check --staged   what the next commit adds (the pre-commit hook; make hooks)

Looks inside every file, binary included, for:
  - any value in .env (keys, the Kaggle username);
  - any term in .private-terms, an untracked list you keep (full names, addresses, private email);
and refuses files that must never be committed (.env, kaggle.json, private keys, .private-terms),
files over 10 MB outside outputs/, and any file over 95 MB (GitHub refuses 100 MB). With --staged it
also checks that the commit's author email is a GitHub no-reply address (FAILURES.md #20).

Only key names and term line numbers are printed, never the values.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

from pipeline.common import config

TERMS_FILE = ".private-terms"
MIN_VALUE_LEN = 4  # shorter .env values would match by accident
MB = 1024 * 1024
MAX_OUTSIDE_OUTPUTS = 10 * MB
MAX_ANY = 95 * MB
NOREPLY = "@users.noreply.github.com"
NEVER_COMMIT = [
    (re.compile(r"(^|/)\.env(\.(?!example$)[^/]+)?$"), "an .env file"),
    (re.compile(r"(^|/)kaggle\.json$"), "Kaggle credentials"),
    (re.compile(r"\.(pem|key|p12|pfx)$"), "a private key or certificate"),
    (re.compile(r"(^|/)id_(rsa|ecdsa|ed25519)$"), "an SSH private key"),
    (re.compile(r"(^|/)\.claude/settings\.local\.json$"), "local Claude Code settings"),
    (re.compile(rf"(^|/){re.escape(TERMS_FILE)}$"), "the private terms list itself"),
]


@dataclass
class Needles:
    """What must not appear: .env values by key name, private terms by line number. Lowercased bytes."""
    secrets: dict[str, bytes]
    terms: dict[int, bytes]
    public: list[str]  # .env names skipped because the value is the repo's GitHub owner


def github_owner(repo: Path) -> str | None:
    """The owner in origin's GitHub URL: already public, because it is the repo's own address."""
    try:
        url = git(repo, "remote", "get-url", "origin").decode("utf-8")
    except subprocess.CalledProcessError:
        return None
    match = re.search(r"github\.com[:/]([^/]+)/", url)  # after any user:token@, so a token is never the owner
    return match.group(1).lower() if match else None


def load_needles(repo: Path) -> Needles:
    env = dotenv_values(repo / ".env") if (repo / ".env").exists() else {}
    values = {name: value.strip().lower() for name, value in env.items()
              if value and len(value.strip()) >= MIN_VALUE_LEN}
    owner = github_owner(repo)
    # e.g. a Kaggle username that is also the GitHub handle: the repo URL publishes it anyway.
    public = sorted(name for name, value in values.items() if value == owner)
    secrets = {name: value.encode("utf-8") for name, value in values.items() if name not in public}
    terms: dict[int, bytes] = {}
    path = repo / TERMS_FILE
    if path.exists():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            term = line.strip()
            if term and not term.startswith("#"):
                terms[n] = term.lower().encode("utf-8")
    return Needles(secrets, terms, public)


def problems(path: str, data: bytes, needles: Needles) -> list[str]:
    """Why this file must not be committed; empty if it may."""
    out = [f"is {what}" for pattern, what in NEVER_COMMIT if pattern.search(path)]
    if len(data) > MAX_ANY:
        out.append(f"is {len(data) / MB:.0f} MB; GitHub refuses files over 100 MB")
    elif len(data) > MAX_OUTSIDE_OUTPUTS and not path.startswith("outputs/"):
        out.append(f"is {len(data) / MB:.0f} MB, outside outputs/ (limit {MAX_OUTSIDE_OUTPUTS // MB} MB)")
    text = data.lower()  # case-insensitive for Latin letters; Ethiopic has no case
    out += [f"contains the value of {name} from .env" for name, value in needles.secrets.items() if value in text]
    out += [f"contains the private term on line {n} of {TERMS_FILE}" for n, term in needles.terms.items()
            if term in text]
    return out


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True).stdout


def paths(repo: Path, staged: bool) -> list[str]:
    """Files the next commit adds or changes (staged), or every tracked file. Index contents, not the disk."""
    if staged:
        out = git(repo, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    else:
        out = git(repo, "ls-files", "-z")
    return [p for p in out.decode("utf-8").split("\0") if p]


def author_problem(repo: Path) -> str | None:
    ident = git(repo, "var", "GIT_AUTHOR_IDENT").decode("utf-8")
    match = re.search(r"<([^>]*)>", ident)
    email = match.group(1) if match else ""
    if email.endswith(NOREPLY):
        return None
    return (f"author email <{email}> is not a GitHub no-reply address, and a public repo publishes it "
            f"(FAILURES.md #20). Set it with: git config user.email <id+username{NOREPLY}>")


def run(repo: Path, staged: bool) -> int:
    needles = load_needles(repo)
    found: list[tuple[str, str]] = []
    if staged and (msg := author_problem(repo)):
        found.append(("commit", msg))
    files = paths(repo, staged)
    for path in files:
        data = git(repo, "show", f":{path}")
        found += [(path, why) for why in problems(path, data, needles)]
    for name in needles.public:
        print(f"note  {name} is not checked: its value is the GitHub owner in the origin URL, already public")
    for path, why in found:
        print(f"BLOCK {path}: {why}")
    scope = "staged" if staged else "tracked"
    terms = f"{len(needles.terms)} private term(s)" if needles.terms else f"no {TERMS_FILE} file"
    print(f"privacy: {len(files)} {scope} file(s) checked against {len(needles.secrets)} .env value(s) and "
          f"{terms}: " + (f"{len(found)} problem(s)" if found else "clean"))
    if found and staged:
        print("Remove these from the commit. If one is a false alarm, commit with --no-verify.")
    return 1 if found else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Block keys and private details from commits.")
    parser.add_argument("--staged", action="store_true", help="check only what the next commit adds")
    args = parser.parse_args()
    try:
        return run(config.ROOT, args.staged)
    except subprocess.CalledProcessError as exc:
        print(f"privacy: git failed: {exc.stderr.decode('utf-8', 'replace').strip()[-300:]}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
