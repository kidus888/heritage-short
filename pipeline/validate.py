"""`make validate`: check storyboard.json against the schema and the rules a schema cannot express."""
from __future__ import annotations

import json
import sys

from pipeline.common import storyboard


def main() -> int:
    path = storyboard.STORYBOARD
    if not path.exists():
        print(f"{path.name} not found: run `python -m pipeline.script draft` first")
        return 1
    doc = json.loads(path.read_text(encoding="utf-8"))
    errors, warnings = storyboard.check(doc)
    for w in warnings:
        print(f"warn  {w}")
    for e in errors:
        print(f"error {e}")
    if errors:
        print(f"{path.name}: {len(errors)} error(s)")
        return 1
    n = storyboard.narration_syllables(doc)
    print(f"{path.name}: valid. {len(doc['shots'])} shots, {n} Amharic syllables "
          f"(~{n / storyboard.SYLLABLES_PER_S:.0f} s of speech), "
          f"characters: {', '.join(c['id'] for c in doc['meta']['characters'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
