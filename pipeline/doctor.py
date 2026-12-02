"""`make doctor`: check this machine can run the pipeline, before anything slow starts. No model calls.

  python -m pipeline.doctor

Checks FFmpeg and ffprobe, every filter, encoder and input format the stages use, the bundled font
and the Python version. Also says which .env keys are set, by name only: values are never read out.
A missing key is only a warning, because `make film` on the committed outputs needs none.
Exits 1 if anything `make film` needs is missing.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys

from pipeline import assemble
from pipeline.common import config

# Every FFmpeg filter each script uses. Keep in step with the filter graphs in those scripts.
# common/ffmpeg measures loudness for assemble, music and verify.
FILTERS = {
    "assemble": ["adelay", "aevalsrc", "aformat", "amix", "apad", "aresample", "asplit", "atrim", "concat",
                 "crop", "fade", "format", "loudnorm", "scale", "setsar", "sidechaincompress",
                 "subtitles", "tpad", "volume"],
    "shots": ["crop", "format", "framerate", "scale", "setpts", "tpad", "zoompan"],
    "keyframes": ["drawbox", "format", "scale", "setsar", "xstack"],
    "radio": ["adelay", "aevalsrc", "afade", "aformat", "amix", "apad", "aresample", "asplit", "atrim", "color",
              "concat", "loudnorm", "sidechaincompress", "tremolo", "volume"],
    "common/ffmpeg": ["ebur128"],
}
ENCODERS = {
    "assemble": ["libx264", "aac", "pcm_f32le", "pcm_s24le"],
    "shots": ["libx264", "mjpeg"],
    "keyframes": ["mjpeg"],
    "radio": ["libx264", "aac"],
}
DEMUXERS = {"assemble": ["lavfi"], "radio": ["lavfi"]}
# Why a name is usually missing: FFmpeg was built without the library behind it.
HINTS = {"subtitles": "needs FFmpeg built with libass", "libx264": "needs FFmpeg built with libx264"}

# One entry per line after the header of `ffmpeg -filters`, `-encoders` and `-demuxers`.
FILTER_LINE = re.compile(r"^\s*[.A-Z|]{2,3}\s+(\S+)\s+\S*->\S*")  # " TS. zoompan   V->V   ..."
ENCODER_LINE = re.compile(r"^\s*[VAS][.A-Z]{5}\s+(\S+)")  # " V....D libx264   ..."
DEMUXER_LINE = re.compile(r"^\s*D\S?\s*d?\s+(\S+)")  # " D d lavfi   ..."


def listed(output: str, line: re.Pattern[str]) -> set[str]:
    return {m.group(1) for text in output.splitlines() if (m := line.match(text))}


def missing(required: dict[str, list[str]], available: set[str]) -> dict[str, list[str]]:
    """Each required name that is not available, with the scripts that need it."""
    out: dict[str, list[str]] = {}
    for script, names in required.items():
        for name in names:
            if name not in available:
                out.setdefault(name, []).append(script)
    return out


def ffmpeg_list(kind: str) -> str:
    return subprocess.run(["ffmpeg", "-hide_banner", f"-{kind}"], capture_output=True, text=True, check=True).stdout


def env_keys() -> list[str]:
    """The key names .env.example documents."""
    text = (config.ROOT / ".env.example").read_text(encoding="utf-8")
    return [m.group(1) for m in re.finditer(r"^([A-Z][A-Z0-9_]*)=", text, re.MULTILINE)]


def run() -> int:
    results: list[tuple[str, str, str]] = []  # (ok | warn | FAIL, what, detail)

    def report(level: str, what: str, detail: str) -> None:
        results.append((level, what, detail))
        print(f"{level:<5} {what:<9} {detail}", flush=True)

    tools = {name: shutil.which(name) for name in ("ffmpeg", "ffprobe")}
    for name, path in tools.items():
        report("ok" if path else "FAIL", name, path or "not found on PATH: install FFmpeg (with libass and libx264)")
    if tools["ffmpeg"]:
        version = subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True).stdout
        report("ok", "version", version.splitlines()[0] if version else "unknown")
        for kind, required, pattern in [("filters", FILTERS, FILTER_LINE), ("encoders", ENCODERS, ENCODER_LINE),
                                        ("demuxers", DEMUXERS, DEMUXER_LINE)]:
            gone = missing(required, listed(ffmpeg_list(kind), pattern))
            wanted = sorted({n for names in required.values() for n in names})
            if not gone:
                report("ok", kind, f"all {len(wanted)} the pipeline uses")
            for name, scripts in sorted(gone.items()):
                hint = f"; {HINTS[name]}" if name in HINTS else ""
                report("FAIL", kind, f"{name} missing (used by {', '.join(scripts)}{hint})")

    fonts = sorted((config.ROOT / assemble.FONTS).glob("*.ttf"))
    report("ok" if fonts else "FAIL", "font",
           ", ".join(config.rel(f) for f in fonts) or f"no .ttf in {assemble.FONTS}")

    v = sys.version_info
    level = "ok" if (v.major, v.minor) == (3, 11) else ("warn" if (v.major, v.minor) > (3, 11) else "FAIL")
    report(level, "python", f"{v.major}.{v.minor}.{v.micro} (the pipeline is pinned to 3.11)")

    keys = env_keys()
    unset = [k for k in keys if not config.has_secret(k)]
    if unset:
        report("warn", ".env", f"not set: {', '.join(unset)}. Needed only to call models again; "
                               "make film on the committed outputs needs none")
    else:
        report("ok", ".env", f"all {len(keys)} keys set")

    failed = [r for r in results if r[0] == "FAIL"]
    print("doctor: " + (f"{len(failed)} problem(s); make film would fail" if failed else "ready"))
    return 1 if failed else 0


def main() -> int:
    try:
        return run()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"FAIL {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
