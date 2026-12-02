"""Assemble: cut, mix, subtitle and loudness-normalise the film in 16:9 and 9:16. Local FFmpeg only.

  python -m pipeline.assemble

Picture: a black lead-in, the shot clips (shots.final_clip) with hard cuts, then the end card and
credits on black. English subtitles are burned in from narration.en, timed to each line's speech.
Sound: narration at each shot's start; the chosen score enters where the music cues say, follows
them (enter, hold, build, peak, resolve, out) and ducks under the voice; then two-pass loudnorm to
-14 LUFS integrated, -1 dBTP measured on the delivered files. Outputs, cached on every input, in
outputs/assemble/.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pipeline import music, narration, shots
from pipeline.common import config, storyboard
from pipeline.common.cache import cache_key, output_path
from pipeline.radio import DRONE, DUCK, LEAD_IN_S

STAGE = "assemble"
FONTS = "assets/fonts"  # Abyssinica SIL (OFL): Ethiopic and Latin, bundled so every machine renders the same
FONT = "Abyssinica SIL"
FADE_S = 0.5
CREDITS_S = 3.0
SAMPLE_RATE = 48000
TARGET = {"I": -14.0, "TP": -1.0, "LRA": 11.0}  # TP is the limit for the delivered (AAC) files
# loudnorm aims lower than TARGET["TP"]: at -1.0 the AAC encode overshot to -0.8 dBTP (2026-11-26).
LOUDNORM_TP = -1.5
VOICE_LUFS, MUSIC_LUFS = -16.0, -20.0  # stems before mixing; the cue envelope sets the bed below this
LEVELS = {"none": 0.0, "enter": 0.5, "hold": 0.5, "build": 0.7, "peak": 0.85, "resolve": 0.5, "out": 0.3}
FORMATS = {
    "16x9": {"crop": "1252:704", "size": (1280, 720), "font": 34, "card": 44, "credit": 24,
             "margin_v": 40, "margin_lr": 80, "chars": 42},
    "9x16": {"crop": "396:704", "size": (720, 1280), "font": 40, "card": 42, "credit": 26,
             "margin_v": 260, "margin_lr": 50, "chars": 28},
}


def rel(path: Path) -> str:
    return str(path.relative_to(config.ROOT))


def ffmpeg(args: list[str]) -> str:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", *args], capture_output=True, text=True,
                          cwd=config.ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[-1200:]}")
    return proc.stderr


def lufs(path: Path) -> float:
    err = ffmpeg(["-i", str(path), "-af", "ebur128", "-f", "null", "-"])
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", err)[-1])


# --- timeline ------------------------------------------------------------------------------------

def timeline(doc: dict[str, Any]) -> list[tuple[dict[str, Any], float, float]]:
    """(shot, start, length) in film seconds. Lengths are the clips' exact frame counts."""
    fps, t, out = doc["meta"]["fps"], LEAD_IN_S, []
    for shot in doc["shots"]:
        length = shots.frames(doc, shot) / fps
        out.append((shot, t, length))
        t += length
    return out


def total_s(doc: dict[str, Any]) -> float:
    shot, start, length = timeline(doc)[-1]
    credits = CREDITS_S if doc["end_card"].get("credits") else 0.0
    return round(start + length + doc["end_card"]["duration_s"] + credits, 3)


def music_points(doc: dict[str, Any]) -> list[tuple[float, float]]:
    """Music gain over film time: each shot moves from the current level to its cue's level."""
    points, level = [(0.0, 0.0)], 0.0
    for shot, start, length in timeline(doc):
        target = LEVELS[shot["music_cue"]]
        reach = start + (min(1.5, length) if shot["music_cue"] == "peak" else length)
        points += [(start, level), (reach, target)]
        level = target
    shot, start, length = timeline(doc)[-1]
    return points + [(start + length, level), (total_s(doc), 0.0)]


def envelope(points: list[tuple[float, float]]) -> str:
    """A piecewise-linear FFmpeg expression in t through the points."""
    expr = f"{points[-1][1]:.4f}"
    for (t0, g0), (t1, g1) in reversed(list(zip(points, points[1:]))):
        if t1 - t0 < 1e-3:
            continue
        expr = f"if(lt(t,{t1:.3f}),{g0:.4f}+({g1 - g0:.4f})*(t-{t0:.3f})/{t1 - t0:.3f},{expr})"
    return expr


def music_start(doc: dict[str, Any]) -> float:
    """The score starts playing where it first enters, so its opening lines up with the entry."""
    return next((start for shot, start, _ in timeline(doc) if shot["music_cue"] != "none"), LEAD_IN_S)


# --- subtitles -----------------------------------------------------------------------------------

def cues(doc: dict[str, Any], chars: int) -> list[tuple[float, float, str]]:
    """English cues of at most two lines of `chars`, timed over each shot's measured speech."""
    out = []
    for shot, start, _ in timeline(doc):
        speech = narration.wav_seconds(narration.wav_path(doc, shot))
        lines = textwrap.wrap(shot["narration"]["en"], chars)
        groups = [lines[i:i + 2] for i in range(0, len(lines), 2)]
        weights = [sum(len(line) for line in g) for g in groups]
        t = start
        for i, (g, w) in enumerate(zip(groups, weights)):
            length = speech * w / sum(weights) + (0.3 if i == len(groups) - 1 else 0.0)
            out.append((t, t + length, "\n".join(g)))
            t += length
    return out


def ass_time(t: float) -> str:
    cs = round(t * 100)
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass(doc: dict[str, Any], fmt: dict[str, Any]) -> str:
    w, h = fmt["size"]
    style = ("Style: {name},{font},{size},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,"
             "{outline},1,{align},{ml},{ml},{mv},1")
    clean = lambda s: s.replace("{", "(").replace("}", ")").replace("\n", r"\N")  # noqa: E731
    events = [f"Dialogue: 0,{ass_time(a)},{ass_time(b)},Sub,,0,0,0,,{clean(text)}"
              for a, b, text in cues(doc, fmt["chars"])]
    shot, start, length = timeline(doc)[-1]
    card_a = start + length
    card_b = card_a + doc["end_card"]["duration_s"]
    ec = doc["end_card"]
    am = r"\N".join(textwrap.wrap(ec["text_am"], fmt["chars"]))
    en = r"\N".join(textwrap.wrap(ec["text_en"], fmt["chars"] + 6))
    small = round(fmt["card"] * 0.72)
    events.append(f"Dialogue: 0,{ass_time(card_a)},{ass_time(card_b)},Card,,0,0,0,,"
                  rf"{{\fad(400,300)}}{clean(am)}\N{{\fs{small}}}{clean(en)}")
    if ec.get("credits"):
        lines = [r"\N".join(textwrap.wrap(c, fmt["chars"] + 22)) for c in ec["credits"]]
        events.append(f"Dialogue: 0,{ass_time(card_b)},{ass_time(total_s(doc))},Credits,,0,0,0,,"
                      rf"{{\fad(300,400)}}" + r"\N".join(clean(c) for c in lines))
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {w}", f"PlayResY: {h}", "WrapStyle: 2",
        "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        style.format(name="Sub", font=FONT, size=fmt["font"], outline=2.5, align=2, ml=fmt["margin_lr"],
                     mv=fmt["margin_v"]),
        style.format(name="Card", font=FONT, size=fmt["card"], outline=0, align=5, ml=fmt["margin_lr"], mv=0),
        style.format(name="Credits", font=FONT, size=fmt["credit"], outline=0, align=5, ml=fmt["margin_lr"], mv=0),
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        *events, "",
    ])


def srt(doc: dict[str, Any]) -> str:
    def stamp(t: float) -> str:
        ms = round(t * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    blocks = [f"{i}\n{stamp(a)} --> {stamp(b)}\n{text}\n" for i, (a, b, text) in
              enumerate(cues(doc, FORMATS["16x9"]["chars"]), start=1)]
    return "\n".join(blocks)


# --- sound ---------------------------------------------------------------------------------------

def voice_track(doc: dict[str, Any], out: Path) -> None:
    parts, labels, inputs = [], [], []
    for i, (shot, _, length) in enumerate(timeline(doc)):
        inputs += ["-i", str(narration.wav_path(doc, shot))]
        parts.append(f"[{i}:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=mono,"
                     f"apad=whole_dur={length:.4f},atrim=duration={length:.4f}[v{i}]")
        labels.append(f"[v{i}]")
    n = len(labels)
    graph = ";".join(parts + ["".join(labels) + f"concat=n={n}:v=0:a=1,adelay={round(LEAD_IN_S * 1000)},"
                              f"apad=whole_dur={total_s(doc)},atrim=duration={total_s(doc)}[out]"])
    ffmpeg([*inputs, "-filter_complex", graph, "-map", "[out]", "-c:a", "pcm_f32le", str(out)])


def mix(doc: dict[str, Any], voice: Path, score: Path | None, out: Path) -> dict[str, Any]:
    """Voice plus the cue-shaped, ducked score, normalised in two passes. Returns the measurements."""
    total = total_s(doc)
    voice_gain = VOICE_LUFS - lufs(voice)
    if score is not None:
        music_in = ["-i", str(score)]
        music_gain = MUSIC_LUFS - lufs(score)
    else:  # no score yet: the radio drone stands in so the cut can still be checked
        music_in = ["-f", "lavfi", "-i", f"aevalsrc=exprs={DRONE}:s={SAMPLE_RATE}:d={total}"]
        music_gain = 0.0
    delay = round(music_start(doc) * 1000)
    graph = ";".join([
        f"[0:a]volume={voice_gain:.2f}dB,aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo,"
        f"asplit=2[vo][sc]",
        f"[1:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,volume={music_gain:.2f}dB,"
        f"adelay=delays={delay}:all=1,apad=whole_dur={total},atrim=duration={total},"
        f"volume='{envelope(music_points(doc))}':eval=frame[mu]",
        f"[mu][sc]sidechaincompress={DUCK}[duck]",
        f"[vo][duck]amix=inputs=2:normalize=0,atrim=duration={total}[out]",
    ])
    pre = out.with_name("pre-" + out.name)
    ffmpeg(["-i", str(voice), *music_in, "-filter_complex", graph, "-map", "[out]", "-c:a", "pcm_f32le", str(pre)])
    loudnorm = f"loudnorm=I={TARGET['I']}:TP={LOUDNORM_TP}:LRA={TARGET['LRA']}"
    err = ffmpeg(["-i", str(pre), "-af", f"{loudnorm}:print_format=json", "-f", "null", "-"])
    m = json.loads(err[err.rindex("{"):err.rindex("}") + 1])
    second = (f"{loudnorm}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
              f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true,"
              f"aresample={SAMPLE_RATE}")
    ffmpeg(["-i", str(pre), "-af", second, "-c:a", "pcm_s24le", str(out)])
    return {"voice_gain_db": round(voice_gain, 2), "music_gain_db": round(music_gain, 2), "first_pass": m}


def measure(path: Path) -> dict[str, float]:
    err = ffmpeg(["-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"])
    summary = err[err.rindex("Summary:"):]
    get = lambda label: float(re.search(rf"{label}:\s+(-?[\d.]+)", summary).group(1))  # noqa: E731
    shorts = [float(x) for x in re.findall(r"\bS:\s*(-?[\d.]+)", err[:err.rindex("Summary:")]) if float(x) > -70]
    return {"I": get("I"), "LRA": get("LRA"), "true_peak": get("Peak"), "max_short_term": max(shorts)}


# --- picture -------------------------------------------------------------------------------------

def render(doc: dict[str, Any], fmt_name: str, clips: list[Path], subs: Path, audio: Path, out: Path) -> None:
    fmt = FORMATS[fmt_name]
    w, h = fmt["size"]
    shots_end = timeline(doc)[-1][1] + timeline(doc)[-1][2]
    tail = total_s(doc) - shots_end
    n = len(clips)
    graph = ("".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0,crop={fmt['crop']},"
             f"scale={w}:{h}:flags=lanczos,setsar=1,"
             f"tpad=start_duration={LEAD_IN_S}:stop_duration={tail:.3f}:color=black,"
             f"fade=t=in:st={LEAD_IN_S}:d={FADE_S},fade=t=out:st={shots_end - FADE_S:.3f}:d={FADE_S},"
             f"subtitles=filename={rel(subs)}:fontsdir={FONTS},format=yuv420p[v]")
    inputs = [arg for clip in clips for arg in ("-i", str(clip))]
    tmp = out.with_name("tmp-" + out.name)
    ffmpeg([*inputs, "-i", str(audio), "-filter_complex", graph, "-map", "[v]", "-map", f"{n}:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", str(doc["meta"]["fps"]),
            "-c:a", "aac", "-b:a", "192k", "-t", f"{total_s(doc)}", "-movflags", "+faststart", "-f", "mp4", str(tmp)])
    tmp.replace(out)


@dataclass
class Plan:
    """Everything the films are made from, and where they go. verify.py finds the films the same way."""
    key: str
    clips: list[Path]
    sources: list[str]  # "wan" or "ken burns", per shot
    wavs: list[Path]
    score: Path | None  # None: no score yet, the radio drone stands in
    texts: dict[str, str]  # ASS subtitles per format
    films: dict[str, Path]  # per format


def plan(doc: dict[str, Any]) -> Plan:
    """Raises FileNotFoundError if narration is missing. Renders any missing Ken Burns clip (FFmpeg only)."""
    clips_and_sources = [shots.final_clip(doc, shot) for shot in doc["shots"]]
    wavs = [narration.wav_path(doc, shot) for shot in doc["shots"]]
    missing = [rel(w) for w in wavs if not w.exists()]
    if missing:
        raise FileNotFoundError(f"narration missing ({', '.join(missing)}): run make narration")
    score = music.chosen(doc)
    clips = [c for c, _ in clips_and_sources]
    texts = {name: ass(doc, fmt) for name, fmt in FORMATS.items()}
    settings = {"lead_in": LEAD_IN_S, "fade": FADE_S, "credits_s": CREDITS_S, "target": TARGET,
                "loudnorm_tp": LOUDNORM_TP,
                "stems": [VOICE_LUFS, MUSIC_LUFS], "levels": LEVELS, "duck": DUCK, "formats": FORMATS,
                "envelope": envelope(music_points(doc)), "music_start": music_start(doc), "ass": texts,
                "placeholder_music": score is None}
    upstream = [*clips, *wavs, *([score] if score else [])]
    key = cache_key(STAGE, "ffmpeg", json.dumps(settings, sort_keys=True, ensure_ascii=False), None, {},
                    upstream=upstream)
    films = {name: output_path(STAGE, f"film_{name}", key, "mp4") for name in FORMATS}
    return Plan(key, clips, [src for _, src in clips_and_sources], wavs, score, texts, films)


def main() -> int:
    try:
        doc = storyboard.load()
        p = plan(doc)
    except (storyboard.InvalidStoryboard, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"FAIL {type(exc).__name__}: {exc}")
        return 1
    key, clips, score, texts, films = p.key, p.clips, p.score, p.texts, p.films
    print("shots: " + ", ".join(f"{s['id']} {src}" for s, src in zip(doc["shots"], p.sources)))
    print(f"music: {rel(score) if score else 'PLACEHOLDER drone (no score yet: run make music)'}; "
          f"film {total_s(doc):.1f} s")
    if all(p.exists() for p in films.values()):
        for name, path in films.items():
            print(f"cache hit: {rel(path)}")
        return 0

    out_dir = films["16x9"].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    srt_path = output_path(STAGE, "subtitles", key, "srt")
    srt_path.write_text(srt(doc), encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp_dir = Path(tmp)
        voice, audio = tmp_dir / "voice.wav", tmp_dir / "mix.wav"
        voice_track(doc, voice)
        gains = mix(doc, voice, score, audio)
        for name, fmt in FORMATS.items():
            subs = output_path(STAGE, f"subtitles_{name}", key, "ass")
            subs.write_text(texts[name], encoding="utf-8")
            render(doc, name, clips, subs, audio, films[name])
            print(f"wrote {rel(films[name])}")
    print(f"subtitles: {rel(srt_path)}")
    print(f"stems: voice {gains['voice_gain_db']:+.1f} dB, music {gains['music_gain_db']:+.1f} dB; "
          f"before loudnorm {gains['first_pass']['input_i']} LUFS")
    for name, path in films.items():  # what is delivered, after the AAC encode
        loud = measure(path)
        ok = abs(loud["I"] - TARGET["I"]) <= 1.0 and loud["true_peak"] <= TARGET["TP"]
        print(f"loudness {name}: I {loud['I']} LUFS (target {TARGET['I']}), true peak {loud['true_peak']} dBTP "
              f"(max {TARGET['TP']}), LRA {loud['LRA']} LU, max short-term {loud['max_short_term']} LUFS "
              f"-> {'ok' if ok else 'CHECK'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
