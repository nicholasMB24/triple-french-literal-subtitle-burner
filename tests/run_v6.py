"""Run the whole v6 pipeline on the test clip and write a report.

  venv/bin/python tests/run_v6.py                 # full run
  venv/bin/python tests/run_v6.py --from-words debug/<job>_v6_words.json
                                                  # reuse a transcription, skip Whisper

The report goes to the screen and to tests/output/v6_report.txt.
The clip's French closed-caption track is used ONLY as an answer key to
measure Whisper's accuracy; it is never fed into the pipeline.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import unicodedata
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.services import v6_glossary, v6_output, v6_segmenter, v6_transcription, v6_translation  # noqa: E402
from backend.services.v6_pipeline import dialogue_text  # noqa: E402

CLIPS = ROOT / "tests" / "clips"
CLIP = max(CLIPS.glob("*.mkv"), key=lambda p: p.stat().st_mtime)  # newest clip; override with --clip
OUT = ROOT / "tests" / "output"
FRENCH = {"fr", "fre", "fra"}
REPORT: list[str] = []


def say(line: str = "") -> None:
    print(line, flush=True)
    REPORT.append(line)


def ffprobe_streams(kind: str) -> list[dict]:
    out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams",
                          "-select_streams", kind, str(CLIP)], capture_output=True, text=True).stdout
    return json.loads(out).get("streams", [])


def french_audio_index() -> int:
    for i, s in enumerate(ffprobe_streams("a")):
        if s.get("tags", {}).get("language", "").lower() in FRENCH:
            return i
    raise SystemExit("No French audio track in the clip.")


# ---------------------------------------------------------------- answer key

def answer_key() -> list[tuple[float, float, str]] | None:
    """French closed captions (matches the dub), sound descriptions removed."""
    subs = ffprobe_streams("s")
    pick = None
    for i, s in enumerate(subs):
        tags = s.get("tags", {})
        title = tags.get("title", "").lower()
        if tags.get("language", "").lower() in FRENCH and s.get("codec_name") in {"subrip", "ass", "ssa", "mov_text", "webvtt"} \
                and any(k in title for k in ("cc", "sdh", "malentendant", "dub")):
            pick = i
            break
    if pick is None:
        return None
    tmp = OUT / "answer_key.srt"
    subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-i", str(CLIP), "-map", f"0:s:{pick}", str(tmp)], check=True)
    cues = []
    for block in re.split(r"\n\s*\n", tmp.read_text(encoding="utf-8", errors="replace").replace("\r", "")):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)\n(.*)", block, re.S)
        if not m:
            continue
        g = [int(x) for x in m.groups()[:8]]
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        text = re.sub(r"<[^>]+>|\{[^}]*\}", "", m.group(9))
        text = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", text)          # sound descriptions
        text = re.sub(r"^\s*-\s*", "", text, flags=re.M).replace("\n", " ").strip()
        if text:
            cues.append((start, end, text))
    return cues


def norm(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    text = re.sub(r"[^\w' ]+", " ", text)
    return [w for w in re.split(r"[\s']+", text) if w]


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def accuracy_report(words: list[v6_transcription.Word]) -> None:
    key = answer_key()
    if not key:
        say("No French closed-caption track found, so accuracy could not be measured.")
        return
    ref = [w for _, _, t in key for w in norm(t)]
    hyp = [w for x in words for w in norm(x.text)]
    wer = edit_distance(ref, hyp) / max(1, len(ref))
    say(f"Word error rate vs closed captions: {wer:.1%} ({len(ref)} reference words)")
    say("  (under 10% good, 10-20% usable, over 20% needs work. Captions are sometimes")
    say("   condensed, so a few 'errors' are the captions, not Whisper.)")
    rows = []
    for s, e, t in key:
        r = norm(t)
        h = [w for x in words if s - 0.3 <= (x.start + x.end) / 2 <= e + 0.3 for w in norm(x.text)]
        if r:
            rows.append((edit_distance(r, h) / len(r), s, t, " ".join(h)))
    rows.sort(reverse=True)
    # Timing: for each caption line, find its first two words in our transcript
    # (nearest occurrence within 10 s) and measure how far our start is from the caption's.
    flat = [(n, w.start) for w in words for n in norm(w.text)]
    offsets = []
    pos = 0  # captions and transcript are both in order, so only search forwards
    for s, e, t in key:
        r = norm(t)
        if len(r) < 2:
            continue
        for i in range(pos, len(flat) - 1):
            if flat[i][1] - s > 10:
                break
            if flat[i][0] == r[0] and flat[i + 1][0] == r[1] and flat[i][1] - s > -10:
                offsets.append((flat[i][1] - s, s, t))
                pos = i + 1
                break
    if offsets:
        absd = sorted(abs(o) for o, _, _ in offsets)
        late = [(o, s, t) for o, s, t in offsets if abs(o) > 1.0]
        say(f"Timing vs captions: {len(offsets)} lines checked, median offset "
            f"{absd[len(absd) // 2]:.2f}s, {len(late)} line(s) more than 1 s off")
        for o, s, t in sorted(late, key=lambda x: -abs(x[0]))[:6]:
            say(f"    {s:7.2f}s  {o:+.1f}s  {t}")
    say("5 worst-matching lines:")
    for score, s, t, h in rows[:5]:
        say(f"  {s:7.2f}s  {score:.0%} off")
        say(f"     captions: {t}")
        say(f"     whisper : {h or '(nothing heard)'}")


# ---------------------------------------------------------------- main

def main() -> None:
    global CLIP
    if "--clip" in sys.argv:
        CLIP = Path(sys.argv[sys.argv.index("--clip") + 1])
    SAVED = ROOT / "tests" / "saved_transcripts"
    if "--reuse" in sys.argv and (SAVED / f"{CLIP.stem}.json").exists():
        sys.argv += ["--from-words", str(SAVED / f"{CLIP.stem}.json")]
    if "--from-words" in sys.argv:
        saved = json.loads(Path(sys.argv[sys.argv.index("--from-words") + 1]).read_text(encoding="utf-8"))
        if saved.get("video") and Path(saved["video"]).exists():
            CLIP = Path(saved["video"])
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("_" + sys.argv[sys.argv.index("--tag") + 1]) if "--tag" in sys.argv else ""
    if "--show" in sys.argv:
        show = sys.argv[sys.argv.index("--show") + 1]
    elif CLIP.name.lower().startswith("witch_hat"):
        show = "Witch Hat Atelier"
    else:
        show = v6_glossary.guess_show(CLIP.name)
    job_id = "test_" + uuid.uuid4().hex[:8]
    audio_index = french_audio_index()
    say(f"v6 test run {job_id} on {CLIP.name}, French audio = a:{audio_index}, show = {show}")
    say()

    # 1. Transcription
    if "--from-words" in sys.argv:
        path = Path(sys.argv[sys.argv.index("--from-words") + 1])
        words = v6_transcription.load_words(path)
        speech = v6_transcription.load_speech(path)
        say(f"[1] Reused transcription from {path.name}")
    else:
        say(f"[1] Transcribing with Whisper {v6_transcription.WHISPER_MODEL} (first run is slow while models load)...")
        t0 = time.time()
        seeded = v6_glossary.seed_from_knowledge(show)
        if seeded:
            say(f"    Glossary started from Claude's knowledge of {show}: " + "; ".join(f"{k} = {v}" for k, v in seeded.items()))
        hint = v6_glossary.whisper_hint(show)
        say(f"    Whisper name hint: {hint or '(none yet)'}")
        words, speech = v6_transcription.transcribe_with_speakers(CLIP, audio_index, job_id, hint=hint)
        say(f"    took {time.time() - t0:.0f}s")
        SAVED.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(ROOT / "debug" / f"{job_id}_v6_words.json", SAVED / f"{CLIP.stem}.json")
        from backend.services import v6_vocals
        say(f"    voice isolation: {'ON' if v6_vocals.enabled() else 'off'}")
        try:
            tm = json.loads((ROOT / "debug" / f"{job_id}_v6_words.json").read_text())["timings"]
            say("    step times: " + ", ".join(f"{k}={v}" for k, v in tm.items()))
        except Exception:
            pass
    speakers = sorted({w.speaker for w in words})
    say(f"    {len(words)} words, {len(speakers)} speaker labels: {', '.join(speakers)}")
    accuracy_report(v6_segmenter.prepare_words(words, speech))
    words_file = Path(sys.argv[sys.argv.index("--from-words") + 1]) if "--from-words" in sys.argv \
        else ROOT / "debug" / f"{job_id}_v6_words.json"
    region_words = v6_transcription.load_region_words(words_file) if words_file.exists() else []
    if region_words:
        say()
        say("EXPERIMENT - per-region word timing, scored the same way:")
        accuracy_report(v6_segmenter.prepare_words(region_words, speech))
    say()

    # 2. Segmentation
    say(f"    speech regions from speaker detection: {len(speech)}"
        + ("" if speech else " (none saved - timing check against speech is off)"))
    cues = v6_segmenter.segment(words, speech)
    problems = v6_segmenter.check(cues)
    say(f"[2] {len(cues)} subtitles; rule problems: {len(problems)}")
    for p in problems[:10]:
        say(f"    ! {p}")
    v6_segmenter.write_srt(cues, OUT / "v6_french.srt")
    say("    First 20 subtitles:")
    for c in cues[:20]:
        say(f"    {v6_segmenter.srt_time(c.start)} -> {v6_segmenter.srt_time(c.end)}  {c.speaker:<11} {' / '.join(c.lines)}")
    say()

    if "--no-translate" in sys.argv:
        (OUT / f"{CLIP.stem}{tag}_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
        say(f"Stopped before translation (--no-translate). Report: tests/output/{CLIP.stem}{tag}_report.txt")
        return

    # 3. Glossary + translation
    say(f"[3] Glossary ({v6_glossary.path_for(show).relative_to(ROOT)}):")
    added = v6_glossary.update_from_transcript(show, [c.text for c in cues])
    say(f"    Claude added {len(added)} new term(s): " + ("; ".join(f"{k} = {v}" for k, v in added.items()) or "none"))
    say(f"    Full glossary now: " + "; ".join(f"{k} = {v}" for k, v in v6_glossary.load(show).items()))
    say(f"    Translating with {v6_translation.MODEL}...")
    t0 = time.time()
    translations, usage = v6_translation.translate_lines([c.text for c in cues], job_id,
                                                         glossary=v6_glossary.as_prompt(show))
    say(f"    took {time.time() - t0:.0f}s, {usage.calls} API calls, {usage.retried_lines} lines retried")
    say(f"    tokens: {usage.input_tokens:,} in / {usage.output_tokens:,} out "
        f"(cost shows in platform.claude.com under Usage)")
    fixed = [c.text for c in cues]
    corrections = v6_translation.apply_corrections(fixed, translations)
    for c, text in zip(cues, fixed):
        c.text = text
    say(f"    misheard lines corrected in the French: {len(corrections)}")
    for a, b in corrections:
        say(f"      WHISPER: {a}")
        say(f"      FIXED:   {b}")
    say(f"    idioms flagged: {sum(t.is_idiom for t in translations)}, "
        f"possibly misheard: {sum(t.possibly_misheard for t in translations)}, "
        f"split between speakers: {sum(bool(t.speaker_parts) for t in translations)}")
    say("    All lines:")
    for i in range(len(cues)):
        t = translations[i]
        misheard = ("[CORRECTED]" if t.correction_sure and cues[i].text == t.likely_french
                    else f"[MISHEARD? maybe: {t.likely_french}]" if t.likely_french else "[MISHEARD?]")
        tags = " ".join(x for x, on in (("[IDIOM]", t.is_idiom), (misheard, t.possibly_misheard)) if on)
        if t.speaker_parts:
            tags = (tags + " [SPLIT: 2 SPEAKERS]").strip()
            say(f"    {v6_segmenter.srt_time(cues[i].start)}  {tags}")
            for part in t.speaker_parts:
                say(f"    FR : - {part['french']}")
                say(f"    LIT: - {part['literal']}")
                say(f"    NAT: - {part['natural']}")
        else:
            say(f"    {v6_segmenter.srt_time(cues[i].start)}  {tags}")
            say(f"    FR : {cues[i].text}")
            say(f"    LIT: {t.literal}")
            say(f"    NAT: {t.natural}")
        say()

    # 4. Output
    say("[4] Building subtitle files and MKV...")
    ass = v6_output.write_ass_files(cues, translations, job_id)
    mkv = OUT / f"{CLIP.stem}{tag}_v6.mkv"
    v6_output.build_mkv(CLIP, audio_index, ass, mkv, job_id)
    probe = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries",
                            "stream=codec_type:stream_tags=title:stream_disposition=default",
                            "-of", "compact", str(mkv)], capture_output=True, text=True).stdout
    say("    " + probe.strip().replace("\n", "\n    "))
    busiest = max(cues, key=lambda c: len(c.text))
    frames = v6_output.render_preview_frames(CLIP, ass, (busiest.start + busiest.end) / 2, ROOT / "tests" / "frames")
    say(f"    {len(frames)} preview frames in tests/frames/")
    say(f"    Open in VLC: {mkv}")

    (OUT / f"{CLIP.stem}{tag}_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
    say()
    say(f"Report saved to tests/output/{CLIP.stem}{tag}_report.txt")


if __name__ == "__main__":
    main()
