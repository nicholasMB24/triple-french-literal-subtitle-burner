"""v6 step 2: speaker-labelled words -> readable subtitle lines.

Plain Python, no AI. Rules:
  * a new subtitle whenever the speaker changes
  * at most 2 lines of 42 characters
  * on screen for at least 1 second and at most 6 seconds
  * prefer breaking at punctuation and at pauses longer than 0.4 s
  * never split a word
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from backend.services.v6_transcription import Word

MAX_LINE = 42
MAX_LINES = 2
MIN_DURATION = 1.0
MAX_DURATION = 6.0
PAUSE = 0.4          # a gap this long is a good place to break
HARD_PAUSE = 1.5     # a gap this long always starts a new subtitle
END_PADDING = 0.3    # keep text up a little after the last word, if there is room
MIN_GAP = 0.05       # never let one subtitle touch the next

_SENTENCE_END = (".", "!", "?", "…")
_CLAUSE_END = _SENTENCE_END + (",", ";", ":")
_NO_SPACE_BEFORE = {".", ",", "!", "?", "…", ";", ":", ")", "»"}


@dataclass
class Cue:
    start: float
    end: float
    speaker: str
    text: str           # one line; use .lines for the wrapped version

    @property
    def lines(self) -> list[str]:
        return wrap(self.text)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def join_words(words: list[Word]) -> str:
    out = ""
    for w in words:
        t = w.text.strip()
        if not out:
            out = t
        elif t in _NO_SPACE_BEFORE or t.startswith("'") or out.endswith(("'", "’", "«", "(")):
            out += t if t not in {"?", "!", ";", ":", "»"} else " " + t  # French spacing before ? ! ; : »
        else:
            out += " " + t
    return out


def wrap(text: str) -> list[str]:
    """Split text into at most 2 balanced lines without breaking words."""
    if len(text) <= MAX_LINE:
        return [text]
    words = text.split(" ")
    best: tuple[int, list[str]] | None = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        longest = max(len(a), len(b))
        if best is None or longest < best[0]:
            best = (longest, [a, b])
    return best[1] if best else [text]


def _fits(words: list[Word]) -> bool:
    text = join_words(words)
    lines = wrap(text)
    return (
        len(lines) <= MAX_LINES
        and all(len(l) <= MAX_LINE for l in lines)
        and (words[-1].end - words[0].start) <= MAX_DURATION
    )


def _gap(a: Word, b: Word) -> float:
    return b.start - a.end


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def _best_break(cur: list[Word]) -> int:
    """Index to split `cur` at (cur[:i] becomes a subtitle).

    1. after the last full stop / ? / ! (anywhere)
    2. after the last comma or pause, if that doesn't leave a tiny first part
    3. otherwise carry the last few words over, so the next subtitle never
       starts with a lonely 1-2 word fragment
    """
    n = len(cur)
    for i in range(n - 1, 0, -1):
        if cur[i - 1].text.endswith(_SENTENCE_END):
            return i
    floor = max(1, n // 3)
    for i in range(n - 1, floor - 1, -1):
        if cur[i - 1].text.endswith(_CLAUSE_END) or _gap(cur[i - 1], cur[i]) >= PAUSE:
            return i
    return max(1, n - 3)


def _segment_run(run: list[Word]) -> list[list[Word]]:
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in run:
        if cur:
            gap = _gap(cur[-1], w)
            if gap >= HARD_PAUSE or (gap >= PAUSE and cur[-1].text.endswith(_SENTENCE_END)):
                groups.append(cur)
                cur = []
            elif not _fits(cur + [w]):
                i = _best_break(cur)
                groups.append(cur[:i])
                cur = cur[i:]
                if cur and not _fits(cur + [w]):
                    groups.append(cur)
                    cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def max_word_seconds(text: str) -> float:
    """A generous upper limit for how long one spoken word can last."""
    letters = sum(ch.isalnum() for ch in text)
    return min(1.5, 0.3 + 0.1 * letters)


def _fix_word_lengths(words: list[Word], speech: list | None = None) -> list[Word]:
    """The word-timing model sometimes stretches a word across music or silence
    (e.g. 'garantie' lasting 9.8 s), which shows subtitles at the wrong time.

    Without speech regions: keep the start, shorten the end.
    With speech regions (from speaker detection): put the word in the stretch of
    real speech it overlaps most (same speaker preferred).
    """
    regions = [(float(r[0]), float(r[1]), (r[2] if len(r) > 2 else None)) for r in (speech or [])]
    out: list[Word] = []
    i = 0
    while i < len(words):
        w = words[i]
        limit = max_word_seconds(w.text)
        if w.end - w.start <= limit or not any(c.isalnum() for c in w.text):
            out.append(w)
            i += 1
            continue

        nxt = words[i + 1] if i + 1 < len(words) else None
        if (w.end - w.start > 3.0 and out and out[-1].text.endswith(_SENTENCE_END)
                and not w.text.endswith(_SENTENCE_END)
                and nxt is not None and 0 <= nxt.start - w.end < 0.3):
            # e.g. "...Olugio ? Euh,(stretched 8 s) merci beaucoup" -> "Euh," belongs before "merci"
            out.append(Word(w.text, round(nxt.start - limit, 3), round(nxt.start - 0.04, 3), w.speaker))
            i += 1
            continue

        best = None
        if regions:
            here = [(a, b) for a, b, _ in regions if a - 0.1 <= w.start <= b]
            if here:                                   # starts on speech: trust the start
                best = here[0]
            else:                                      # starts in silence: first speech after it
                later = [(a, b) for a, b, _ in regions if a > w.start and a < w.end]
                if later:
                    best = min(later)
        if best is None:                                   # no speech info: trim the end
            out.append(Word(w.text, w.start, round(w.start + limit, 3), w.speaker))
            i += 1
            continue
        a, b = best
        start = max(w.start, a)
        fixed = Word(w.text, round(start, 3), round(min(start + limit, max(b, start + 0.2)), 3), w.speaker)
        out.append(fixed)
        i += 1

        # If the stretched word was mid-sentence (no punctuation after it) and got
        # moved earlier, the rest of ITS sentence was pushed late with it
        # ("t'es ........ où ?"). Bring those words back, stopping at the end of
        # the sentence, and only if they fit in the same stretch of speech.
        if fixed.end < w.end - 0.5 and not w.text.endswith(_CLAUSE_END):
            pushed_until = w.end
            while i < len(words) and words[i].start - pushed_until < 0.3:
                nxt = words[i]
                new_start = out[-1].end + 0.04
                dur = min(nxt.end - nxt.start, max_word_seconds(nxt.text))
                if new_start + dur > b + 0.3 or new_start >= nxt.start:
                    break
                out.append(Word(nxt.text, round(new_start, 3), round(new_start + dur, 3), nxt.speaker))
                pushed_until = nxt.end
                i += 1
                if nxt.text.endswith(_SENTENCE_END) or (
                        i < len(words) and not any(c.isalnum() for c in nxt.text)
                        and nxt.text.strip() in {"?", "!", ".", "…"}):
                    break
                if i < len(words) and all(not c.isalnum() for c in words[i].text) \
                        and words[i].text.strip() in {"?", "!", ".", "…"}:
                    continue
    return out


def _merge_regions(speech: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for r in sorted(speech):
        a, b = float(r[0]), float(r[1])
        if merged and a <= merged[-1][1] + 0.15:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _snap_to_speech(words: list[Word], speech: list[tuple[float, float]]) -> list[Word]:
    """Speaker detection knows when someone is actually talking. Any word the
    timing model placed in silence (often after music or creature noises) is
    moved back to the first moment of speech after the previous word."""
    regions = _merge_regions(speech)
    if not regions:
        return words

    def in_speech(t: float) -> bool:
        return any(a - 0.1 <= t <= b + 0.1 for a, b in regions)

    out: list[Word] = []
    cursor = 0.0
    for w in words:
        mid = (w.start + w.end) / 2
        if in_speech(mid) or not any(c.isalnum() for c in w.text):
            out.append(w)
            cursor = max(cursor, w.end)
            continue
        dur = min(w.end - w.start, 0.15 + 0.07 * sum(c.isalnum() for c in w.text))
        start = None
        for a, b in regions:                      # first speech after the previous word
            if b > cursor + 0.05:
                start = max(a, cursor + 0.02)
                break
        if start is None or start > w.start:      # no earlier speech: leave it alone
            out.append(w)
            cursor = max(cursor, w.end)
            continue
        moved = Word(w.text, round(start, 3), round(start + dur, 3), w.speaker)
        out.append(moved)
        cursor = moved.end
    return out


def _reanchor_sentences(words: list[Word], speech: list | None) -> list[Word]:
    """When the timing model loses its place, a sentence can start in the wrong
    spot and finish later, labelled with a different speaker
    ("Regarde, il y ......... a une elfe !"). If a sentence has a gap of over
    1 s in the middle of a phrase (not after a comma, where pauses are normal)
    and the speaker changes across that gap, move the whole sentence into the
    new speaker's next stretch of speech."""
    regions = [(float(r[0]), float(r[1]), r[2]) for r in (speech or []) if len(r) > 2]
    if not regions:
        return words
    out = list(words)
    start = 0
    for k, w in enumerate(words + [None]):
        if w is not None and not w.text.endswith(_SENTENCE_END):
            continue
        end = k if w is None else k + 1           # sentence = words[start:end]
        sent = out[start:end]
        for j in range(1, len(sent)):
            gap = sent[j].start - sent[j - 1].end
            tail = sent[j:]
            if gap > 1.0 and sent[j].speaker != sent[j - 1].speaker and \
                    not sent[j - 1].text.endswith(_CLAUSE_END) and \
                    sum(any(c.isalnum() for c in t.text) for t in tail) >= 2:
                spk = sent[j].speaker
                cands = [(a, b) for a, b, sp in regions if sp == spk and b > sent[j].start - 0.5]
                if not cands:
                    break
                a, b = min(cands)
                if a <= sent[0].start:            # would move it earlier: leave it
                    break
                weights = [max(1, sum(c.isalnum() for c in t.text)) for t in sent]
                span = min(b - a, 0.09 * sum(weights) + 0.4)
                t0 = a
                for idx, (t, wt) in enumerate(zip(sent, weights)):
                    d = span * wt / sum(weights)
                    out[start + idx] = Word(t.text, round(t0, 3), round(t0 + d - 0.02, 3), spk)
                    t0 += d
                break
        start = end
    return out


def _smooth_speakers(words: list[Word]) -> list[Word]:
    """Speaker detection sometimes flips the label in the middle of a sentence.
    A word that follows mid-clause (no punctuation, short gap) keeps the speaker
    of the word before it."""
    out: list[Word] = []
    for w in words:
        if out and not out[-1].text.endswith(_CLAUSE_END) and w.start - out[-1].end < 0.5 \
                and w.speaker != out[-1].speaker:
            w = Word(w.text, w.start, w.end, out[-1].speaker)
        out.append(w)
    return out


FILLERS = {"ah", "oh", "euh", "heu", "hum", "hmm", "mh", "mmh", "ha", "haha", "hein", "bah", "ben"}


def _is_filler_only(text: str) -> bool:
    toks = [t for t in re.split(r"[^\wÀ-ÿ']+", text.lower()) if t]
    return bool(toks) and all(t in FILLERS for t in toks)


def _drop_trailing_fillers(g: list[Word]) -> list[Word]:
    """'C'est l'un des sorts de Monsieur Olugio ? Ah !' -> drop the trailing 'Ah !'."""
    ends = [k for k, w in enumerate(g[:-1]) if w.text.endswith(_SENTENCE_END)]
    if ends and _is_filler_only(join_words(g[ends[-1] + 1:])):
        return g[:ends[-1] + 1]
    return g


def _attach_punctuation(words: list[Word]) -> list[Word]:
    """Whisper often returns French punctuation (? ! : ;) as separate 'words' with
    their own timings. Glue them onto the previous word so they never start a subtitle."""
    out: list[Word] = []
    for w in words:
        t = w.text.strip()
        if not t:
            continue
        if out and all(not ch.isalnum() for ch in t):
            prev = out[-1]
            sep = " " if t[0] in "?!;:»" else ""
            out[-1] = Word(prev.text + sep + t, prev.start, prev.end, prev.speaker)
        else:
            out.append(Word(t, w.start, w.end, w.speaker))
    return out


# Phrases Whisper is known to invent over music or silence (it learned them from
# the credits of subtitled TV). Checked as lowercase text without punctuation.
_PHANTOMS = [
    "sous-titrage st' 501", "sous titrage st 501", "sous-titrage st 501", "sous-titrage société radio-canada",
    "sous-titres réalisés par", "sous-titres par", "sous-titrage", "merci d'avoir regardé",
    "abonnez-vous", "amara.org",
]


def _norm(t: str) -> str:
    return re.sub(r"[^\w'-]+", "", t.lower())


def remove_phantoms(words: list[Word]) -> list[Word]:
    """Remove two kinds of text Whisper sometimes makes up, usually over music:
    credit lines like "Sous-titrage ST' 501", and loops like
    "de l'eau de l'eau de l'eau ..." (kept to at most two repeats)."""
    # 1. phantom credit phrases
    out = list(words)
    text = [_norm(w.text) for w in out]
    drop: set[int] = set()
    for phrase in _PHANTOMS:
        toks = [_norm(t) for t in phrase.split()]
        for i in range(len(out) - len(toks) + 1):
            if text[i:i + len(toks)] == toks:
                end = i + len(toks)
                while end < len(out) and text[end] in {"", "501", "st", "st'"}:   # trailing bits
                    end += 1
                drop.update(range(i, end))
    out = [w for k, w in enumerate(out) if k not in drop]

    # 2. repetition loops: the same 1-4 words repeated 4+ times in a row
    result: list[Word] = []
    i = 0
    norm = [_norm(w.text) for w in out]
    while i < len(out):
        collapsed = False
        for n in range(1, 5):
            unit = norm[i:i + n]
            if len(unit) < n or not any(unit):
                continue
            k = 1
            while norm[i + k * n:i + (k + 1) * n] == unit:
                k += 1
            if k >= 4:
                result.extend(out[i:i + 2 * n])     # keep two repeats
                i += k * n
                collapsed = True
                break
        if not collapsed:
            result.append(out[i])
            i += 1
    return result


def prepare_words(words: list[Word], speech: list | None = None) -> list[Word]:
    """All the timing repairs, in order, before words are grouped into subtitles."""
    words = remove_phantoms(words)
    words = _fix_word_lengths(words, speech)
    if speech:
        words = _snap_to_speech(words, speech)
    words = _attach_punctuation(words)
    words = _reanchor_sentences(words, speech)
    return _smooth_speakers(words)


def segment(words: list[Word], speech: list[tuple[float, float]] | None = None) -> list[Cue]:
    """Turn words into subtitle cues following the rules at the top of this file.
    `speech` (optional) = speech regions from speaker detection, used to fix
    words that the timing model placed in silence."""
    words = prepare_words(words, speech)
    runs: list[list[Word]] = []
    for w in words:
        if runs and runs[-1][-1].speaker == w.speaker:
            runs[-1].append(w)
        else:
            runs.append([w])

    groups = [g for run in runs for g in _segment_run(run)]
    groups = [_drop_trailing_fillers(g) for g in groups]
    groups = [g for g in groups if g and not _is_filler_only(join_words(g))]  # skip lone "Ah !", "Euh..."
    groups = _merge_short(groups)
    cues = [Cue(start=g[0].start, end=g[-1].end, speaker=g[0].speaker, text=join_words(g))
            for g in groups]
    _fix_timings(cues)
    return cues


def _merge_short(groups: list[list[Word]]) -> list[list[Word]]:
    """Join a too-short subtitle onto the next one when the same person keeps talking."""
    out: list[list[Word]] = []
    i = 0
    while i < len(groups):
        g = groups[i]
        if (i + 1 < len(groups)
                and g[-1].end - g[0].start < MIN_DURATION
                and groups[i + 1][0].speaker == g[0].speaker
                and groups[i + 1][0].start - g[-1].end < 1.0   # not across a long pause
                and _fits(g + groups[i + 1])):
            groups[i + 1] = g + groups[i + 1]
        else:
            out.append(g)
        i += 1
    return out


def _fix_timings(cues: list[Cue]) -> None:
    """Add a little reading time, enforce min/max duration, never overlap."""
    for i, c in enumerate(cues):
        limit = cues[i + 1].start - MIN_GAP if i + 1 < len(cues) else float("inf")
        target = max(c.end + END_PADDING, c.start + MIN_DURATION)
        c.end = round(min(target, limit, c.start + MAX_DURATION), 3)
        if c.end <= c.start:  # overlapping words from two speakers: give it a sliver
            c.end = round(c.start + 0.1, 3)


# ---------------------------------------------------------------------------
# Checks and output
# ---------------------------------------------------------------------------

def check(cues: list[Cue]) -> list[str]:
    """Return a description of every rule a cue breaks (empty list = all good)."""
    problems: list[str] = []
    for i, c in enumerate(cues, 1):
        lines = c.lines
        dur = c.end - c.start
        if len(lines) > MAX_LINES:
            problems.append(f"#{i}: {len(lines)} lines")
        for l in lines:
            if len(l) > MAX_LINE:
                problems.append(f"#{i}: line has {len(l)} chars: {l!r}")
        if dur < MIN_DURATION - 1e-6:
            problems.append(f"#{i}: only {dur:.2f}s on screen (next subtitle starts too soon)")
        if dur > MAX_DURATION + 1e-6:
            problems.append(f"#{i}: {dur:.2f}s on screen")
        if i < len(cues) and c.end > cues[i].start:
            problems.append(f"#{i}: overlaps the next subtitle")
    return problems


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[Cue], path: Path, texts: list[str] | None = None) -> None:
    """Write cues as SRT. `texts` optionally replaces each cue's text (e.g. a translation)."""
    out: list[str] = []
    for i, c in enumerate(cues, 1):
        if texts:
            t = texts[i - 1]
            body = t if "\n" in t else "\n".join(wrap(t))  # pre-split dialogue lines stay as they are
        else:
            body = "\n".join(c.lines)
        out += [str(i), f"{srt_time(c.start)} --> {srt_time(c.end)}", body, ""]
    path.write_text("\n".join(out), encoding="utf-8")
