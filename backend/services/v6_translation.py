"""v6 step 3: French subtitle lines -> literal + natural English, via Claude.

Only text goes to Claude; timings never leave this computer, so Claude
cannot break them. Each line comes back as exactly one object:
  literal            word-for-word, keeping French word order
  natural            how an English speaker would actually say it (same register)
  is_idiom           literal and natural differ a lot in meaning
  possibly_misheard  the French looks like a transcription mistake
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import backend.env  # noqa: F401  (loads ANTHROPIC_API_KEY)
from backend.config import DEBUG_DIR

MODEL = "claude-sonnet-5-5"
BATCH_SIZE = 40
CONTEXT_LINES = 5
MAX_TOKENS = 16000


class V6TranslationError(Exception):
    """Raised when translation fails even after a retry."""


@dataclass
class Translation:
    literal: str
    natural: str
    is_idiom: bool = False
    possibly_misheard: bool = False
    likely_french: str = ""          # the whole line as Claude thinks it was really said
    correction_sure: bool = False     # True = confident enough to replace the French line
    # When one subtitle holds two speakers: [{"french", "literal", "natural"}, ...]
    speaker_parts: list[dict] = field(default_factory=list)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    retried_lines: int = 0


_SYSTEM = """\
You translate French anime subtitles into English for language learners.
Each learner sees the French line plus two English versions.

LITERAL is a word-by-word gloss that shows how the French is built.
Core rule: ONE French word = ONE English chunk, in the same order, using the
word's basic dictionary meaning, NOT its meaning in this context.
If one French word needs several English words, join them with hyphens.
- Dictionary meaning: arriver -> arrive (not "happen"); enfin -> finally;
  passer -> pass; falloir -> be-necessary; rendre -> give-back.
- Elided words count separately: j'ai -> I have; l'avez -> it have; qu'il -> that he.
- Keep articles: les garçons -> the boys; du pain -> of-the bread; des cordes -> of-the ropes.
- Keep pronouns: ça -> that; on -> one; y -> there; en -> of-it.
- Keep reflexives: se/s' -> itself/oneself/himself/herself; me -> myself.
- Keep prepositions as their basic meaning: à -> to; de -> of; chez -> at-the-home-of.
- Questions: est-ce que -> is it that; qu'est-ce que/qui -> what is it that.
- Negation: ne ... pas -> not ... not; ne ... rien -> not ... nothing;
  ne ... jamais -> not ... never; ne ... plus -> not ... more.
  If the "ne" is dropped in speech, gloss only the word that is there.
- Compound past tenses keep the auxiliary exactly: j'ai dormi -> I have slept;
  nous sommes arrivés -> we are arrived; elle s'est levée -> she herself is raised.
- Near future keeps aller: je vais manger -> I go to-eat (never "will").
- One-word tenses become one hyphenated chunk: je mangerai -> I will-eat;
  je mangeais -> I was-eating; je voudrais -> I would-want; qu'il soit -> that he be.
- Infinitives: to-eat, to-see.
- Adverbs stay where they are: tu as bien dormi -> you have well slept.
- Fixed expressions are glossed word by word too: trois fois rien -> three times nothing.
- Never add words English would need. Awkward is the point.
Examples:
  Ça va, les garçons ?                         -> That goes, the boys?
  Qu'est-ce qui est arrivé à notre carrosse ?  -> What is it that is arrived to our carriage?
  Vous l'avez détruit, mais enfin, vous n'avez pas honte ?
                                               -> You it have destroyed, but finally, you not have not shame?
  Il commence à se faire tard.                 -> It begins to itself to-make late.
  Je n'en sais rien.                           -> I not of-it know nothing.
  Je vais manger.                              -> I go to-eat.
  On y va ?                                    -> One there goes?
  Il pleut des cordes.                         -> It rains of-the ropes.

NATURAL is what a British English speaker would actually say in that situation
(British spelling and vocabulary: Mum, colour, sorry, brilliant). Keep the
speaker's register: formal stays formal, rude stays rude, childish stays childish.
  Il pleut des cordes. -> It's pouring.

is_idiom: true ONLY for idioms, slang and fixed expressions whose literal meaning
is genuinely different from what they mean (il pleut des cordes, trois fois rien,
avoir la flemme, espèce de...). Ordinary grammar is NOT an idiom: ça va,
qu'est-ce que, il se fait tard, c'est vrai are false.

possibly_misheard: the French comes from automatic speech recognition. Check
EVERY word of every line against the surrounding dialogue (before and after).
If any word looks like a recognition error, set possibly_misheard true and put
the WHOLE corrected line in likely_french, fixing every error in it (e.g.
"Tu m'épattes ! J'aime beaucoup ce type de sang." -> "Tu m'épates ! J'aime
beaucoup ce type de sort." when the earlier lines are about inventing a spell).
Change only the misheard words; keep everything else exactly as it is.
Set correction_sure true only when the context makes the correction clear;
otherwise false. Translate the corrected line.

SPEAKER CHANGES: the lines come from automatic speech recognition, and
sometimes two different people's sentences end up in one line, e.g.
"Ça va, les garçons ? Salut, Coco." (one person greets, another answers).
If you are fairly confident a line contains more than one speaker, fill
speaker_parts: split the French line ONLY at a sentence boundary (after . ? ! …),
copying each French piece exactly as written, and give a literal and natural
translation for each piece. Still fill literal and natural for the whole line.
Most lines have one speaker: if unsure, leave speaker_parts out.

Lines marked as context come before or after the lines to translate. Use them
to understand the dialogue but do not translate them. Subtitle lines are often
fragments of a sentence that continues on the next line: translate each
fragment so it reads as that part of the full sentence.
Translate every numbered line exactly once, using its id.
You must submit your answer by calling the submit_translations tool."""

_TOOL = {
    "name": "submit_translations",
    "description": "Submit one translation object per numbered line.",
    "input_schema": {
        "type": "object",
        "properties": {
            "translations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "literal": {"type": "string"},
                        "natural": {"type": "string"},
                        "is_idiom": {"type": "boolean"},
                        "possibly_misheard": {"type": "boolean"},
                        "likely_french": {"type": "string",
                                          "description": "Only if possibly_misheard: the whole line as it was probably said"},
                        "correction_sure": {"type": "boolean",
                                            "description": "Only if possibly_misheard: true if the context makes the correction clear"},
                        "speaker_parts": {
                            "type": "array",
                            "description": "Only if the line contains 2+ speakers",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "french": {"type": "string"},
                                    "literal": {"type": "string"},
                                    "natural": {"type": "string"},
                                },
                                "required": ["french", "literal", "natural"],
                            },
                        },
                    },
                    "required": ["id", "literal", "natural", "is_idiom", "possibly_misheard"],
                },
            }
        },
        "required": ["translations"],
    },
}


def _build_prompt(lines: list[str], ids: list[int], context: list[str],
                  after: list[str] | None = None) -> str:
    parts: list[str] = []
    if context:
        parts.append("Context: earlier lines (do NOT translate):")
        parts += [f"  {c}" for c in context]
        parts.append("")
    parts.append("Translate these lines:")
    parts += [f"{i}: {t}" for i, t in zip(ids, lines)]
    if after:
        parts.append("")
        parts.append("Context: following lines (do NOT translate):")
        parts += [f"  {c}" for c in after]
    return "\n".join(parts)


def _with_glossary(glossary: str, prompt: str) -> str:
    return (glossary + "\n\n" + prompt) if glossary else prompt


def _call(client, prompt: str, usage: Usage) -> dict[int, Translation]:
    msg = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=[{"type": "text", "text": _SYSTEM, "cache_control": {"type": "ephemeral"}}],
        tools=[_TOOL],
        tool_choice={"type": "auto"},  # newer models don't allow forcing a tool; the prompt asks for it
        messages=[{"role": "user", "content": prompt}],
    )
    usage.calls += 1
    usage.input_tokens += msg.usage.input_tokens
    usage.output_tokens += msg.usage.output_tokens
    block = next((b for b in msg.content if b.type == "tool_use"), None)
    if block is not None:
        items = block.input.get("translations", [])
    else:  # model answered in text: look for the JSON in it
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            data = json.loads(text[text.index("{"): text.rindex("}") + 1])
            items = data.get("translations", [])
        except (ValueError, AttributeError):
            items = []
    out: dict[int, Translation] = {}
    for item in items:
        try:
            out[int(item["id"])] = Translation(
                literal=str(item["literal"]).strip(),
                natural=str(item["natural"]).strip(),
                is_idiom=bool(item.get("is_idiom", False)),
                possibly_misheard=bool(item.get("possibly_misheard", False)),
                likely_french=str(item.get("likely_french") or "").strip(),
                correction_sure=bool(item.get("correction_sure", False)),
                speaker_parts=_clean_parts(item.get("speaker_parts")),
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _squash(text: str) -> str:
    return re.sub(r"[\s\-–—]+", "", text).lower()


def _clean_parts(parts) -> list[dict]:
    """Keep speaker_parts only if they are well-formed (checked against the line later)."""
    if not isinstance(parts, list) or not 2 <= len(parts) <= 3:
        return []
    out = []
    for p in parts:
        if not isinstance(p, dict):
            return []
        fr, lit, nat = (str(p.get(k) or "").strip() for k in ("french", "literal", "natural"))
        if not (fr and lit and nat):
            return []
        out.append({"french": fr, "literal": lit, "natural": nat})
    return out


def _check_parts(line: str, t: Translation) -> None:
    """Drop a speaker split unless its French pieces rebuild the line exactly."""
    if not t.speaker_parts:
        return
    if t.correction_sure and t.likely_french and \
            _squash("".join(p["french"] for p in t.speaker_parts)) == _squash(t.likely_french):
        line = t.likely_french
    if _squash("".join(p["french"] for p in t.speaker_parts)) != _squash(line):
        print(f"[v6_translation] ignored a speaker split that didn't match the line: {line!r}")
        t.speaker_parts = []
    elif not all(p["french"].rstrip(" »\"'").endswith((".", "!", "?", "…")) for p in t.speaker_parts[:-1]):
        print(f"[v6_translation] ignored a speaker split that wasn't at a sentence end: {line!r}")
        t.speaker_parts = []


def apply_corrections(french: list[str], translations: list[Translation]) -> list[tuple[str, str]]:
    """Replace French lines that Claude confidently corrected (a misheard word), if
    the correction only changes a few words. Returns (before, after) pairs."""
    import difflib
    changes = []
    for i, t in enumerate(translations):
        new = t.likely_french
        if not (t.possibly_misheard and t.correction_sure and new and new != french[i]):
            continue
        a, b = french[i].split(), new.split()
        similar = difflib.SequenceMatcher(a=[x.lower() for x in a], b=[x.lower() for x in b]).ratio()
        if similar >= 0.6 and abs(len(a) - len(b)) <= 3:
            changes.append((french[i], new))
            french[i] = new
    return changes


def _valid(t: Optional[Translation]) -> bool:
    return t is not None and bool(t.literal) and bool(t.natural)


def translate_lines(
    french: list[str],
    job_id: str,
    on_progress: Optional[Callable[[float], None]] = None,
    glossary: str = "",
) -> tuple[list[Translation], Usage]:
    """Translate every French line. Returns one Translation per line, same order."""
    import anthropic  # imported here so other modules can use Translation without it

    client = anthropic.Anthropic()
    usage = Usage()
    results: dict[int, Translation] = {}

    for start in range(0, len(french), BATCH_SIZE):
        ids = list(range(start, min(start + BATCH_SIZE, len(french))))
        context = french[max(0, start - CONTEXT_LINES):start]
        after = french[ids[-1] + 1: ids[-1] + 1 + 3]
        got = _call(client, _with_glossary(glossary, _build_prompt([french[i] for i in ids], ids, context, after)), usage)

        failed = [i for i in ids if not _valid(got.get(i))]
        if failed:  # one retry, just for the missing or empty lines
            usage.retried_lines += len(failed)
            first = failed[0]
            retry_ctx = french[max(0, first - CONTEXT_LINES):first]
            got.update({k: v for k, v in _call(
                client, _with_glossary(glossary, _build_prompt([french[i] for i in failed], failed, retry_ctx,
                                      french[failed[-1] + 1: failed[-1] + 4])), usage
            ).items() if k in failed})

        for i in ids:
            if _valid(got.get(i)):
                _check_parts(french[i], got[i])
                results[i] = got[i]
        if on_progress:
            on_progress(round(len(results) / len(french) * 100, 1))

    missing = [i for i in range(len(french)) if i not in results]
    if missing:
        raise V6TranslationError(
            f"{len(missing)} line(s) still untranslated after retry, e.g. line {missing[0]}: "
            f"{french[missing[0]]!r}"
        )

    translations = [results[i] for i in range(len(french))]
    _write_debug(job_id, french, translations, usage)
    return translations, usage


def _write_debug(job_id: str, french: list[str], tr: list[Translation], usage: Usage) -> None:
    try:
        (DEBUG_DIR / f"{job_id}_v6_translations.json").write_text(json.dumps({
            "model": MODEL,
            "usage": asdict(usage),
            "lines": [{"fr": f, **asdict(t)} for f, t in zip(french, tr)],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as exc:
        print(f"[v6_translation] WARNING: could not write debug file: {exc}")
