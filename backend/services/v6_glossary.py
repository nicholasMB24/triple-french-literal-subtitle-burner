"""Per-show glossary: character names and invented terms, with their English names.

Stored as a plain text file you can edit, one entry per line:

    Ver-pinceau = brush buddy
    Coco = Coco
    # lines starting with # are notes

Lines Claude adds end with "# added by Claude" so you can see what to check.
Your own lines are never changed or removed.

Used in two places:
  * Whisper gets the French spellings as a hint, so it hears names correctly.
  * Claude gets the whole list, so translations use the official English names.
"""
from __future__ import annotations

import re
from pathlib import Path

from backend.config import ROOT

GLOSSARY_DIR = ROOT / "glossaries"
MODEL = "claude-sonnet-5-5"
CLAUDE_TAG = "# added by Claude"

_NOISE = re.compile(
    r"\[[^\]]*\]|\([^)]*\)|\b(s\d{1,2}e\d{1,3}|e\d{1,3}|\d{3,4}p|web|webrip|web-dl|bd|cr|multi|"
    r"x26[45]|h\.?26[45]|hevc|av1|aac[\d.]*|nvenc|dub|subs?|msubs|vostfr|vf)\b.*$",
    re.IGNORECASE,
)


def guess_show(filename: str) -> str:
    """'Witch.Hat.Atelier.S01E01.The.Magic...mkv' -> 'Witch Hat Atelier'."""
    name = Path(filename).stem
    name = re.sub(r"^\[[^\]]*\]\s*", "", name)            # leading [Group]
    name = name.replace(".", " ").replace("_", " ")
    name = _NOISE.sub("", name)
    name = re.sub(r"\s+-\s*$|\s+-\s+\d+.*$", "", name)
    return re.sub(r"\s+", " ", name).strip(" -") or "Unknown show"


def slug(show: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", show.lower()).strip("-") or "unknown-show"


def path_for(show: str) -> Path:
    return GLOSSARY_DIR / f"{slug(show)}.txt"


def load(show: str) -> dict[str, str]:
    """French term -> English term."""
    p = path_for(show)
    terms: dict[str, str] = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                fr, en = (x.strip() for x in line.split("=", 1))
                if fr:
                    terms[fr] = en or fr
    return terms


def _append(show: str, new: dict[str, str]) -> None:
    p = path_for(show)
    GLOSSARY_DIR.mkdir(exist_ok=True)
    if not p.exists():
        p.write_text(f"# Glossary for {show}\n# French term = English term. Edit freely.\n",
                     encoding="utf-8")
    with p.open("a", encoding="utf-8") as f:
        for fr, en in new.items():
            f.write(f"{fr} = {en}   {CLAUDE_TAG}\n")


def whisper_hint(show: str) -> str:
    """A short French sentence listing names, used as Whisper's initial prompt."""
    terms = list(load(show))[:40]
    return ("Noms : " + ", ".join(terms) + ".") if terms else ""


def as_prompt(show: str) -> str:
    terms = load(show)
    if not terms:
        return ""
    lines = [f"  {fr} -> {en}" for fr, en in terms.items()]
    return (f"Glossary for {show} (always use these English names; the French may be "
            "misheard by speech recognition, so match similar-sounding words too):\n"
            + "\n".join(lines))


_TOOL = {
    "name": "submit_terms",
    "description": "Names and invented terms found in the transcript.",
    "input_schema": {
        "type": "object",
        "properties": {
            "terms": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "french": {"type": "string", "description": "Correct French spelling"},
                        "english": {"type": "string", "description": "Official English name if known, else your best rendering"},
                    },
                    "required": ["french", "english"],
                },
            }
        },
        "required": ["terms"],
    },
}


_UNSURE = ("(", ")", "?", "/", "probably", "uncertain", "maybe", "possibly", "unclear")


def _looks_clean(fr: str, en: str) -> bool:
    """Reject entries with notes or doubt in them, and ordinary lowercase words."""
    if any(u in en.lower() for u in _UNSURE) or any(u in fr.lower() for u in _UNSURE):
        return False
    return fr[:1].isupper() or "-" in fr     # names are capitalised; invented terms usually hyphenated


def seed_from_knowledge(show: str) -> dict[str, str]:
    """Before the first episode of a show is transcribed: ask Claude for the main
    character names and recurring terms it already knows, so Whisper gets name
    hints straight away. Does nothing if the show already has a glossary."""
    import anthropic

    if load(show) or not show or show == "Unknown show":
        return {}
    prompt = (
        f"Show: {show}\n\nList the main and recurring characters, and the most common "
        "invented terms, of this show, as they are written in the French dub/French "
        "subtitles, with their official English names. Only include names you are sure "
        "of. At most 25 entries. 'english' must be only the name, with no notes. "
        "If you don't know the show, return an empty list. Call the submit_terms tool."
    )
    msg = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=2000, tools=[_TOOL], tool_choice={"type": "auto"},
        messages=[{"role": "user", "content": prompt}],
    )
    block = next((b for b in msg.content if b.type == "tool_use"), None)
    new = {}
    for it in (block.input.get("terms", []) if block else []):
        fr, en = str(it.get("french", "")).strip(), str(it.get("english", "")).strip()
        if fr and _looks_clean(fr, en):
            new[fr] = en or fr
    if new:
        _append(show, new)
    return new


def update_from_transcript(show: str, french_lines: list[str]) -> dict[str, str]:
    """Ask Claude for names/invented terms in this episode; add any new ones to the file.

    Returns the newly added terms. Existing entries (yours or Claude's) are kept as they are.
    """
    import anthropic

    existing = load(show)
    prompt = (
        f"Show: {show}\n\n"
        "Below is an automatic French transcript of part of an episode of this show "
        "(the French dub). List ONLY proper names (characters, places, groups) and "
        "invented terms specific to this show (creatures, spells, devices) that appear. "
        "Rules:\n"
        "- Give the correct French spelling, fixing speech-recognition errors "
        "(e.g. 'Vers Pinceau' is 'Ver-pinceau', 'Imeno' is 'Himeno').\n"
        "- 'english' must be ONLY the official English name: no notes, brackets, "
        "alternatives or 'probably'.\n"
        "- Leave out anything you are not sure is a real name or term from this show. "
        "A strange word that might just be a speech-recognition mistake must be left out.\n"
        "- Leave out ordinary words, even if important here (démon, donjon, elfe, sorcier).\n"
        "Already in the glossary, so skip these: "
        + (", ".join(existing) or "(none)")
        + "\n\nTranscript:\n" + "\n".join(french_lines)
        + "\n\nCall the submit_terms tool with your list (an empty list is fine)."
    )
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL, max_tokens=4000, tools=[_TOOL], tool_choice={"type": "auto"},
        messages=[{"role": "user", "content": prompt}],
    )
    block = next((b for b in msg.content if b.type == "tool_use"), None)
    items = block.input.get("terms", []) if block else []
    known = {k.lower() for k in existing}
    new: dict[str, str] = {}
    for it in items:
        fr = str(it.get("french", "")).strip()
        en = str(it.get("english", "")).strip()
        if fr and fr.lower() not in known and fr.lower() not in {k.lower() for k in new} \
                and _looks_clean(fr, en):
            new[fr] = en or fr
    if new:
        _append(show, new)
    return new
