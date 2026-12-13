# Literal + natural subtitles for French dubs

Turns a French-dubbed episode into an MKV with **four switchable subtitle tracks**, built from what is actually *said* in the dub:

| Track | Shows |
|---|---|
| French + English | the French you hear, plus natural English |
| French + Literal | the French, plus a word-by-word English gloss |
| French + Literal + English | all three lines |
| French only | for when you want to test yourself |

The literal line is the point of the project. It gives a further insight into sentence formation and structure that isn't avaiable through regular subtitles:

| French (heard) | Literal | Natural |
|---|---|---|
| Qu'est-ce qui est arrivé à notre carrosse ? | What is it that is arrived to our carriage? | What happened to our carriage? |
| Je vais manger. | I go to-eat. | I'm going to eat. |
| C'est trois fois rien. | It is three times nothing. | It's nothing, really. |
| Vous l'avez détruit, mais enfin, vous n'avez pas honte ? | You it have destroyed, but finally, you not have not shame? | You've destroyed it! Honestly, aren't you ashamed? |

## Why I built it

When I watched French-dubbed shows to learn French, I noticed that the French subtitle track on most releases is translated from the *original* script, not the dub. The words on screen often differ from the words spoken. So this project ignores subtitle tracks completely and starts from the audio.

## How it works

Everything runs locally except the translation step, which sends text only (no audio, no timings) to Claude.

| Step | Tool | Job | Output |
|---|---|---|---|
| 1 | **Demucs** | Separate voices from music and sound effects | Voice-only audio |
| 2 | **Whisper** (large-v3-turbo, via faster-whisper/WhisperX) | Write down the French. Character names from the show glossary are given as hints | Text in chunks |
| 3 | **wav2vec2** | Time every word ("forced alignment": it is given the text and finds when each word is said) | Start and end time per word |
| 4 | **pyannote** | Work out who speaks when | Speech turns with anonymous speaker labels |
| 5 | My own code | Repair bad word timings using the speech turns, remove phantom text, build readable subtitle lines | Timed subtitle lines |
| 6 | **Claude** | Literal + natural (British) English, idiom flags, corrections of misheard words, dialogue dashes when two people share a line | One structured entry per line |
| 7 | **ffmpeg** | Write four styled `.ass` subtitle files and pack them into an MKV with the original video and audio, untouched | The final MKV |

A **per-show glossary** (`glossaries/<show>.txt`) holds character names and invented terms with their official English names. Claude starts it from its own knowledge of the show before the first episode, adds to it after each episode, and the user can edit it. It feeds both Whisper (spelling hints) and Claude (consistent names).

## How I measured it

The goal was to make every change on evidence, not by eye. Some releases include a French caption track for the hard of hearing that matches the dub word for word. I used that **only as an answer key**, never as input, to score two things on fixed 3-minute test clips:

- **Word error rate:** how many words Whisper got wrong. This overstates errors, because captions condense speech.
- **Timing score:** for each caption line, how far our subtitle's start is from the caption's. I report the median and the number of lines more than 1 second off.

`tests/score_timing.py` re-scores every saved clip in seconds, without calling Whisper or Claude, so each timing change can be checked on all clips before it is kept.

### Current results (3-minute test clips)

| Clip | Word error rate | Median timing offset | Lines > 1 s off |
|---|---|---|---|
| Delicious in Dungeon E04 | 10.3% | 0.14 s | 4 of 64 |
| Witch Hat Atelier E06 | 24.1%* | 0.37 s | 2 of 36 |
| Witch Hat Atelier E01 | 24.1%* | 0.37 s | 5 of 53 |

\*Inflated by condensed captions. For example, the dub says *"C'est on ne peut plus simple"* and the captions shorten it to *"C'est très simple"*.

### Experiments: what I kept and what I rejected

| Change | Result | Decision |
|---|---|---|
| Voice isolation (Demucs) before Whisper | Witch Hat E06: lines > 1 s off went from 5 to 2 | **Kept** |
| Repair rules for stretched words, words placed in silence, speakers changing mid-sentence, sentences re-anchored to the right speaker | Fixed specific drifts found by watching, e.g. a line 4.7 s early | **Kept**, each one checked on all clips |
| Whisper large-v3 instead of large-v3-turbo | 3× slower; error rate 24.1% → 21.4%, but it lost gender agreement (*pliée* → *plié*) | **Rejected**: a draw at triple the time |
| Timing each sentence only within its own stretch of speech | Worse on every clip (4→5, 5→6, 2→3 lines off) and dropped words (24.1% → 28.4%) | **Rejected** |
| Apple graphics chip (MPS) for speaker detection and voice isolation | Speaker detection 10.8 → 1.5 min per episode; voice isolation 4.9 → 2.6 min | **Kept** |

## Problems I had to solve

- **Words stretched across music.** The timing model sometimes gave one word 5–10 seconds, keeping subtitles on screen too long or pushing later words out of place. Fixed by checking word timings against pyannote's speech turns.
- **Squeaks and sneezes counted as speech,** which pulled words onto the wrong sounds. Fixed by trusting a stretched word's start when it falls on speech, rather than the biggest overlap.
- **A glossary that learned mistakes.** A misheard *"ça brille"* became the "name" *Sabrine*, which was then fed back to Whisper as a hint. Fixed with stricter rules and a filter for entries with notes or doubt in them.
- **Misheard words.** *"J'aime beaucoup ce type de sang"* (blood) should have been *"sort"* (spell). Claude now checks every word against the surrounding dialogue. When it is confident, it corrects the French line, and every change is logged.
- **Overlapping speech** is still the main limit. When several characters shout at once, Whisper writes their lines one after another and the timing is compressed.

## Performance and cost

For a 24-minute episode on an Apple Silicon Mac (graphics chip used where possible):

| Step | Time |
|---|---|
| Voice isolation | ~2.6 min |
| Whisper | ~5 min |
| Speaker detection | ~1.5 min |
| Word timing | ~0.4 min |
| Translation and packaging | ~2 min |
| **Total** | **~12 min** |

Claude uses about 12,000 input and 23,000 output tokens per episode. Your exact cost shows under Usage in the Claude Console.

## Running it yourself

Bring your own videos. No video content is included in this repository.

**You need:**
- Python 3.11
- ffmpeg (`brew install ffmpeg` on a Mac)
- A Claude API key, from platform.claude.com
- A free Hugging Face account with a "Read" token. You must also accept the terms on the [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) page.

**Set up:**
```bash
python3.11 -m venv venv
venv/bin/python -m pip install -r requirements.txt
cp .env.example .env        # then paste your two keys into .env
venv/bin/python tests/check_setup.py
```

**Run the app:**
```bash
venv/bin/python -m uvicorn backend.main:app --port 8000
```
Then open http://127.0.0.1:8000. Pick an episode from a `Learning French/` folder next to the code, or upload one, and download the MKV when it's done. In VLC: Subtitle → Sub Track.

On a Mac, the `scripts/` folder has double-click versions: `setup.command`, `start_app.command`, `test_new_clip.command` and `retest_clip.command`. On Windows or Linux with an NVIDIA card, the graphics card is used automatically.

## Project structure

```
backend/
  services/
    v6_vocals.py         step 1  voice isolation (Demucs)
    v6_transcription.py  steps 2–4  Whisper, word timing, speaker detection
    v6_segmenter.py      step 5  timing repairs and subtitle lines
    v6_glossary.py       per-show names glossary
    v6_translation.py    step 6  Claude: literal, natural, corrections
    v6_output.py         step 7  .ass files and the MKV
    v6_pipeline.py       runs the steps in order
    v6_regions.py        rejected experiment (switched off)
  routers/jobs.py        web API
frontend/index.html      the web page
tests/                   test runner, clip sampler, scoring
glossaries/              one editable glossary per show
```

## What I'd do next

- Use a Whisper build for Apple's chip (MLX) to cut the slowest remaining step.
- A web player that shows the literal gloss on hover, word by word. Each English chunk already lines up with one French word.
- A packaged desktop app, so non-technical learners don't need Python.
