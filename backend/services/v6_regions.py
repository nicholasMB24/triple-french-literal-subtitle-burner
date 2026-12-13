"""Match sentences to stretches of speech before timing the words.

wav2vec2 normally times all the words of a long Whisper chunk in one go. If it
gets lost (overlapping voices, music, a creature squeaking), every word after
that point can drift. Here we first decide which stretch of speech each
sentence belongs to, then wav2vec2 times each sentence only inside its own
stretch, so one confused moment can't push the following lines out of place.

Matching uses two clues, in order (sentences can't swap places):
  * how long the sentence should take to say (about 15 characters a second)
  * roughly where the normal timing put it
Stretches of "speech" with no sentence (squeaks, sneezes, shouting Whisper
didn't write down) can be skipped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SECONDS_PER_CHAR = 0.065     # French dialogue, roughly 15 characters a second
MAX_SENTENCES_PER_GROUP = 6
MAX_BLOCKS_PER_GROUP = 4

W_DURATION = 2.0             # how much a length mismatch costs
W_ANCHOR = 0.3               # cost per second away from the normal timing...
MAX_ANCHOR = 3.0             # ...counting at most this many seconds
SKIP_BASE, SKIP_PER_SEC, SKIP_MAX = 0.4, 0.25, 1.5   # cost of leaving a block without words
NO_BLOCK = 2.5               # cost of a sentence that fits no block (keeps its normal timing)
_ENDS = (".", "!", "?", "…")


@dataclass
class Sentence:
    text: str
    start: float      # where the normal timing put it
    end: float
    chars: int


def merge_blocks(speech, gap: float = 0.1) -> list[tuple[float, float]]:
    blocks: list[list[float]] = []
    for r in sorted(speech):
        a, b = float(r[0]), float(r[1])
        if blocks and a <= blocks[-1][1] + gap:
            blocks[-1][1] = max(blocks[-1][1], b)
        else:
            blocks.append([a, b])
    return [(a, b) for a, b in blocks if b - a > 0.15]


def sentences_from_words(words) -> list[Sentence]:
    """Words (with .text/.start/.end) -> sentences, split after . ! ? …"""
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w.text.strip().endswith(_ENDS):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    sents = []
    for ws in out:
        text = " ".join(w.text.strip() for w in ws)
        real = [w for w in ws if any(c.isalnum() for c in w.text)] or ws
        sents.append(Sentence(text, real[0].start, ws[-1].end, sum(c.isalnum() for c in text)))
    return sents


def _need(s: Sentence) -> float:
    return s.chars * SECONDS_PER_CHAR + 0.25


def _group_cost(sents: list[Sentence], blocks: list[tuple[float, float]]) -> float:
    need = sum(_need(x) for x in sents)
    have = sum(b - a for a, b in blocks)
    duration = abs(math.log((need + 0.3) / (have + 0.3)))
    # every sentence is compared with where it would start inside this group
    anchor, t = 0.0, blocks[0][0]
    scale = have / need if need else 1.0
    for x in sents:
        anchor += min(abs(x.start - t), MAX_ANCHOR)
        t += _need(x) * scale
    return W_DURATION * duration + W_ANCHOR * anchor


def plan(sents: list[Sentence], blocks: list[tuple[float, float]]):
    """Best in-order matching. Returns a list of (sentence indices, block indices);
    block indices are empty for a sentence that fits no block."""
    n, m = len(sents), len(blocks)
    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == INF:
                continue
            if j < m:   # leave block j empty (squeak, music, unwritten shouting)
                a, b = blocks[j]
                skip = min(SKIP_MAX, SKIP_BASE + SKIP_PER_SEC * (b - a))
                if c + skip < cost[i][j + 1]:
                    cost[i][j + 1], back[i][j + 1] = c + skip, (i, j, 0, 1)
            if i < n:   # sentence i fits no block
                if c + NO_BLOCK < cost[i + 1][j]:
                    cost[i + 1][j], back[i + 1][j] = c + NO_BLOCK, (i, j, 1, 0)
            # several sentences in one block, or one long sentence across several blocks
            options = [(di, 1) for di in range(1, min(MAX_SENTENCES_PER_GROUP, n - i) + 1)]
            options += [(1, dj) for dj in range(2, min(MAX_BLOCKS_PER_GROUP, m - j) + 1)] if i < n else []
            for di, dj in options:
                if j + dj > m:
                    continue
                if True:
                    g = c + _group_cost(sents[i:i + di], blocks[j:j + dj])
                    if g < cost[i + di][j + dj]:
                        cost[i + di][j + dj], back[i + di][j + dj] = g, (i, j, di, dj)
    groups, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj, di, dj = back[i][j]
        if di:
            groups.append((list(range(pi, pi + di)), list(range(pj, pj + dj))))
        i, j = pi, pj
    return list(reversed(groups))


def region_segments(words, speech) -> list[dict] | None:
    """Segments for whisperx.align: one per matched group, each limited to its
    own stretch of speech. None if there's no speech information to use."""
    blocks = merge_blocks(speech or [])
    sents = sentences_from_words(words)
    if not blocks or not sents:
        return None
    segs = []
    for s_idx, b_idx in plan(sents, blocks):
        text = " ".join(sents[k].text for k in s_idx)
        if b_idx:
            start, end = blocks[b_idx[0]][0] - 0.15, blocks[b_idx[-1]][1] + 0.15
        else:
            start, end = sents[s_idx[0]].start, sents[s_idx[-1]].end
        segs.append({"start": round(max(0.0, start), 3), "end": round(end, 3), "text": text})
    return segs
