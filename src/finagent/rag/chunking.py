"""Split filing sections into overlapping passages without cutting sentences in half."""

import re

TARGET_WORDS = 220  # leaves room under the embedding model's 512-token limit
OVERLAP_WORDS = 40

_SENTENCE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(“\"•])")


def _pieces(lines: list[str]) -> list[str]:
    pieces = []
    for line in lines:
        for sentence in _SENTENCE.split(line):
            words = sentence.split()
            pieces += [" ".join(words[i : i + TARGET_WORDS]) for i in range(0, len(words), TARGET_WORDS)]
    return pieces


def chunk(lines: list[str]) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for piece in _pieces(lines):
        words = len(piece.split())
        if current and size + words > TARGET_WORDS:
            chunks.append(" ".join(current))
            # Carry whole trailing sentences over, so context is not lost at the boundary.
            carried: list[str] = []
            while current and sum(len(c.split()) for c in carried) + len(current[-1].split()) <= OVERLAP_WORDS:
                carried.insert(0, current.pop())
            if sum(len(c.split()) for c in carried) + words > TARGET_WORDS:
                carried = []
            current, size = carried, sum(len(c.split()) for c in carried)
        current.append(piece)
        size += words
    if current:
        chunks.append(" ".join(current))
    return chunks
