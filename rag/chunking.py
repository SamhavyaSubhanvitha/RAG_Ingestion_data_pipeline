
"""Chunking strategies for the RAG ingestion pipeline."""
from __future__ import annotations

import re
from typing import Callable

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)

EmbedFn = Callable[[list[str]], np.ndarray]


def _chars(sentences: list[str]) -> int:
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


def _word_boundary(text: str, position: int, lower: int = 0) -> int:
    """Move a character position to a nearby whitespace boundary."""
    position = min(position, len(text))
    while position > lower and position < len(text) and not text[position].isspace():
        position -= 1
    return position if position > lower else position


def _overlap_prefix(text: str, amount: int) -> str:
    """Return up to amount trailing characters, beginning at a word boundary."""
    if amount <= 0:
        return ""
    start = max(0, len(text) - amount)
    while start < len(text) and not text[start].isspace():
        start += 1
    return text[start:].strip()


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    sentences: list[str] = []

    for para in _PARA_SPLIT.split(text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue

        for sentence in _SENT_SPLIT.split(para):
            sentence = sentence.strip()
            if not sentence:
                continue

            while len(sentence) > max_chars:
                cut = sentence.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                sentences.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()

            if sentence:
                sentences.append(sentence)

    return sentences


class FixedSizeChunker:
    """Split text into approximately fixed-size character chunks."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            next_start = max(0, end - self.chunk_overlap)
            while next_start < end and not text[next_start].isspace():
                next_start += 1
            start = max(next_start, end + 1)

        return chunks


class RecursiveChunker:
    """Split on paragraph, line, sentence, then word boundaries."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        if not separators:
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        separator = separators[0]
        parts = text.split(separator) if separator else list(text)
        result = []
        current = ""

        for part in parts:
            candidate = current + separator + part if current else part

            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            if current.strip():
                result.append(current.strip())

            if len(part) > self.chunk_size:
                result.extend(self._split_text(part, separators[1:]))
                current = ""
            else:
                current = part

        if current.strip():
            result.append(current.strip())

        return result

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []

        raw = self._split_text(text, self.separators)
        if self.chunk_overlap == 0 or len(raw) <= 1:
            return raw

        chunks = [raw[0]]
        for chunk in raw[1:]:
            prefix = _overlap_prefix(chunks[-1], self.chunk_overlap)
            # Use the original previous chunk, not an indefinitely growing prefix.
            previous = raw[len(chunks) - 1]
            prefix = _overlap_prefix(previous, self.chunk_overlap)
            combined = (prefix + " " + chunk).strip() if prefix else chunk
            if len(combined) > self.chunk_size:
                combined = combined[-self.chunk_size:]
                while combined and not combined[0].isspace():
                    combined = combined[1:]
                combined = combined.strip()
            chunks.append(combined)

        return chunks


class MarkdownChunker:
    """Split Markdown by heading/section boundaries and retain heading context."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.fallback = RecursiveChunker(chunk_size, chunk_overlap)

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []

        matches = list(_HEADING.finditer(text))
        if not matches:
            return self.fallback.split(text)

        sections = []
        preamble = text[:matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))

        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            heading = match.group(0).strip()
            body = text[match.end():end].strip()
            sections.append((heading, body))

        output = []
        for heading, body in sections:
            content = "\n\n".join(part for part in (heading, body) if part).strip()
            if len(content) <= self.chunk_size:
                if content:
                    output.append(content)
                continue

            # Preserve the heading in each chunk belonging to this section.
            heading_prefix = (heading + "\n\n") if heading else ""
            body_chunks = self.fallback.split(body or heading)
            for body_chunk in body_chunks:
                chunk = (heading_prefix + body_chunk).strip()
                if chunk:
                    output.append(chunk)

        return output


class ParentChildChunker:
    """Create larger parent sections and smaller searchable child chunks.

    Returns dictionaries with text, parent_text and parent_idx. The ingestion
    pipeline and VectorStore must preserve these fields.
    """

    def __init__(
        self,
        parent_chunk_size: int = 1800,
        child_chunk_size: int = 500,
        child_chunk_overlap: int = 75,
    ):
        self.parent_chunk_size = parent_chunk_size
        self.child_chunk_size = child_chunk_size
        self.child_chunk_overlap = child_chunk_overlap
        self.parent_splitter = RecursiveChunker(parent_chunk_size, 0)
        self.child_splitter = RecursiveChunker(
            child_chunk_size, child_chunk_overlap
        )

    def split(self, text: str) -> list[dict]:
        text = text.strip()
        if not text:
            return []

        parents = self.parent_splitter.split(text)
        pieces = []

        for parent_idx, parent_text in enumerate(parents):
            children = self.child_splitter.split(parent_text)
            for child_text in children:
                pieces.append({
                    "text": child_text,
                    "parent_text": parent_text,
                    "parent_idx": parent_idx,
                })

        return pieces


class SemanticChunker:
    """Group sentences according to embedding similarity."""

    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        if not 0 <= breakpoint_percentile <= 100:
            raise ValueError("breakpoint_percentile must be between 0 and 100")
        if buffer_size < 0:
            raise ValueError("buffer_size cannot be negative")
        if min_chunk_chars <= 0 or max_chunk_chars < min_chunk_chars:
            raise ValueError("Invalid minimum or maximum chunk size")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences cannot be negative")

        self.embed_fn = embed_fn
        self.percentile = breakpoint_percentile
        self.buffer = buffer_size
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            return [" ".join(sentences)]

        groups = self._semantic_groups(sentences)
        groups = self._enforce_sizes(groups)
        return self._render(groups)

    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        n, b = len(sentences), self.buffer
        windows = [
            " ".join(sentences[max(0, i - b):min(n, i + b + 1)])
            for i in range(n)
        ]

        emb = np.asarray(self.embed_fn(windows), dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != n:
            raise ValueError("embed_fn must return one embedding per window")

        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-12)
        distances = 1.0 - np.sum(emb[:-1] * emb[1:], axis=1)
        threshold = np.percentile(distances, self.percentile)

        groups = []
        current = [sentences[0]]
        for i, distance in enumerate(distances):
            if distance > threshold:
                groups.append(current)
                current = []
            current.append(sentences[i + 1])
        groups.append(current)
        return groups

    def _enforce_sizes(self, groups: list[list[str]]) -> list[list[str]]:
        sized = []
        for group in groups:
            current = []
            for sentence in group:
                if current and _chars(current + [sentence]) > self.max_chars:
                    sized.append(current)
                    current = []
                current.append(sentence)
            if current:
                sized.append(current)

        merged = []
        for group in sized:
            if (
                merged
                and _chars(merged[-1]) < self.min_chars
                and _chars(merged[-1] + group) <= self.max_chars
            ):
                merged[-1] += group
            else:
                merged.append(group)

        if (
            len(merged) > 1
            and _chars(merged[-1]) < self.min_chars
            and _chars(merged[-2] + merged[-1]) <= self.max_chars
        ):
            merged[-2] += merged.pop()

        return merged

    def _render(self, groups: list[list[str]]) -> list[str]:
        chunks = []
        for i, group in enumerate(groups):
            prefix = (
                groups[i - 1][-self.overlap:]
                if i > 0 and self.overlap > 0
                else []
            )
            chunks.append(" ".join(prefix + group))
        return chunks
