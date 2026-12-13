
"""High-level pipelines for ingestion and RAG question answering."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from .chunking import (
    FixedSizeChunker,
    MarkdownChunker,
    ParentChildChunker,
    RecursiveChunker,
    SemanticChunker,
)
from .config import Settings
from .loaders import load_file
from .retrieval import Hit, HybridRetriever
from .store import VectorStore


ProgressFn = Callable[[str, float], None]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class IngestResult:
    name: str
    status: str
    n_chunks: int = 0


class IngestionPipeline:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store = store
        self.client = client
        self.s = settings

    def _create_chunker(self):
        strategy = self.s.chunking_strategy

        if strategy == "fixed":
            return FixedSizeChunker(
                self.s.chunk_size,
                self.s.chunk_overlap,
            )

        if strategy == "recursive":
            return RecursiveChunker(
                self.s.chunk_size,
                self.s.chunk_overlap,
            )

        if strategy == "semantic":
            return SemanticChunker(
                lambda texts: self.client.embed(
                    texts,
                    "SEMANTIC_SIMILARITY",
                ),
                breakpoint_percentile=self.s.breakpoint_percentile,
                buffer_size=self.s.buffer_size,
                min_chunk_chars=self.s.min_chunk_chars,
                max_chunk_chars=self.s.max_chunk_chars,
                overlap_sentences=self.s.overlap_sentences,
            )

        if strategy == "markdown":
            return MarkdownChunker(
                self.s.chunk_size,
                self.s.chunk_overlap,
            )

        if strategy == "parent_child":
            return ParentChildChunker(
                parent_chunk_size=self.s.parent_chunk_size,
                child_chunk_size=self.s.child_chunk_size,
                child_chunk_overlap=self.s.child_chunk_overlap,
            )

        raise ValueError(f"Unknown chunking strategy: {strategy}")

    def ingest_path(
        self,
        path: str | Path,
        name: Optional[str] = None,
        force: bool = False,
        progress: Optional[ProgressFn] = None,
    ) -> IngestResult:
        progress = progress or (lambda stage, frac: None)
        path = Path(path)
        name = name or path.name
        digest = sha256_file(path)

        existing = self.store.get_document(name)
        if existing and existing["sha256"] == digest and not force:
            return IngestResult(name, "skipped", existing["n_chunks"])

        progress("Reading file", 0.02)
        segments = load_file(path)

        chunker = self._create_chunker()
        strategy = self.s.chunking_strategy
        pieces: list[dict] = []
        total_segments = max(len(segments), 1)

        for i, segment in enumerate(segments):
            progress(
                f"{strategy.replace('_', '-').capitalize()} chunking "
                f"({i + 1}/{len(segments)})",
                0.05 + 0.55 * i / total_segments,
            )

            results = chunker.split(segment.text)

            if strategy == "parent_child":
                # ParentChildChunker returns metadata dictionaries.
                for result in results:
                    pieces.append({
                        "text": result["text"],
                        "page": segment.page,
                        "parent_text": result["parent_text"],
                        "parent_idx": result["parent_idx"],
                    })
            else:
                for chunk_text in results:
                    pieces.append({
                        "text": chunk_text,
                        "page": segment.page,
                    })

        if not pieces:
            return IngestResult(name, "empty", 0)

        for i, piece in enumerate(pieces):
            piece["chunk_idx"] = i

        progress("Embedding chunks", 0.65)
        embeddings = self.client.embed(
            [piece["text"] for piece in pieces],
            "RETRIEVAL_DOCUMENT",
            progress=lambda done, total: progress(
                "Embedding chunks",
                0.65 + 0.3 * done / max(total, 1),
            ),
        )

        progress("Saving to FAISS + SQLite", 0.97)
        self.store.add_document(name, digest, pieces, embeddings)

        progress("Done", 1.0)
        return IngestResult(name, "ingested", len(pieces))


SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions using ONLY "
    "the provided context excerpts.\n"
    "- Cite the excerpts you use inline like [1], [2].\n"
    "- If the context does not contain the answer, say you could not "
    "find it in the documents; do not guess.\n"
    "- Be concise and well-structured. Use Markdown where it helps."
)


class RAGPipeline:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store = store
        self.client = client
        self.s = settings
        self.retriever = HybridRetriever(store, client, settings)

    def condense_question(
        self,
        question: str,
        history: list[dict],
    ) -> str:
        if not history:
            return question

        convo = "\n".join(
            f"{m['role'].capitalize()}: {m['content'][:600]}"
            for m in history[-6:]
        )

        prompt = (
            "Rewrite the follow-up question as a standalone search "
            "query using the chat history for context. "
            "Return ONLY the rewritten question.\n\n"
            f"Chat history:\n{convo}\n\n"
            f"Follow-up question: {question}\n\n"
            "Standalone question:"
        )

        try:
            return self.client.generate(prompt) or question
        except Exception:
            return question

    def retrieve(self, query: str, **kwargs) -> list[Hit]:
        return self.retriever.retrieve(query, **kwargs)

    @staticmethod
    def build_prompt(
        question: str,
        hits: list[Hit],
        history: Optional[list[dict]] = None,
    ) -> str:
        context_parts = []
        seen_parents = set()

        for hit in hits:
            chunk = hit.chunk

            # If several children from the same parent are retrieved,
            # include that parent context only once.
            if chunk.parent_id is not None and chunk.parent_text:
                if chunk.parent_id in seen_parents:
                    continue
                seen_parents.add(chunk.parent_id)
                context_text = chunk.parent_text
            else:
                context_text = chunk.text

            source = f"Source: {chunk.doc_name}"
            if chunk.page:
                source += f" (page {chunk.page})"

            context_parts.append(
                f"[{len(context_parts) + 1}] {source}\n{context_text}"
            )

        context = "\n\n".join(context_parts)

        convo = ""
        if history:
            convo = (
                "Recent conversation:\n"
                + "\n".join(
                    f"{m['role'].capitalize()}: {m['content'][:500]}"
                    for m in history[-4:]
                )
                + "\n\n"
            )

        return (
            f"Context excerpts:\n{context}\n\n"
            f"{convo}"
            f"Question: {question}\n\n"
            "Answer:"
        )

    def stream_answer(
        self,
        question: str,
        hits: list[Hit],
        history: Optional[list[dict]] = None,
    ) -> Iterator[str]:
        if not hits:
            yield "I couldn't find anything relevant in the indexed documents."
            return

        prompt = self.build_prompt(question, hits, history)
        yield from self.client.generate_stream(
            prompt,
            system=SYSTEM_PROMPT,
        )
