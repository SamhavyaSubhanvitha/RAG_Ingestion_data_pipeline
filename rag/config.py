
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    # --- Gemini ---
    api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    gen_model: str = "gemini-3.5-flash-lite"
    embed_dim: int = 768
    embed_batch_size: int = 32
    embed_min_interval: float = 0.7
    max_retries: int = 6

    # --- Storage ---
    data_dir: Path = BASE_DIR / "data"

    # --- Chunking strategy ---
    # Supported: fixed, recursive, semantic, markdown, parent_child
    chunking_strategy: str = "semantic"

    # Fixed, recursive, and markdown chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Semantic chunking
    breakpoint_percentile: float = 90.0
    buffer_size: int = 1
    min_chunk_chars: int = 300
    max_chunk_chars: int = 1800
    overlap_sentences: int = 1

    # Parent-child chunking
    parent_chunk_size: int = 1800
    child_chunk_size: int = 500
    child_chunk_overlap: int = 75

    # --- Retrieval ---
    top_k: int = 5
    fusion: str = "rrf"
    alpha: float = 0.5
    rrf_k: int = 60
    candidate_multiplier: int = 4

    def __post_init__(self):
        valid_strategies = {
            "fixed",
            "recursive",
            "semantic",
            "markdown",
            "parent_child",
            "parent-child",
        }

        if self.chunking_strategy not in valid_strategies:
            raise ValueError(
                "chunking_strategy must be one of: "
                "fixed, recursive, semantic, markdown, parent_child"
            )

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "chunk_overlap must be >= 0 and smaller than chunk_size"
            )

        if self.parent_chunk_size <= 0:
            raise ValueError("parent_chunk_size must be positive")

        if self.child_chunk_size <= 0:
            raise ValueError("child_chunk_size must be positive")

        if not 0 <= self.child_chunk_overlap < self.child_chunk_size:
            raise ValueError(
                "child_chunk_overlap must be >= 0 and "
                "smaller than child_chunk_size"
            )

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(
            os.getenv("DATA_DIR", str(BASE_DIR / "data"))
        )

        if not data_dir.is_absolute():
            data_dir = (BASE_DIR / data_dir).resolve()

        strategy = os.getenv(
            "CHUNKING_STRATEGY", "semantic"
        ).strip().lower().replace("-", "_")

        return cls(
            api_key=(
                os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or ""
            ),

            embed_model=os.getenv(
                "GEMINI_EMBED_MODEL",
                "gemini-embedding-001",
            ),

            gen_model=os.getenv(
                "GEMINI_GEN_MODEL",
                "gemini-3.5-flash-lite",
            ),

            embed_dim=int(os.getenv("EMBED_DIM", "768")),

            embed_batch_size=int(
                os.getenv("EMBED_BATCH_SIZE", "32")
            ),

            embed_min_interval=float(
                os.getenv("EMBED_MIN_INTERVAL", "0.7")
            ),

            max_retries=int(
                os.getenv("MAX_RETRIES", "6")
            ),

            data_dir=data_dir,

            chunking_strategy=strategy,

            chunk_size=int(
                os.getenv("CHUNK_SIZE", "1000")
            ),

            chunk_overlap=int(
                os.getenv("CHUNK_OVERLAP", "150")
            ),

            breakpoint_percentile=float(
                os.getenv("BREAKPOINT_PERCENTILE", "90")
            ),

            buffer_size=int(
                os.getenv("BUFFER_SIZE", "1")
            ),

            min_chunk_chars=int(
                os.getenv("MIN_CHUNK_CHARS", "300")
            ),

            max_chunk_chars=int(
                os.getenv("MAX_CHUNK_CHARS", "1800")
            ),

            overlap_sentences=int(
                os.getenv("OVERLAP_SENTENCES", "1")
            ),

            parent_chunk_size=int(
                os.getenv("PARENT_CHUNK_SIZE", "1800")
            ),

            child_chunk_size=int(
                os.getenv("CHILD_CHUNK_SIZE", "500")
            ),

            child_chunk_overlap=int(
                os.getenv("CHILD_CHUNK_OVERLAP", "75")
            ),
        )
