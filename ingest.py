#!/usr/bin/env python
"""CLI ingestion.

Examples:
    python ingest.py data/sample                 # ingest a folder (recursive)
    python ingest.py report.pdf notes.md         # ingest specific files
    python ingest.py --list                      # list indexed documents
    python ingest.py --delete report.pdf         # remove a document
    python ingest.py data/sample --force         # re-ingest even if unchanged
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline
from rag.store import VectorStore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Files or folders to ingest")
    ap.add_argument("--force", action="store_true", help="Re-ingest unchanged files")
    ap.add_argument("--list", action="store_true", help="List indexed documents")
    ap.add_argument("--delete", metavar="NAME", help="Delete a document by name")
    ap.add_argument("--percentile", type=float, help="Semantic breakpoint percentile (default 90)")
    args = ap.parse_args()

    s = Settings.from_env()
    store = VectorStore(s.index_dir, s.embed_dim)

    if args.list:
        for d in store.list_documents():
            print(f"{d['name']:50s} {d['n_chunks']:5d} chunks   {d['created_at']}")
        print(store.stats())
        return 0

    if args.delete:
        print("Deleted." if store.delete_document(args.delete) else "Not found.")
        return 0

    if not args.paths:
        ap.print_help()
        return 1

    if args.percentile:
        from dataclasses import replace
        s = replace(s, breakpoint_percentile=args.percentile)

    files: list[Path] = []
    for p in map(Path, args.paths):
        if p.is_dir():
            files += [f for f in sorted(p.rglob("*")) if f.suffix.lower() in SUPPORTED_EXTENSIONS]
        elif p.exists():
            files.append(p)
        else:
            print(f"! not found: {p}")

    pipeline = IngestionPipeline(store, GeminiClient(s), s)
    for f in files:
        last = {"stage": ""}

        def progress(stage: str, frac: float) -> None:
            if stage != last["stage"]:
                last["stage"] = stage
                print(f"   {frac * 100:5.1f}%  {stage}", flush=True)

        print(f"-> {f}")
        try:
            res = pipeline.ingest_path(f, force=args.force, progress=progress)
            print(f"   {res.status}: {res.n_chunks} chunks")
        except Exception as e:  # keep going on bad files
            print(f"   ERROR: {e}")

    print(store.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
