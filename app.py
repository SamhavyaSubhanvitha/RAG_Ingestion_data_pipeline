"""Streamlit front-end for the Gemini + FAISS hybrid RAG system.   Run:  streamlit run app.py"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import streamlit as st

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.store import VectorStore

st.set_page_config(page_title="Gemini RAG", page_icon="📚", layout="wide")
BASE = Settings.from_env()


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    return VectorStore(Path(index_dir), dim)  # loads persisted FAISS index from disk


@st.cache_resource(show_spinner=False)
def get_client(api_key: str, embed_model: str, gen_model: str, dim: int) -> GeminiClient:
    return GeminiClient(replace(BASE, api_key=api_key, embed_model=embed_model, gen_model=gen_model, embed_dim=dim))


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            page = f" · page {s['page']}" if s.get("page") else ""
            ranks = f"dense #{s['dense_rank'] or '–'} · bm25 #{s['bm25_rank'] or '–'}"
            st.markdown(f"**[{s['n']}] {s['source']}**{page}  \n`score {s['score']}` · {ranks}")
            st.caption(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))
            st.divider()


# --------------------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])

try:
    store = get_store(str(BASE.index_dir), BASE.embed_dim)
except ValueError as e:  # embedding-dimension mismatch with persisted index
    st.error(str(e))
    st.stop()

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 Gemini RAG")

    st.subheader("🔑 API")
    api_key = st.text_input(
        "Gemini API key", type="password", placeholder="loaded from .env" if BASE.api_key else "paste key",
        help="Free key: https://aistudio.google.com/apikey",
    ) or BASE.api_key
    gen_model = st.text_input("Generation model", BASE.gen_model)
    client = get_client(api_key, BASE.embed_model, gen_model, BASE.embed_dim) if api_key else None
    if not client:
        st.warning("Enter a Gemini API key to ingest and chat.")

    st.subheader("📥 Ingest documents")
    files = st.file_uploader(
        "PDF, DOCX, TXT, MD",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )
    with st.expander("Semantic chunking settings"):
        pct = st.slider("Breakpoint percentile", 50, 99, int(BASE.breakpoint_percentile),
                        help="Higher = fewer, larger chunks.")
        min_c, max_c = st.slider("Chunk size range (chars)", 100, 4000, (BASE.min_chunk_chars, BASE.max_chunk_chars), step=50)
        overlap = st.slider("Overlap (sentences)", 0, 3, BASE.overlap_sentences)
        force = st.checkbox("Force re-ingest unchanged files", False)

    if st.button("Ingest", type="primary", disabled=not (files and client), use_container_width=True):
        cfg = replace(BASE, api_key=api_key, breakpoint_percentile=float(pct), min_chunk_chars=min_c,
                      max_chunk_chars=max_c, overlap_sentences=overlap)
        ingestor = IngestionPipeline(store, client, cfg)
        BASE.uploads_dir.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0)
        log = []
        for f in files:
            dest = BASE.uploads_dir / Path(f.name).name
            dest.write_bytes(f.getbuffer())
            try:
                res = ingestor.ingest_path(
                    dest, force=force,
                    progress=lambda stage, frac, n=f.name: bar.progress(min(max(frac, 0.0), 1.0), text=f"{n}: {stage}"),
                )
                log.append(f"{'✅' if res.status == 'ingested' else '⏭️'} {res.name}: {res.status} ({res.n_chunks} chunks)")
            except Exception as e:
                log.append(f"❌ {f.name}: {e}")
        ss.ingest_log = log
        ss.uploader_key += 1
        st.rerun()

    for line in ss.ingest_log:
        st.caption(line)

    st.subheader("🗂️ Indexed documents")
    stats = store.stats()
    st.caption(f"{stats['documents']} docs · {stats['chunks']} chunks · dim {stats['dim']} · persisted in `{BASE.index_dir.name}/`")
    for d in store.list_documents():
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{d['name']}**  \n<small>{d['n_chunks']} chunks</small>", unsafe_allow_html=True)
        if c2.button("🗑", key=f"del_{d['doc_id']}", help="Delete from index"):
            store.delete_document(d["name"])
            (BASE.uploads_dir / d["name"]).unlink(missing_ok=True)
            st.rerun()
    if st.button("↻ Reload index from disk", use_container_width=True):
        store.reload()
        st.rerun()

    st.subheader("🔎 Retrieval")
    top_k = st.slider("Top-K chunks", 1, 15, BASE.top_k)
    alpha = st.slider("Dense ↔ BM25 weight", 0.0, 1.0, BASE.alpha, 0.05,
                      help="1.0 = semantic only, 0.0 = keyword only")
    fusion = st.selectbox("Fusion", ["rrf", "weighted"], help="RRF = Reciprocal Rank Fusion")
    rewrite = st.checkbox("Rewrite follow-ups (+1 LLM call)", True)

    if st.button("Clear chat", use_container_width=True):
        ss.messages = []
        st.rerun()

# --------------------------------------------------------------------------- chat
st.header("Chat with your documents")
st.caption("Hybrid retrieval (Gemini embeddings + FAISS + BM25) · semantic chunking · persistent index")

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

has_docs = stats["chunks"] > 0
if not has_docs:
    st.info("No documents indexed yet. Upload files in the sidebar (try `data/sample/rag_overview.md`).")

question = st.chat_input("Ask a question about your documents…", disabled=not (client and has_docs))
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            cfg = replace(BASE, api_key=api_key, gen_model=gen_model)
            rag = RAGPipeline(store, client, cfg)
            with st.spinner("Retrieving…"):
                search_q = rag.condense_question(question, history) if rewrite else question
                hits = rag.retrieve(search_q, top_k=top_k, alpha=alpha, fusion=fusion)
            if search_q != question:
                st.caption(f"🔍 Searched for: *{search_q}*")
            answer = st.write_stream(rag.stream_answer(question, hits, history))
            sources = [h.to_dict(i) for i, h in enumerate(hits, 1)]
            if sources:
                render_sources(sources)
            ss.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.caption("On the free tier this is often a rate limit (429). Wait a minute, or use a lighter model such as gemini-2.5-flash-lite.")
