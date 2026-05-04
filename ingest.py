"""
ingest.py
Ingestion pipeline — chunks transcripts and stores in ChromaDB with metadata.

Handles both sources:
- YouTube videos (transcript from API with YouTube deep links)
- Local MP4 files (transcript from faster-whisper with start_seconds for Streamlit player)

The key design decision: preserve timestamp metadata per chunk so the
retrieval layer can generate clickable links or video player positions.
"""

import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

# ChromaDB persistence directory
CHROMA_DIR = "./chromadb"


def chunk_segments(
    segments: list[dict],
    chunk_size: int = 8,
    overlap: int = 2
) -> list[dict]:
    """
    Groups Whisper/transcript segments into larger chunks for better retrieval.

    Why chunk? Individual segments (2-5 seconds) are too small for meaningful
    semantic search. Grouping 8 segments (~30-60 seconds) gives the LLM enough
    context to understand the topic being discussed.

    Overlap ensures topic transitions are captured in both adjacent chunks.

    Args:
        segments: List of transcript segments with start/end/text
        chunk_size: Number of segments per chunk (default 8 ≈ 30-60 seconds)
        overlap: Number of overlapping segments between chunks (default 2)

    Returns:
        List of chunks with combined text and timestamp metadata
    """
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(segments), step):
        group = segments[i:i + chunk_size]
        if not group:
            continue

        chunk_text = " ".join([s["text"] for s in group])

        chunk = {
            "text": chunk_text,
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "timestamp_display": group[0]["timestamp_display"]
        }

        # YouTube chunks include a deep link
        if "youtube_link" in group[0]:
            chunk["youtube_link"] = group[0]["youtube_link"]
            chunk["source_type"] = "youtube"

        # Local video chunks store start_seconds for Streamlit player
        else:
            chunk["start_seconds"] = group[0]["start"]
            chunk["source_type"] = "local"

        chunks.append(chunk)

    return chunks


def ingest_youtube(
    segments: list[dict],
    video_id: str,
    video_title: str = "YouTube Video",
    collection_name: str = "videos"
) -> Chroma:
    """
    Ingests YouTube transcript segments into ChromaDB.

    Each chunk is stored with YouTube deep link metadata so the app
    can return a clickable link to the exact timestamp.

    Args:
        segments: Timestamped segments from get_youtube_transcript()
        video_id: YouTube video ID for the collection namespace
        video_title: Human-readable title for display
        collection_name: ChromaDB collection name

    Returns:
        Chroma vectorstore ready for similarity search
    """
    chunks = chunk_segments(segments)

    texts = [c["text"] for c in chunks]
    metadatas = [
        {
            "video_id": video_id,
            "video_title": video_title,
            "timestamp_display": c["timestamp_display"],
            "youtube_link": c.get("youtube_link", ""),
            "start_seconds": c["start"],
            "source_type": "youtube"
        }
        for c in chunks
    ]

    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_texts(
        texts=texts,
        metadatas=metadatas,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=collection_name
    )

    print(f"Ingested {len(chunks)} chunks from YouTube video: {video_title}")
    return vectorstore


def ingest_local_video(
    segments: list[dict],
    video_filename: str,
    collection_name: str = "videos"
) -> Chroma:
    """
    Ingests local MP4 transcript segments into ChromaDB.

    Instead of YouTube links, stores start_seconds so Streamlit's
    video player can jump to the exact position in the uploaded file.

    Args:
        segments: Timestamped segments from transcribe_local_video()
        video_filename: Original filename for display metadata
        collection_name: ChromaDB collection name

    Returns:
        Chroma vectorstore ready for similarity search
    """
    chunks = chunk_segments(segments)

    texts = [c["text"] for c in chunks]
    metadatas = [
        {
            "video_filename": video_filename,
            "timestamp_display": c["timestamp_display"],
            "start_seconds": c["start"],
            "source_type": "local"
        }
        for c in chunks
    ]

    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_texts(
        texts=texts,
        metadatas=metadatas,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=collection_name
    )

    print(f"Ingested {len(chunks)} chunks from local video: {video_filename}")
    return vectorstore


def load_vectorstore(collection_name: str = "videos") -> Chroma:
    """
    Loads an existing ChromaDB vectorstore from disk.

    Used on app startup to avoid re-ingesting videos that were
    already processed in a previous session.

    Args:
        collection_name: ChromaDB collection to load

    Returns:
        Chroma vectorstore
    """
    embeddings = OpenAIEmbeddings()
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=collection_name
    )
