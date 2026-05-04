"""
app.py
AI Training Video Navigator — Main Streamlit Application

Two tabs:
  Tab 1: YouTube Video — paste URL, uses YouTube Transcript API (instant, free)
  Tab 2: Local / Internal Video — upload MP4, uses faster-whisper (private, offline)

Both use the same ChromaDB backend and LangGraph agentic retrieval agent.

This project was built to answer a real technical interview question:
"If an employee wants to start learning LangGraph from a long training video,
how can AI help them jump to exactly the right section?"
"""

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from youtube_utils import extract_video_id, get_youtube_transcript
from transcribe import transcribe_local_video
from ingest import ingest_youtube, ingest_local_video, load_vectorstore
from agent import run_agent

load_dotenv()

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Training Video Navigator",
    page_icon="🎬",
    layout="wide"
)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("🎬 AI Training Video Navigator")
st.caption(
    "Ask any question about a training video — get the exact timestamp "
    "to jump to, plus an AI summary of what you'll learn."
)
st.markdown("---")

# ── Session State Init ───────────────────────────────────────────────────────
if "video_loaded" not in st.session_state:
    st.session_state.video_loaded = False
if "source_type" not in st.session_state:
    st.session_state.source_type = None
if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "local_video_bytes" not in st.session_state:
    st.session_state.local_video_bytes = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── Two Tabs ─────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📺 YouTube Video", "📁 Local / Internal Video"])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — YOUTUBE
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("YouTube Training Video")
    st.info(
        "Paste any YouTube URL. The transcript is extracted instantly using "
        "YouTube's built-in captions — no video download required."
    )

    youtube_url = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        key="yt_url"
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        load_yt = st.button("📥 Load YouTube Video", key="load_yt")

    if load_yt and youtube_url:
        try:
            with st.spinner("Extracting transcript from YouTube..."):
                video_id = extract_video_id(youtube_url)
                segments = get_youtube_transcript(video_id)

            with st.spinner("Building search index..."):
                ingest_youtube(
                    segments=segments,
                    video_id=video_id,
                    video_title=f"YouTube: {video_id}"
                )

            st.session_state.video_loaded = True
            st.session_state.source_type = "youtube"
            st.session_state.video_id = video_id
            st.session_state.chat_history = []

            st.success(
                f"✅ Video loaded! {len(segments)} transcript segments indexed. "
                f"Ask your question below."
            )

        except Exception as e:
            st.error(f"Error loading video: {str(e)}")
            st.info(
                "Make sure the video has captions enabled. "
                "Try a different video if this one doesn't work."
            )


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — LOCAL MP4
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Internal / Local Training Video")
    st.info(
        "Upload any MP4 file from your company. "
        "Transcription runs locally using faster-whisper — "
        "your video never leaves your machine."
    )

    uploaded_file = st.file_uploader(
        "Upload MP4 training video",
        type=["mp4", "mov", "avi", "mkv"],
        key="local_upload"
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        model_choice = st.selectbox(
            "Transcription model",
            ["base", "small", "medium"],
            index=0,
            help="base = fastest, small = better accuracy, medium = best accuracy"
        )

    load_local = st.button("🎙️ Transcribe & Index Video", key="load_local")

    if load_local and uploaded_file:
        with st.spinner(
            f"Transcribing with faster-whisper ({model_choice})... "
            "This may take a few minutes for long videos."
        ):
            # Save uploaded file to temp location
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".mp4"
            ) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            # Transcribe
            segments = transcribe_local_video(tmp_path, model_size=model_choice)

            # Store video bytes for playback
            with open(tmp_path, "rb") as f:
                st.session_state.local_video_bytes = f.read()

            os.unlink(tmp_path)  # clean up temp file

        with st.spinner("Building search index..."):
            ingest_local_video(
                segments=segments,
                video_filename=uploaded_file.name
            )

        st.session_state.video_loaded = True
        st.session_state.source_type = "local"
        st.session_state.video_id = None
        st.session_state.chat_history = []

        st.success(
            f"✅ Video indexed! {len(segments)} segments processed. "
            f"Ask your question below."
        )


# ════════════════════════════════════════════════════════════════════════════
# Q&A SECTION — appears after either video is loaded
# ════════════════════════════════════════════════════════════════════════════
st.markdown("---")

if st.session_state.video_loaded:
    st.subheader("🔍 Ask About The Video")

    # Show previous conversation
    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            if item.get("youtube_link"):
                st.success(f"Found at **{item['timestamp_display']}**")
                st.markdown(
                    f"### 📍 [Jump to this section ↗]({item['youtube_link']})"
                )
            else:
                st.success(f"Found at **{item['timestamp_display']}**")

            st.markdown("**What you'll learn here:**")
            st.markdown(item["summary"])

            # Show video player for local videos
            if (
                item.get("source_type") == "local"
                and st.session_state.local_video_bytes
            ):
                st.video(
                    st.session_state.local_video_bytes,
                    start_time=int(item.get("start_seconds", 0))
                )

    # Question input
    question = st.text_input(
        "Your question",
        placeholder="Where does LangGraph state management start?",
        key="question_input"
    )

    col1, col2 = st.columns([2, 3])
    with col1:
        ask_btn = st.button("🔍 Find It", type="primary", key="ask")

    if ask_btn and question:
        with st.spinner("Agent searching the video..."):
            result = run_agent(question)

        # Display result
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            if result.get("timestamp_display") and result["timestamp_display"] != "N/A":
                st.success(
                    f"Found at **{result['timestamp_display']}** "
                    f"in {result.get('video_title', 'the video')}"
                )

                # YouTube deep link
                if result.get("youtube_link"):
                    st.markdown(
                        f"### 📍 [Jump to this section on YouTube ↗]"
                        f"({result['youtube_link']})"
                    )

                # Local video player at exact timestamp
                elif (
                    result.get("source_type") == "local"
                    and st.session_state.local_video_bytes
                ):
                    st.markdown(
                        f"### ▶️ Playing from **{result['timestamp_display']}**"
                    )
                    st.video(
                        st.session_state.local_video_bytes,
                        start_time=int(result.get("start_seconds", 0))
                    )

                st.markdown("**What you'll learn here:**")
                st.markdown(result["summary"])

            else:
                st.warning(
                    "Could not find a specific section for that question. "
                    "Try rephrasing or ask about a different topic."
                )

        # Save to history
        st.session_state.chat_history.append({
            "question": question,
            "timestamp_display": result.get("timestamp_display", ""),
            "youtube_link": result.get("youtube_link", ""),
            "start_seconds": result.get("start_seconds", 0),
            "source_type": result.get("source_type", ""),
            "video_title": result.get("video_title", ""),
            "summary": result.get("summary", "")
        })

        st.rerun()

    # Clear history button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear conversation", key="clear"):
            st.session_state.chat_history = []
            st.rerun()

else:
    # Not loaded yet
    st.info(
        "👆 Load a YouTube video or upload a local MP4 above to get started."
    )

# ── Sidebar — About ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **AI Training Video Navigator** uses:
    - 🎙️ **Whisper** (faster-whisper) for local transcription
    - 📺 **YouTube Transcript API** for instant YouTube captions
    - 🗃️ **ChromaDB** for semantic vector search with timestamp metadata
    - 🤖 **LangGraph** for agentic retrieve → grade → decide loop
    - 🔗 **YouTube deep links** (t= parameter) for clickable timestamps
    - ▶️ **Streamlit video player** with start_time for local files

    ---
    **Built by Nitin Pawar**
    [GitHub](https://github.com/ndpawar81) |
    [LinkedIn](https://linkedin.com/in/nitin-pawar-ds)

    ---
    *Inspired by a real technical interview question about making
    training video navigation intelligent using AI.*
    """)

    st.markdown("---")
    st.caption("Requires OPENAI_API_KEY in .env file")
