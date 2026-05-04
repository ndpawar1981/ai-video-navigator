# 🎬 AI Training Video Navigator

An intelligent video learning assistant that transcribes training videos, understands their content semantically, and helps learners jump directly to the exact topic they want to learn — with a clickable timestamp link and AI-generated summary of what they'll learn.

> **Live App:** [Coming Soon — Deploying to Streamlit Cloud]
> **GitHub Portfolio:** [github.com/ndpawar81](https://github.com/ndpawar81)
> **Related Project:** [Contextual RAG Assistant](https://ndpawar81-contextual-rag-app.streamlit.app/)

---

## 🎯 The Problem This Solves

Training videos are long. A 3-hour course on LangGraph shouldn't require watching from minute zero if you already know Python and LangChain. Today learners either scrub through manually or give up.

**This app solves that.** Ask "Where does LangGraph state management start?" and get the exact timestamp — with a clickable link that jumps you there instantly.

---

## 🤖 What It Does

1. **Upload any training video** (MP4) or paste a YouTube URL
2. **Ask any question** about the content in natural language
3. **Get the exact timestamp** where that topic is covered
4. **Click the link** to jump directly to that moment
5. **Read the AI summary** of what you'll learn in that section

Example:

```
User: "I already know Python. Where should I start to learn LangGraph?"

AI:   LangGraph is introduced at 1:12:45 in the video.

      📍 Jump here: https://youtube.com/watch?v=abc123&t=4365

      What you'll learn in this section:
      • What LangGraph state is and why it matters
      • How nodes read from and write to state
      • How conditional edges create decision loops in agents
      • Building your first simple LangGraph graph
```

---

## 🏗️ Architecture

```
Training Video (MP4 / YouTube URL)
         ↓
Step 1: Transcription Pipeline (Whisper)
         → Audio → Text with timestamps for every segment
         ↓
Step 2: Contextual Chunking (LangChain)
         → Group segments into meaningful chunks
         → Preserve timestamp metadata per chunk
         → Generate YouTube deep links (t= parameter)
         ↓
Step 3: Vector Embedding (ChromaDB)
         → Embed chunks with OpenAI embeddings
         → Store timestamp + YouTube link as metadata
         ↓
Step 4: Agentic Retrieval (LangGraph)
         → User asks question
         → Retrieve relevant chunks
         → Grade relevance (are these chunks actually helpful?)
         → If YES: generate timestamp link + summary
         → If NO: broaden search or ask clarifying question
         ↓
Step 5: Response (Streamlit)
         → Display clickable YouTube timestamp link
         → Show AI summary of what user will learn
         → Embed video player at exact timestamp (for local files)
```

---

## 🔄 LangGraph Agentic Flow

This is what makes the app truly agentic — not just a retrieval pipeline:

```
User Question
      ↓
[Node 1: Retrieve]
      → Semantic search ChromaDB
      → Return top-k chunks with timestamps
      ↓
[Node 2: Grade Relevance]  ← Conditional Edge
      → LLM grades: are these chunks actually relevant?
      → Score: relevant / not_relevant
      ↓
If NOT relevant → [Node 3: Refine Search]
      → Broaden query, try alternative terms
      → Loop back to Node 1
      ↓
If RELEVANT → [Node 4: Generate Response]
      → Extract timestamp from best chunk
      → Generate YouTube deep link
      → Summarize what user will learn
      ↓
Final Answer with Clickable Timestamp Link
```

The agent decides at runtime whether retrieved content is good enough — or whether it needs to search again. This is the Corrective RAG pattern implemented with LangGraph.

---

## 🛠️ Tools Used

| Tool | Purpose |
|---|---|
| **Whisper (OpenAI)** | Speech-to-text transcription with timestamps |
| **LangChain** | Document chunking, embedding pipeline, retrieval |
| **ChromaDB** | Vector database with timestamp metadata storage |
| **OpenAI GPT-4o-mini** | LLM for relevance grading and response generation |
| **LangGraph** | Agentic graph — retrieve, grade, decide, respond |
| **Streamlit** | Web UI with video player and chat interface |
| **yt-dlp** | YouTube video download and metadata extraction |
| **Python** | Core language |

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install openai-whisper langchain langchain-openai chromadb \
            langgraph streamlit yt-dlp pydantic python-dotenv
```

### API Keys

Create a `.env` file:

```
OPENAI_API_KEY=your-openai-api-key-here
```

### Run The App

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
ai-video-navigator/
│
├── app.py                    ← Streamlit UI — main entry point
├── transcribe.py             ← Whisper transcription pipeline
├── ingest.py                 ← Chunking, embedding, ChromaDB storage
├── agent.py                  ← LangGraph agentic retrieval graph
├── youtube_utils.py          ← YouTube URL parsing & timestamp links
├── requirements.txt
├── .env                      ← API keys (never commit this)
└── README.md
```

---

## 📐 Key Code Patterns

### Whisper Transcription with Timestamps

```python
import whisper

def transcribe_video(video_path: str) -> list[dict]:
    """
    Transcribes a video file and returns segments with timestamps.
    
    Returns:
        List of dicts with 'start', 'end', 'text' keys
    """
    model = whisper.load_model("base")
    result = model.transcribe(video_path)
    
    return [
        {
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"].strip(),
            "timestamp_display": format_timestamp(segment["start"])
        }
        for segment in result["segments"]
    ]

def format_timestamp(seconds: float) -> str:
    """Converts seconds to HH:MM:SS display format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
```

### YouTube Deep Link Generation

```python
def generate_youtube_link(video_id: str, timestamp_seconds: float) -> str:
    """
    Generates a YouTube URL that jumps to a specific timestamp.
    
    Args:
        video_id: YouTube video ID extracted from URL
        timestamp_seconds: Start time in seconds from Whisper
    
    Returns:
        Clickable YouTube URL with t= timestamp parameter
    """
    seconds = int(timestamp_seconds)
    return f"https://www.youtube.com/watch?v={video_id}&t={seconds}"

def extract_video_id(youtube_url: str) -> str:
    """Extracts video ID from any YouTube URL format."""
    import re
    patterns = [
        r"youtube\.com/watch\?v=([^&]+)",
        r"youtu\.be/([^?]+)",
        r"youtube\.com/embed/([^?]+)"
    ]
    for pattern in patterns:
        match = re.search(pattern, youtube_url)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract video ID from: {youtube_url}")
```

### LangGraph Agent State

```python
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END

class VideoSearchState(TypedDict):
    """State that flows between all nodes in the agent graph."""
    question: str                    # User's original question
    retrieved_chunks: list           # Chunks from ChromaDB
    relevance_score: str             # "relevant" or "not_relevant"
    timestamp_seconds: float         # Best matching timestamp
    youtube_link: str                # Generated deep link
    summary: str                     # AI summary of that section
    search_attempts: int             # Prevent infinite loops
```

---

## 🧠 Key Concepts Demonstrated

- **Whisper ASR** — speech-to-text with precise timestamp extraction
- **Timestamp metadata** — preserving and querying video position in vector DB
- **YouTube deep linking** — t= parameter for jumping to exact moments
- **LangGraph Corrective RAG** — retrieve → grade → decide → loop or answer
- **Conditional edges** — agent decides at runtime whether to refine or respond
- **TypedDict state** — structured state flowing between LangGraph nodes
- **Contextual chunking** — grouping transcript segments into meaningful units
- **Pydantic grading** — structured LLM output for relevance scoring

---

## 🔮 Future Enhancements

- Multi-video support — ask questions across an entire course library
- Personalized learning paths — agent creates ordered curriculum based on skill level
- Progress tracking — remember which sections user has already watched
- Speaker identification — tag segments by which instructor is speaking
- Slide extraction — OCR on video frames to capture slide text alongside audio
- Quiz generation — auto-generate comprehension questions from each section

---

## 🔗 Related Projects

- **Contextual RAG Assistant** — [Live App](https://ndpawar81-contextual-rag-app.streamlit.app/) | [GitHub](https://github.com/ndpawar81/contextual-rag-app)
- **ReAct Research Agent** — [GitHub](https://github.com/ndpawar81/react-research-agent)
- **TennCare Agentic RAG** *(in development)* — Medicaid policy Q&A using LangGraph

---

## 👤 Author

**Nitin Pawar**
AI Engineer | 20+ Years Healthcare & FinTech Systems
[LinkedIn](https://linkedin.com/in/nitin-pawar-ds) | [GitHub](https://github.com/ndpawar81)

---

*This project was inspired by a real interview question: "If someone wants to learn LangGraph from a long training video, how can AI help them start exactly where they need to?" This is the answer — built and deployed.*
