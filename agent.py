"""
agent.py
LangGraph agentic retrieval graph for the AI Video Navigator.

Implements the Corrective RAG pattern:
  Retrieve → Grade Relevance → (loop if not relevant) → Generate Response

Why LangGraph instead of a simple search function?
A basic similarity search always returns results even when they're irrelevant.
The LangGraph agent grades the retrieved chunks and decides whether they
actually answer the question — looping back to refine the search if not.

This is the architectural pattern that impressed in the PwC interview question.
"""

from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os

load_dotenv()

CHROMA_DIR = "./chromadb"

# ── LLM Setup ──────────────────────────────────────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ── Pydantic model for structured relevance grading ────────────────────────
class RelevanceGrade(BaseModel):
    """
    Structured output for relevance grading.
    Forces the LLM to return a predictable binary score
    instead of free-text that would be hard to parse.
    """
    score: str = Field(
        description="'relevant' if the content answers the question, "
                    "'not_relevant' if it does not"
    )
    reason: str = Field(
        description="One sentence explaining the grading decision"
    )


grader_llm = llm.with_structured_output(RelevanceGrade)


# ── Agent State ─────────────────────────────────────────────────────────────
class VideoSearchState(TypedDict):
    """
    State dictionary that flows between all nodes in the LangGraph graph.

    LangGraph passes this state from node to node — each node reads
    what it needs and writes back its results. This replaces passing
    individual arguments between functions.
    """
    question: str               # User's original question
    refined_question: str       # Simplified version if first search fails
    retrieved_chunks: list      # Raw results from ChromaDB
    relevance: str              # 'relevant' or 'not_relevant'
    timestamp_display: str      # Human-readable timestamp e.g. '42:15'
    youtube_link: str           # YouTube deep link (empty for local videos)
    start_seconds: float        # Start position for Streamlit video player
    source_type: str            # 'youtube' or 'local'
    video_title: str            # Video name for display
    summary: str                # AI-generated summary of what user will learn
    attempts: int               # Loop counter — prevents infinite retry loops


# ── Node 1: Retrieve ────────────────────────────────────────────────────────
def retrieve(state: VideoSearchState) -> VideoSearchState:
    """
    Performs semantic similarity search in ChromaDB.

    Uses the refined question if a previous attempt failed,
    otherwise uses the original question.
    """
    query = state.get("refined_question") or state["question"]

    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="videos"
    )

    results = vectorstore.similarity_search_with_score(query, k=4)

    state["retrieved_chunks"] = results
    state["attempts"] = state.get("attempts", 0) + 1

    return state


# ── Node 2: Grade Relevance ──────────────────────────────────────────────────
def grade_relevance(state: VideoSearchState) -> VideoSearchState:
    """
    Uses an LLM with structured output to grade whether the retrieved
    chunks actually answer the user's question.

    This is the key difference between a simple RAG pipeline and an agent.
    A pipeline always returns whatever it found. The agent evaluates quality
    before deciding what to do next.
    """
    if not state["retrieved_chunks"]:
        state["relevance"] = "not_relevant"
        return state

    best_doc, score = state["retrieved_chunks"][0]

    grade = grader_llm.invoke(
        f"""You are grading whether retrieved video transcript content 
        answers a learner's question.

        Question: {state['question']}

        Retrieved transcript content:
        {best_doc.page_content[:600]}

        Grade: is this content relevant to what the learner asked?
        """
    )

    state["relevance"] = grade.score
    return state


# ── Node 3: Refine Search ────────────────────────────────────────────────────
def refine_search(state: VideoSearchState) -> VideoSearchState:
    """
    When retrieved content is not relevant, simplifies the query
    and tries again with a broader search term.

    This prevents the agent from giving up immediately when the first
    search doesn't return perfect results.
    """
    simplified = llm.invoke(
        f"""The question "{state['question']}" returned irrelevant results 
        from a video transcript search.
        
        Write a simpler, broader version of this question in 3-5 words only.
        Return only the simplified question — nothing else.
        """
    )
    state["refined_question"] = simplified.content.strip()
    return state


# ── Node 4: Generate Response ────────────────────────────────────────────────
def generate_response(state: VideoSearchState) -> VideoSearchState:
    """
    Extracts timestamp metadata from the best chunk and generates
    an AI summary of what the learner will find at that point in the video.

    For YouTube videos: returns a clickable deep link
    For local videos: returns start_seconds for Streamlit video player
    """
    if not state["retrieved_chunks"]:
        state["summary"] = "Sorry, I could not find relevant content for your question."
        state["timestamp_display"] = "N/A"
        state["youtube_link"] = ""
        state["start_seconds"] = 0.0
        return state

    best_doc, _ = state["retrieved_chunks"][0]
    metadata = best_doc.metadata

    # Extract metadata
    state["timestamp_display"] = metadata.get("timestamp_display", "Unknown")
    state["youtube_link"] = metadata.get("youtube_link", "")
    state["start_seconds"] = float(metadata.get("start_seconds", 0))
    state["source_type"] = metadata.get("source_type", "local")
    state["video_title"] = metadata.get(
        "video_title",
        metadata.get("video_filename", "Training Video")
    )

    # Generate learning summary
    response = llm.invoke(
        f"""A learner asked: "{state['question']}"

        The most relevant section of the training video contains:
        "{best_doc.page_content[:800]}"

        Write 3-4 bullet points about exactly what the learner will learn
        in this section. Be specific, practical, and helpful.
        Format as bullet points starting with •
        """
    )

    state["summary"] = response.content
    return state


# ── Conditional Edge: Retry or Generate ─────────────────────────────────────
def should_retry(state: VideoSearchState) -> str:
    """
    Decides whether to retry with a refined search or generate the response.

    Returns 'generate' if:
    - Retrieved content is relevant
    - Already tried 2 times (give up gracefully)

    Returns 'refine' if:
    - Content not relevant AND haven't exceeded retry limit
    """
    if state["relevance"] == "relevant":
        return "generate"
    elif state.get("attempts", 0) >= 2:
        # Give up after 2 attempts — return best available result
        return "generate"
    else:
        return "refine"


# ── Build The Graph ──────────────────────────────────────────────────────────
def build_agent():
    """
    Constructs and compiles the LangGraph state graph.

    Graph structure:
    retrieve → grade → (conditional) → generate or refine → retrieve (loop)

    The conditional edge is what makes this agentic — the graph decides
    at runtime whether to return an answer or search again.
    """
    graph = StateGraph(VideoSearchState)

    # Add nodes
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade_relevance)
    graph.add_node("generate", generate_response)
    graph.add_node("refine", refine_search)

    # Set entry point
    graph.set_entry_point("retrieve")

    # Add edges
    graph.add_edge("retrieve", "grade")

    # Conditional edge — the decision point
    graph.add_conditional_edges(
        "grade",
        should_retry,
        {
            "generate": "generate",
            "refine": "refine"
        }
    )

    graph.add_edge("refine", "retrieve")   # Loop back after refinement
    graph.add_edge("generate", END)        # Done

    return graph.compile()


# Compile once at module load
agent = build_agent()


def run_agent(question: str) -> VideoSearchState:
    """
    Runs the LangGraph agent for a given question.

    Args:
        question: The learner's natural language question

    Returns:
        Final VideoSearchState with timestamp, link, and summary
    """
    initial_state: VideoSearchState = {
        "question": question,
        "refined_question": "",
        "retrieved_chunks": [],
        "relevance": "",
        "timestamp_display": "",
        "youtube_link": "",
        "start_seconds": 0.0,
        "source_type": "",
        "video_title": "",
        "summary": "",
        "attempts": 0
    }

    return agent.invoke(initial_state)
