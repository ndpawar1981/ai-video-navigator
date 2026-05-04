"""
youtube_utils.py
Utilities for YouTube URL parsing, transcript extraction, and timestamp link generation.
"""

import re
from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id(youtube_url: str) -> str:
    """
    Extracts the video ID from any YouTube URL format.

    Supports:
    - https://www.youtube.com/watch?v=abc123
    - https://youtu.be/abc123
    - https://www.youtube.com/embed/abc123

    Args:
        youtube_url: Any valid YouTube URL

    Returns:
        The video ID string (e.g., 'abc123')
    """
    patterns = [
        r"youtube\.com/watch\?v=([^&]+)",
        r"youtu\.be/([^?]+)",
        r"youtube\.com/embed/([^?]+)"
    ]
    for pattern in patterns:
        match = re.search(pattern, youtube_url)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract video ID from URL: {youtube_url}")


def generate_youtube_link(video_id: str, timestamp_seconds: float) -> str:
    """
    Generates a YouTube deep link URL that jumps to a specific timestamp.

    Uses YouTube's t= parameter which accepts seconds as an integer.

    Args:
        video_id: The YouTube video ID
        timestamp_seconds: The timestamp in seconds (from transcript or Whisper)

    Returns:
        Clickable YouTube URL that jumps directly to that moment
    """
    seconds = int(timestamp_seconds)
    return f"https://www.youtube.com/watch?v={video_id}&t={seconds}"


def format_timestamp(seconds: float) -> str:
    """
    Converts seconds to human-readable HH:MM:SS or MM:SS display format.

    Args:
        seconds: Time in seconds (float from Whisper or transcript API)

    Returns:
        Formatted string like '42:15' or '1:12:45'
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def get_youtube_transcript(video_id: str) -> list[dict]:
    """
    Fetches the YouTube auto-generated or manual transcript with timestamps.

    Uses the YouTube Transcript API which pulls captions directly from YouTube
    without downloading the video — instant and free.

    Supports both old API (<=0.6) and new API (>=0.7) syntax automatically.

    Args:
        video_id: The YouTube video ID

    Returns:
        List of dicts with keys: start, end, text, timestamp_display, youtube_link
    """
    # Version 1.2.4+ syntax — instance method, returns FetchedTranscript object
    # Call .to_raw_data() to get list of dicts with text/start/duration
    ytt_api = YouTubeTranscriptApi()
    fetched = ytt_api.fetch(video_id)
    raw = fetched.to_raw_data()

    segments = []
    for item in raw:
        start = item["start"]
        segments.append({
            "start": start,
            "end": start + item["duration"],
            "text": item["text"].strip(),
            "timestamp_display": format_timestamp(start),
            "youtube_link": generate_youtube_link(video_id, start)
        })

    return segments