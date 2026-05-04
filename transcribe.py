"""
transcribe.py
Local video transcription using faster-whisper.
Used for internal/enterprise MP4 files that are not on YouTube.

faster-whisper is 4x faster than standard Whisper on CPU
with the same accuracy — ideal for enterprise batch processing.
"""

from faster_whisper import WhisperModel


def format_timestamp(seconds: float) -> str:
    """
    Converts seconds to human-readable MM:SS or HH:MM:SS format.

    Args:
        seconds: Time position in seconds

    Returns:
        Human-readable timestamp string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def transcribe_local_video(video_path: str, model_size: str = "base") -> list[dict]:
    """
    Transcribes a local MP4 file using faster-whisper and returns
    timestamped text segments.

    faster-whisper uses CTranslate2 under the hood for 4x speed improvement
    over standard Whisper while maintaining the same accuracy.

    Args:
        video_path: Path to the local MP4 file
        model_size: Whisper model to use — 'tiny', 'base', 'small', 'medium', 'large'
                    'base' is recommended for portfolio demos (fast + accurate enough)

    Returns:
        List of dicts with keys: start, end, text, timestamp_display
        Note: youtube_link is not included — caller sets start_time in Streamlit player
    """
    print(f"Loading faster-whisper model: {model_size}")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    print(f"Transcribing: {video_path}")
    segments, info = model.transcribe(
        video_path,
        beam_size=5,
        word_timestamps=False   # segment-level is enough for our use case
    )

    results = []
    for segment in segments:
        results.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip(),
            "timestamp_display": format_timestamp(segment.start)
        })

    print(f"Transcription complete: {len(results)} segments")
    return results
