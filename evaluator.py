"""Groq-powered answer evaluation and voice transcription."""

import io
import json
import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TRANSCRIBE_MODEL = "whisper-large-v3-turbo"

DIMENSIONS = (
    "Technical accuracy",
    "Relevance",
    "Clarity",
    "Completeness",
)


def get_api_key():
    """Find the Groq key in the environment or in Streamlit secrets."""

    key = os.getenv("GROQ_API_KEY")

    if key:
        return key.strip()

    try:
        import streamlit as st

        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None

    return key.strip() if key else None


def _client():

    key = get_api_key()

    if not key:

        raise RuntimeError(
            "A Groq API key is required. Add GROQ_API_KEY to your .env "
            "file or paste a key in the sidebar."
        )

    try:
        from groq import Groq
    except ImportError as error:
        raise RuntimeError(
            "The groq package is not installed. Run: pip install groq"
        ) from error

    return Groq(api_key=key)


def _clamp(value, low=0, high=100):

    try:
        number = float(value)
    except (TypeError, ValueError):
        return low

    return int(max(low, min(high, round(number))))


def _tidy_list(value):

    if isinstance(value, str):

        value = [
            part.strip(" -•\t")
            for part in value.replace("\n", ";").split(";")
        ]

    if not isinstance(value, (list, tuple)):

        value = [value] if value else []

    return [str(item).strip() for item in value if str(item).strip()]


def _normalize_result(data, answer):

    if not isinstance(data, dict):
        data = {}

    raw_dimensions = data.get("dimensions") or {}

    dimensions = {}

    for name in DIMENSIONS:

        value = None

        for key, candidate in raw_dimensions.items():

            if name.lower().replace(" ", "_") in str(key).lower().replace(" ", "_"):
                value = candidate
                break

        if value is None:
            value = data.get(name.lower().replace(" ", "_"))

        dimensions[name] = _clamp(value, 0, 100)

    score = data.get("score", data.get("overall_score"))

    if score is None:

        score = sum(dimensions.values()) / len(dimensions)

    score = _clamp(score)

    verdict = str(data.get("verdict") or "").strip()

    if not verdict:

        if score >= 85:
            verdict = "Excellent"
        elif score >= 70:
            verdict = "Strong"
        elif score >= 50:
            verdict = "Getting there"
        else:
            verdict = "Needs work"

    return {
        "score": score,
        "verdict": verdict,
        "dimensions": dimensions,
        "strengths": _tidy_list(data.get("strengths"))[:4],
        "improvements": _tidy_list(data.get("improvements"))[:4],
        "feedback": str(data.get("feedback") or "").strip(),
        "ideal_answer": str(
            data.get("ideal_answer")
            or data.get("model_answer")
            or ""
        ).strip(),
        "follow_up": str(
            data.get("follow_up")
            or data.get("follow_up_question")
            or ""
        ).strip(),
        "answer_words": len(str(answer).split()),
    }


def evaluate_answer(question, answer, role="General", difficulty="Standard"):
    """Score one answer and return a structured result."""

    if not str(answer or "").strip():

        raise ValueError("The answer is empty.")

    prompt = f"""
You are a senior technical interviewer and coach.

Target role: {role}
Difficulty: {difficulty}

Interview question:
{question}

Candidate answer:
{answer}

Score the answer honestly. Return ONLY a JSON object with this shape:
{{
  "score": <integer 0-100, weighted overall score>,
  "verdict": "<two or three words, for example 'Strong' or 'Needs work'>",
  "dimensions": {{
    "Technical accuracy": <integer 0-100>,
    "Relevance": <integer 0-100>,
    "Clarity": <integer 0-100>,
    "Completeness": <integer 0-100>
  }},
  "strengths": ["<short point>", "<short point>"],
  "improvements": ["<short point>", "<short point>"],
  "feedback": "<three or four sentences of specific coaching>",
  "ideal_answer": "<a concise model answer, 120 words or less>",
  "follow_up": "<one interview question that tests this answer deeper>"
}}

Be specific. Quote the answer where it helps. Do not invent facts about the candidate.
"""

    response = _client().chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise interview evaluator. "
                    "You always reply with valid JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.25,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content or "{}"

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")

        data = json.loads(content[start:end + 1]) if start != -1 else {}

    return _normalize_result(data, answer)


def transcribe_audio(audio_bytes, filename="answer.wav"):
    """Convert a voice answer to text with Whisper on Groq."""

    if not audio_bytes:
        raise ValueError("No audio was recorded.")

    file_like = io.BytesIO(audio_bytes)

    response = _client().audio.transcriptions.create(
        file=(filename, file_like.read()),
        model=TRANSCRIBE_MODEL,
        response_format="text",
    )

    if isinstance(response, str):
        return response.strip()

    return str(getattr(response, "text", "")).strip()
