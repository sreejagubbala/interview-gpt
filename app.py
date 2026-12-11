# app.py

"""InterviewGPT: an AI interview coach built on RAG, Llama 3.3 and Whisper."""

import html
import os
import time
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import html as component_html

from evaluator import DIMENSIONS, evaluate_answer, get_api_key, transcribe_audio
from rag import create_vector_store, generate_question_entry
from resume_parser import extract_resume_text
from skill_extractor import extract_skills, group_skills


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="InterviewGPT — AI Interview Coach",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# PATHS AND CONSTANTS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent
QUESTION_PDF = PROJECT_ROOT / "Interview_Questions.pdf"

ROLES = [
    "Data Scientist",
    "ML Engineer",
    "AI / GenAI Engineer",
    "Data Analyst",
    "Software Engineer",
    "General",
]

DIFFICULTIES = ["Warm-up", "Standard", "Hard"]

TIME_LIMITS = {"Warm-up": 120, "Standard": 180, "Hard": 240}


# =========================================================
# STYLES
# =========================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@600;700;800&display=swap');

:root {
    --bg: #06181d;
    --card: rgba(12, 33, 39, 0.62);
    --border: rgba(140, 180, 176, 0.16);
    --muted: #8fadaa;
    --text: #e8f3f0;
    --teal: #14b8a6;
    --aqua: #22d3ee;
    --gold: #fbbf24;
}

html, body, [class*="css"] {
    font-family: 'Inter', system-ui, sans-serif;
}

.stApp {
    background:
        radial-gradient(1100px 560px at 8% -12%, rgba(20, 184, 166, 0.20), transparent 62%),
        radial-gradient(900px 520px at 102% 0%, rgba(34, 211, 238, 0.16), transparent 58%),
        radial-gradient(700px 500px at 50% 110%, rgba(34, 211, 238, 0.08), transparent 60%),
        var(--bg);
    color: var(--text);
}

#MainMenu, footer, [data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {
    visibility: hidden;
    height: 0;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.6rem;
    padding-bottom: 4rem;
}

h1, h2, h3, h4 {
    font-family: 'Sora', 'Inter', sans-serif;
    letter-spacing: -0.02em;
}

p, li, label, .stMarkdown {
    color: var(--text);
}

/* ---------------- Sidebar ---------------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #051a1f 0%, #072025 100%);
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1rem;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 6px;
}

.brand-mark {
    width: 42px;
    height: 42px;
    display: grid;
    place-items: center;
    border-radius: 13px;
    background: linear-gradient(135deg, #14b8a6, #22d3ee);
    font-size: 1.15rem;
    box-shadow: 0 8px 24px rgba(20, 184, 166, 0.35);
}

.brand-name {
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 1.12rem;
    line-height: 1.1;
}

.brand-sub {
    color: var(--muted);
    font-size: 0.76rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

/* ---------------- Hero ---------------- */
.hero {
    position: relative;
    padding: 46px 46px 40px;
    border-radius: 28px;
    background:
        radial-gradient(620px 300px at 88% 4%, rgba(34, 211, 238, 0.22), transparent 68%),
        radial-gradient(560px 300px at 6% 108%, rgba(251, 191, 36, 0.10), transparent 70%),
        radial-gradient(820px 320px at 16% 0%, rgba(20, 184, 166, 0.34), transparent 72%),
        linear-gradient(135deg, rgba(11, 43, 49, 0.95), rgba(6, 26, 31, 0.92));
    border: 1px solid rgba(45, 212, 191, 0.30);
    box-shadow: 0 30px 70px rgba(2, 6, 23, 0.55), 0 0 0 1px rgba(251, 191, 36, 0.05) inset,
        inset 0 1px 0 rgba(255, 255, 255, 0.07);
    overflow: hidden;
    margin-bottom: 1.6rem;
}

.hero::after {
    content: "";
    position: absolute;
    right: -120px;
    top: -140px;
    width: 360px;
    height: 360px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(34, 211, 238, 0.35), transparent 68%);
    filter: blur(4px);
}

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #99f6e4;
    margin-bottom: 18px;
}

.dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--gold);
    box-shadow: 0 0 12px var(--gold);
}

.hero-title {
    font-size: clamp(2rem, 4.4vw, 3.25rem);
    font-weight: 800;
    line-height: 1.06;
    margin: 0 0 16px;
    background: linear-gradient(100deg, #ffffff 10%, #99f6e4 55%, #fde68a 95%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    max-width: 640px;
    color: #a9c6c2;
    font-size: 1.02rem;
    line-height: 1.68;
    margin: 0 0 24px;
}

.hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    position: relative;
    z-index: 1;
}

.chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(20, 184, 166, 0.14);
    border: 1px solid rgba(45, 212, 191, 0.28);
    color: #ccfbf1;
    font-size: 0.78rem;
    font-weight: 500;
}

.chip.plain {
    background: rgba(140, 180, 176, 0.08);
    border-color: rgba(140, 180, 176, 0.2);
    color: #c6dedb;
}

.chip.skill {
    background: rgba(251, 191, 36, 0.10);
    border-color: rgba(251, 191, 36, 0.32);
    color: #fde68a;
    font-size: 0.8rem;
}

/* ---------------- Cards ---------------- */
.glass {
    padding: 22px 24px;
    border-radius: 20px;
    background: var(--card);
    border: 1px solid var(--border);
    box-shadow: 0 18px 40px rgba(2, 6, 23, 0.32);
    backdrop-filter: blur(10px);
}

.stat-card {
    padding: 18px 20px;
    border-radius: 18px;
    background: linear-gradient(160deg, rgba(16, 48, 52, 0.72), rgba(9, 30, 35, 0.62));
    border: 1px solid var(--border);
    min-height: 100px;
}

.stat-label {
    color: var(--muted);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.stat-value {
    font-family: 'Sora', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    line-height: 1.1;
}

.stat-hint {
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 6px;
}

.section-title {
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: 'Sora', sans-serif;
    font-size: 1.22rem;
    font-weight: 700;
    margin: 8px 0 6px;
}

.section-sub {
    color: var(--muted);
    font-size: 0.9rem;
    margin-bottom: 14px;
}

/* ---------------- Question ---------------- */
.question-card {
    position: relative;
    padding: 30px 32px;
    border-radius: 22px;
    background:
        radial-gradient(600px 200px at 0% 0%, rgba(20, 184, 166, 0.18), transparent 70%),
        linear-gradient(150deg, rgba(12, 45, 51, 0.95), rgba(6, 26, 31, 0.92));
    border: 1px solid rgba(45, 212, 191, 0.32);
    border-left: 4px solid #14b8a6;
    font-size: 1.22rem;
    line-height: 1.65;
    color: #f1f5f9;
    box-shadow: 0 24px 50px rgba(2, 6, 23, 0.4);
}

.q-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 16px;
    color: var(--muted);
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ---------------- Score ring ---------------- */
.ring-wrap {
    display: flex;
    align-items: center;
    gap: 22px;
    flex-wrap: wrap;
}

.score-ring {
    width: 144px;
    height: 144px;
    flex: 0 0 auto;
    border-radius: 50%;
    background: conic-gradient(var(--ring) calc(var(--pct) * 1%), rgba(140, 180, 176, 0.14) 0);
    display: grid;
    place-items: center;
    position: relative;
}

.score-ring::before {
    content: "";
    position: absolute;
    inset: 11px;
    border-radius: 50%;
    background: #072025;
    border: 1px solid rgba(140, 180, 176, 0.1);
}

.score-value {
    position: relative;
    text-align: center;
}

.score-number {
    font-family: 'Sora', sans-serif;
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1;
}

.score-caption {
    color: var(--muted);
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-top: 6px;
}

.verdict {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 10px;
}

/* ---------------- Meters ---------------- */
.meter-row {
    margin-bottom: 14px;
}

.meter-row:last-child {
    margin-bottom: 0;
}

.meter-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    color: #c6dedb;
    margin-bottom: 6px;
}

.meter-track {
    height: 9px;
    border-radius: 999px;
    background: rgba(140, 180, 176, 0.14);
    overflow: hidden;
}

.meter-fill {
    height: 100%;
    border-radius: 999px;
    animation: grow 0.7s ease;
}

@keyframes grow {
    from { transform: scaleX(0.2); transform-origin: left; }
    to { transform: scaleX(1); transform-origin: left; }
}

/* ---------------- Misc ---------------- */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
}

.two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
}

.list-card ul {
    margin: 6px 0 0;
    padding-left: 18px;
}

.list-card li {
    margin-bottom: 6px;
    line-height: 1.55;
    color: #c6dedb;
}

.mini-bar {
    height: 8px;
    border-radius: 999px;
    background: rgba(140, 180, 176, 0.14);
    overflow: hidden;
}

.tips li {
    color: #c6dedb;
    line-height: 1.6;
}

/* ---------------- Streamlit widgets ---------------- */
.stButton > button,
.stDownloadButton > button {
    width: 100%;
    border-radius: 12px;
    border: 1px solid rgba(140, 180, 176, 0.24);
    background: rgba(12, 33, 39, 0.7);
    color: var(--text);
    font-weight: 600;
    padding: 0.6rem 1rem;
    transition: transform 0.12s ease, border-color 0.12s ease, box-shadow 0.12s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: rgba(45, 212, 191, 0.6);
    transform: translateY(-1px);
    box-shadow: 0 10px 24px rgba(20, 184, 166, 0.18);
}

.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(100deg, #14b8a6, #22d3ee);
    border: none;
    color: #ffffff;
    box-shadow: 0 12px 28px rgba(20, 184, 166, 0.35);
}

.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    box-shadow: 0 16px 34px rgba(34, 211, 238, 0.4);
}

.stTextArea textarea,
.stTextInput input {
    background: rgba(5, 22, 26, 0.85) !important;
    border: 1px solid rgba(140, 180, 176, 0.22) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: rgba(45, 212, 191, 0.7) !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: rgba(9, 30, 35, 0.75);
    border: 1.5px dashed rgba(45, 212, 191, 0.45);
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(251, 191, 36, 0.7);
    background: rgba(14, 42, 46, 0.8);
}

[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(9, 30, 35, 0.7);
    padding: 5px;
    border-radius: 999px;
    border: 1px solid var(--border);
    width: fit-content;
}

[data-testid="stTabs"] button[data-baseweb="tab"] {
    border-radius: 999px;
    padding: 8px 18px;
    font-weight: 600;
    color: var(--muted);
}

[data-testid="stTabs"] button[aria-selected="true"] {
    background: linear-gradient(100deg, rgba(20, 184, 166, 0.9), rgba(34, 211, 238, 0.9));
    color: #ffffff;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none;
}

[data-testid="stExpander"] details {
    border-radius: 14px;
    border: 1px solid var(--border);
    background: rgba(9, 30, 35, 0.45);
}

[data-testid="stMetric"] {
    background: rgba(12, 33, 39, 0.6);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 14px 16px;
}

.stAlert {
    border-radius: 14px;
}

hr {
    border-color: rgba(140, 180, 176, 0.12);
}

[data-testid="stSidebar"] .stButton > button {
    font-size: 0.88rem;
}

@media (max-width: 760px) {
    .hero { padding: 30px 22px; border-radius: 22px; }
    .two-col { grid-template-columns: 1fr; }
    .question-card { padding: 22px; font-size: 1.08rem; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# SESSION STATE
# =========================================================

def initialize_session():

    defaults = {
        "profile_ready": False,
        "resume_name": None,
        "resume_text": "",
        "skills": [],
        "vectordb": None,
        "answered": 0,
        "history": [],
        "current_question": "",
        "question_topic": "General",
        "question_index": 0,
        "answer": "",
        "transcription": "",
        "evaluation": None,
        "question_started": 0.0,
        "elapsed": None,
        "asked": [],
        "practice_follow_up": False,
        "pending_answer": None,
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


initialize_session()

# Text set by voice transcription is applied before widgets are created.
if st.session_state.pending_answer is not None:
    st.session_state.answer_text = st.session_state.pop("pending_answer")


# =========================================================
# CACHED RESOURCES
# =========================================================

@st.cache_resource(show_spinner=False)
def load_knowledge_base(pdf_path):
    return create_vector_store(pdf_path)


# =========================================================
# HELPERS
# =========================================================

def esc(value):
    return html.escape(str(value or ""))


def score_color(score):

    if score >= 80:
        return "#34d399"
    if score >= 60:
        return "#5eead4"
    if score >= 40:
        return "#fbbf24"

    return "#f87171"


def tone_for(score):

    if score >= 80:
        return "Excellent", "#34d399", "rgba(52, 211, 153, 0.12)"
    if score >= 65:
        return "Strong", "#7dd3fc", "rgba(45, 212, 191, 0.14)"
    if score >= 45:
        return "Developing", "#fbbf24", "rgba(251, 191, 36, 0.12)"

    return "Needs work", "#f87171", "rgba(248, 113, 113, 0.12)"


def badge(text, color, background):
    return (
        f'<span class="badge" style="color:{color};background:{background};'
        f'border:1px solid {color}44">{esc(text)}</span>'
    )


def stat_card(label, value, hint=""):

    hint_html = f'<div class="stat-hint">{esc(hint)}</div>' if hint else ""

    return (
        f'<div class="stat-card">'
        f'<div class="stat-label">{esc(label)}</div>'
        f'<div class="stat-value">{esc(value)}</div>'
        f'{hint_html}'
        f"</div>"
    )


def format_duration(seconds):

    if not seconds:
        return "—"

    seconds = int(round(seconds))

    return f"{seconds // 60}m {seconds % 60}s" if seconds >= 60 else f"{seconds}s"


def normalize_skills(skills):

    if not skills:
        return []

    if isinstance(skills, str):
        skills = skills.split(",")

    result = []
    seen = set()

    for skill in skills:

        clean = str(skill).strip()

        if clean and clean.lower() not in seen:

            seen.add(clean.lower())

            result.append(clean)

    return result


def skills_html(skills):

    grouped = group_skills(skills)

    blocks = []

    for category, items in grouped.items():

        chips = "".join(
            f'<span class="chip skill">{esc(skill)}</span>'
            for skill in items
        )

        blocks.append(
            f'<div style="margin-bottom:12px">'
            f'<div class="stat-label" style="margin-bottom:8px">{esc(category)}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px">{chips}</div>'
            f"</div>"
        )

    return "".join(blocks)


def meters_html(dimensions):

    rows = []

    for name in DIMENSIONS:

        value = int(dimensions.get(name, 0))

        color = score_color(value)

        rows.append(
            f'<div class="meter-row">'
            f'<div class="meter-label"><span>{esc(name)}</span>'
            f'<span style="color:{color};font-weight:600">{value}</span></div>'
            f'<div class="meter-track">'
            f'<div class="meter-fill" style="width:{value}%;'
            f'background:linear-gradient(90deg,{color}88,{color})"></div>'
            f"</div></div>"
        )

    return "".join(rows)


def ring_html(score):

    color = score_color(score)

    label, text_color, _ = tone_for(score)

    return (
        f'<div class="ring-wrap">'
        f'<div class="score-ring" style="--pct:{score};--ring:{color}">'
        f'<div class="score-value">'
        f'<div class="score-number" style="color:{color}">{score}</div>'
        f'<div class="score-caption">out of 100</div>'
        f"</div></div>"
        f'<div><span class="verdict" style="color:{text_color};'
        f'background:{text_color}1f;border:1px solid {text_color}44">{esc(label)}</span>'
        f'<div style="color:#c6dedb;font-size:0.9rem;line-height:1.6">'
        f"AI evaluation of your last answer</div></div>"
        f"</div>"
    )


def timer_html(seconds, index):

    return f"""
    <style>
        html, body {{ margin: 0; padding: 0; background: transparent; }}
    </style>
    <div id="wrap" data-q="{index}" style="
        display:flex;align-items:center;justify-content:space-between;
        gap:16px;padding:12px 18px;border-radius:14px;
        background:rgba(9,30,35,.72);border:1px solid rgba(140,180,176,.18);
        font-family:Inter,system-ui,sans-serif;color:#c6dedb;font-size:.84rem;">
        <div style="display:flex;align-items:center;gap:10px">
            <span style="width:8px;height:8px;border-radius:50%;background:#5eead4;
                box-shadow:0 0 10px #5eead4"></span>
            Suggested answer time
        </div>
        <strong id="clock" style="font-size:1.15rem;color:#e8f3f0;
            font-variant-numeric:tabular-nums;letter-spacing:.04em">--:--</strong>
    </div>
    <script>
        let left = {int(seconds)};
        const clock = document.getElementById('clock');
        function paint() {{
            const m = String(Math.floor(left / 60)).padStart(2, '0');
            const s = String(left % 60).padStart(2, '0');
            clock.textContent = m + ':' + s;
            if (left <= 0) {{
                clock.textContent = "Time's up";
                clock.style.color = '#f87171';
            }}
        }}
        paint();
        const timer = setInterval(() => {{
            if (left <= 0) {{ clearInterval(timer); return; }}
            left -= 1;
            paint();
        }}, 1000);
    </script>
    """


def reset_session():

    st.session_state.profile_ready = False
    st.session_state.resume_name = None
    st.session_state.resume_text = ""
    st.session_state.skills = []
    st.session_state.answered = 0
    st.session_state.history = []
    st.session_state.current_question = ""
    st.session_state.question_topic = "General"
    st.session_state.question_index = 0
    st.session_state.transcription = ""
    st.session_state.evaluation = None
    st.session_state.elapsed = None
    st.session_state.asked = []
    st.session_state.practice_follow_up = False

    st.session_state.pop("answer_text", None)


def start_question(question, topic, index, follow_up=False):

    st.session_state.current_question = question
    st.session_state.question_topic = topic or "General"
    st.session_state.question_index = index
    st.session_state.answer = ""
    st.session_state.transcription = ""
    st.session_state.evaluation = None
    st.session_state.elapsed = None
    st.session_state.practice_follow_up = follow_up
    st.session_state.question_started = time.time()

    st.session_state.pop("answer_text", None)


def clear_question():

    st.session_state.current_question = ""
    st.session_state.transcription = ""
    st.session_state.evaluation = None
    st.session_state.elapsed = None
    st.session_state.practice_follow_up = False

    st.session_state.pop("answer_text", None)


def build_report():

    lines = [
        "# InterviewGPT session report",
        "",
        f"- Role: {st.session_state.get('role_select', 'General')}",
        f"- Difficulty: {st.session_state.get('difficulty_select', 'Standard')}",
        f"- Questions answered: {st.session_state.answered}",
    ]

    if st.session_state.history:

        scores = [item["evaluation"]["score"] for item in st.session_state.history]

        lines.append(f"- Average score: {sum(scores) / len(scores):.1f}/100")

    lines.append("")

    for index, item in enumerate(st.session_state.history, start=1):

        evaluation = item["evaluation"]

        lines.extend(
            [
                f"## Question {index}",
                "",
                f"**Question:** {item['question']}",
                "",
                f"**Your answer:** {item['answer']}",
                "",
                f"**Score:** {evaluation['score']}/100 ({evaluation['verdict']})",
                "",
            ]
        )

        for name in DIMENSIONS:
            lines.append(f"- {name}: {evaluation['dimensions'][name]}/100")

        lines.extend(["", "**Feedback:** " + evaluation["feedback"], ""])

        if evaluation["strengths"]:
            lines.append("**Strengths:** " + "; ".join(evaluation["strengths"]))

        if evaluation["improvements"]:
            lines.append(
                "**Improvements:** " + "; ".join(evaluation["improvements"])
            )

        if evaluation["ideal_answer"]:
            lines.extend(["", f"**Model answer:** {evaluation['ideal_answer']}"])

        lines.extend(["", "---", ""])

    return "\n".join(lines)


def weighted_average_dimensions():

    totals = {name: 0 for name in DIMENSIONS}

    for item in st.session_state.history:

        for name in DIMENSIONS:
            totals[name] += item["evaluation"]["dimensions"].get(name, 0)

    count = max(len(st.session_state.history), 1)

    return {name: round(value / count) for name, value in totals.items()}


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">'
        '<div class="brand-mark">🎯</div>'
        "<div>"
        '<div class="brand-name">InterviewGPT</div>'
        '<div class="brand-sub">AI Interview Coach</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    st.caption(
        "Resume-aware mock interviews with instant scoring, model answers "
        "and voice input."
    )

    api_ready = bool(get_api_key())

    st.markdown(
        badge(
            "Groq connected" if api_ready else "Groq key needed",
            "#34d399" if api_ready else "#fbbf24",
            "rgba(52, 211, 153, 0.12)" if api_ready else "rgba(251, 191, 36, 0.12)",
        ),
        unsafe_allow_html=True,
    )

    with st.expander("🔑 API key", expanded=not api_ready):

        st.caption(
            "A free Groq key powers evaluation, model answers and voice "
            "transcription."
        )

        typed_key = st.text_input(
            "GROQ_API_KEY",
            type="password",
            key="groq_key_input",
            placeholder="gsk_...",
        )

        if typed_key.strip():
            os.environ["GROQ_API_KEY"] = typed_key.strip()

        st.link_button(
            "Get a free key ↗",
            "https://console.groq.com/keys",
            use_container_width=True,
        )

    st.divider()

    st.markdown(
        '<div class="stat-label">Interview setup</div>',
        unsafe_allow_html=True,
    )

    st.selectbox("Target role", ROLES, key="role_select")
    st.selectbox("Difficulty", DIFFICULTIES, index=1, key="difficulty_select")
    st.selectbox(
        "Questions in this session",
        [3, 5, 8],
        index=1,
        key="num_select",
    )

    st.divider()

    total = int(st.session_state.get("num_select", 5))

    completed = min(st.session_state.answered, total)

    st.markdown(
        f'<div class="stat-label">Progress</div>'
        f'<div style="font-family:Sora;font-size:1.1rem;font-weight:700;'
        f'margin-bottom:8px">{completed} / {total} questions</div>',
        unsafe_allow_html=True,
    )

    st.progress(completed / total if total else 0)

    if st.session_state.history:

        average = sum(
            item["evaluation"]["score"]
            for item in st.session_state.history
        ) / len(st.session_state.history)

        st.metric("Average score", f"{average:.0f} / 100")

    st.divider()

    st.button(
        "🔄 Start over",
        use_container_width=True,
        on_click=reset_session,
    )

    st.caption("Built with Streamlit · Keyword RAG · Groq · Whisper")


# =========================================================
# HERO
# =========================================================

st.markdown(
    """
<div class="hero">
    <div class="hero-eyebrow"><span class="dot"></span> RAG · Llama 3.3 70B · Whisper</div>
    <h1 class="hero-title">Practice smarter.<br>Walk in ready.</h1>
    <p class="hero-sub">
        Upload a resume and InterviewGPT builds a mock interview around your own
        skills. Get a scored answer, a stronger model answer and the follow-up
        question an interviewer would really ask.
    </p>
    <div class="hero-chips">
        <span class="chip">📄 Resume-aware questions</span>
        <span class="chip">🎙️ Voice answers</span>
        <span class="chip">📊 Scored feedback</span>
        <span class="chip">🧠 RAG question bank</span>
        <span class="chip">⬇️ Session report</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# =========================================================
# QUESTION BANK CHECK
# =========================================================

if not QUESTION_PDF.exists():

    st.error("Interview_Questions.pdf was not found in the app folder.")

    st.stop()

try:

    with st.spinner("Loading the question bank..."):
        vectordb = load_knowledge_base(str(QUESTION_PDF))

except Exception as error:

    st.error(f"Could not load the question bank: {error}")
    st.stop()

engine_label = "Chroma RAG" if getattr(vectordb, "engine", "") == "chroma" else "Keyword RAG"


# =========================================================
# MISSING KEY NOTICE
# =========================================================

if not get_api_key():

    st.markdown(
        '<div class="glass" style="border-color:rgba(251,191,36,.35);'
        'background:rgba(251,191,36,.07);margin-bottom:1.2rem">'
        '<strong>Add a Groq API key to unlock scoring.</strong>'
        '<div style="color:#c6dedb;font-size:.9rem;line-height:1.6;margin-top:6px">'
        "Question generation and resume analysis work now. Answer evaluation, "
        "model answers and voice transcription need the key — paste it in the "
        "sidebar under <em>API key</em>.</div>"
        "</div>",
        unsafe_allow_html=True,
    )


# =========================================================
# STEP 1: PROFILE
# =========================================================

if not st.session_state.profile_ready:

    col1, col2, col3, col4 = st.columns(4, gap="small")

    cards = [
        ("Resume", "Waiting", "PDF, DOCX or TXT"),
        ("Skills", "—", "Extracted from your resume"),
        ("Questions", "0", "Personalized with RAG"),
        ("Engine", engine_label, "Interview question bank"),
    ]

    for column, (label, value, hint) in zip(
        (col1, col2, col3, col4),
        cards,
    ):
        column.markdown(stat_card(label, value, hint), unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([1.35, 1], gap="large")

    with left:

        st.markdown(
            '<div class="section-title">📄 Upload your resume</div>'
            '<div class="section-sub">We read the text, detect your skills '
            "and use them as the retrieval query for the question bank.</div>",
            unsafe_allow_html=True,
        )

        uploaded_resume = st.file_uploader(
            "Drag and drop your resume",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
        )

        if uploaded_resume is not None:

            upload_id = f"{uploaded_resume.name}-{uploaded_resume.size}"

            if upload_id != st.session_state.resume_name:

                try:

                    with st.spinner("Reading your resume..."):
                        resume_text = extract_resume_text(uploaded_resume)
                        skills = normalize_skills(extract_skills(resume_text))

                    st.session_state.resume_name = upload_id
                    st.session_state.resume_text = resume_text
                    st.session_state.skills = skills
                    st.session_state.profile_ready = True

                    st.rerun()

                except Exception as error:

                    st.error(f"Could not read this resume. {error}")

        st.caption(
            "Your resume stays in this session. Nothing is stored on a server."
        )

        if st.button("Skip the resume and practice generally"):
            st.session_state.profile_ready = True
            st.session_state.resume_text = ""
            st.session_state.skills = []
            st.session_state.resume_name = "general"
            st.rerun()

    with right:

        st.markdown(
            '<div class="section-title">⚡ How it works</div>',
            unsafe_allow_html=True,
        )

        steps = [
            ("01", "Read your resume", "Skills are matched against a 30+ topic bank."),
            ("02", "Ask a real question", "RAG picks a question for your role and level."),
            ("03", "Score the answer", "Llama 3.3 grades four dimensions with feedback."),
            ("04", "Close the gap", "Model answer, follow-up and a session report."),
        ]

        for number, title, text in steps:

            st.markdown(
                f'<div class="glass" style="padding:14px 16px;margin-bottom:10px;'
                f'display:flex;gap:12px;align-items:flex-start">'
                f'<div style="color:#7dd3fc;font-family:Sora;font-weight:700;'
                f'font-size:.85rem">{number}</div>'
                f'<div><div style="font-weight:600;font-size:.9rem;margin-bottom:2px">'
                f"{esc(title)}</div>"
                f'<div style="color:#8fadaa;font-size:.82rem;line-height:1.5">'
                f"{esc(text)}</div></div></div>",
                unsafe_allow_html=True,
            )

    st.stop()


# =========================================================
# DASHBOARD
# =========================================================

scores = [
    item["evaluation"]["score"]
    for item in st.session_state.history
]

average_score = round(sum(scores) / len(scores)) if scores else None

profile_label = "Ready" if st.session_state.resume_text else "General"

c1, c2, c3, c4 = st.columns(4, gap="small")

c1.markdown(
    stat_card("Profile", profile_label, f"{len(st.session_state.skills)} skills detected"),
    unsafe_allow_html=True,
)
c2.markdown(
    stat_card(
        "Answered",
        f"{st.session_state.answered}",
        f"of {int(st.session_state.get('num_select', 5))} this session",
    ),
    unsafe_allow_html=True,
)
c3.markdown(
    stat_card(
        "Average score",
        f"{average_score}/100" if average_score else "—",
        "Across this session" if average_score else "Evaluate an answer to start",
    ),
    unsafe_allow_html=True,
)
c4.markdown(
    stat_card(
        st.session_state.get("role_select", "General"),
        st.session_state.get("difficulty_select", "Standard"),
        engine_label,
    ),
    unsafe_allow_html=True,
)

st.write("")


# =========================================================
# PROFILE SUMMARY
# =========================================================

if st.session_state.skills:

    with st.expander(
        f"🧠 Skills from your resume ({len(st.session_state.skills)})",
        expanded=not st.session_state.history,
    ):

        st.markdown(skills_html(st.session_state.skills), unsafe_allow_html=True)

        if st.session_state.resume_text:

            st.caption(f"Resume: {st.session_state.resume_name}")

            with st.expander("Preview resume text"):
                st.write(st.session_state.resume_text[:3000])

elif st.session_state.resume_text:

    with st.expander("📄 Resume text"):
        st.write(st.session_state.resume_text[:3000])


# =========================================================
# COMPLETION STATE
# =========================================================

total_questions = int(st.session_state.get("num_select", 5))

session_complete = (
    st.session_state.answered >= total_questions
    and not st.session_state.current_question
)

if session_complete:

    dimensions = weighted_average_dimensions()

    strongest = max(dimensions, key=dimensions.get)
    weakest = min(dimensions, key=dimensions.get)

    st.markdown(
        f'<div class="glass" style="text-align:center;padding:36px 30px;'
        f'border-color:rgba(52,211,153,.32);'
        f'background:radial-gradient(600px 240px at 50% 0%,rgba(52,211,153,.14),'
        f'rgba(12,33,39,.66));margin-bottom:1.2rem">'
        f'<div style="font-size:2rem;margin-bottom:10px">🏁</div>'
        f'<div style="font-family:Sora;font-size:1.6rem;font-weight:700;'
        f'margin-bottom:8px">Session complete</div>'
        f'<div style="color:#c6dedb;font-size:.95rem;line-height:1.7">'
        f"You answered {st.session_state.answered} questions with an average of "
        f"<strong style=\"color:{score_color(average_score or 0)}\">{average_score}/100</strong>.<br>"
        f"Strongest dimension: <strong>{esc(strongest)}</strong> · "
        f"Focus next on <strong>{esc(weakest)}</strong>."
        f"</div></div>",
        unsafe_allow_html=True,
    )

    actions = st.columns([1, 1, 1], gap="small")

    with actions[0]:

        st.download_button(
            "⬇️ Download session report",
            data=build_report(),
            file_name="interviewgpt-report.md",
            mime="text/markdown",
            key="download_report_complete",
        )

    with actions[1]:

        st.button(
            "Start a new session",
            type="primary",
            on_click=reset_session,
        )


# =========================================================
# GENERATE QUESTION
# =========================================================

if not st.session_state.current_question and not session_complete:

    st.markdown(
        '<div class="section-title">🎯 Your next question</div>'
        '<div class="section-sub">Built from your skills, target role and '
        "difficulty, using retrieval over the interview question bank.</div>",
        unsafe_allow_html=True,
    )

    remaining = max(total_questions - st.session_state.answered, 0)

    if st.button(
        f"Generate interview question ({remaining} left in this session)",
        type="primary",
        use_container_width=True,
    ):

        try:

            with st.spinner("Retrieving a question that fits your profile..."):

                entry = generate_question_entry(
                    vectordb,
                    skills=st.session_state.skills,
                    role=st.session_state.get("role_select", "General"),
                    difficulty=st.session_state.get("difficulty_select", "Standard"),
                    exclude=st.session_state.asked,
                )

            st.session_state.asked.append(entry["question"])

            start_question(
                entry["question"],
                entry.get("topic", "General"),
                st.session_state.question_index + 1,
            )

            st.rerun()

        except Exception as error:

            st.error(f"Question generation failed: {error}")


# =========================================================
# QUESTION AND ANSWER
# =========================================================

if st.session_state.current_question:

    index = st.session_state.question_index

    st.markdown(
        f'<div class="q-meta">'
        f'<span class="chip plain">Question {index}</span>'
        f'<span class="chip plain">{esc(st.session_state.get("role_select", "General"))}</span>'
        f'<span class="chip plain">{esc(st.session_state.get("difficulty_select", "Standard"))}</span>'
        f'<span class="chip plain">{esc(st.session_state.get("question_topic", "General"))}</span>'
        f"</div>"
        f'<div class="question-card">{esc(st.session_state.current_question)}</div>',
        unsafe_allow_html=True,
    )

    st.write("")

    timer_markup = timer_html(
        TIME_LIMITS.get(
            st.session_state.get("difficulty_select", "Standard"),
            180,
        ),
        index,
    )

    if hasattr(st, "iframe"):
        st.iframe(timer_markup, height=70)
    else:
        component_html(timer_markup, height=70)

    # -----------------------------------------------------
    # ANSWER INPUT
    # -----------------------------------------------------

    if st.session_state.evaluation is None:

        typed_tab, voice_tab = st.tabs(["⌨️ Type your answer", "🎙️ Voice answer"])

        with typed_tab:

            st.text_area(
                "Your answer",
                key="answer_text",
                height=230,
                placeholder="Answer as you would speak to an interviewer. "
                "Structure beats length.",
                label_visibility="collapsed",
            )

        with voice_tab:

            st.caption(
                "Record an answer and Whisper turns it into text you can edit "
                "before scoring."
            )

            audio = st.audio_input("Record your answer")

            if audio is not None:

                if st.button("🎙️ Transcribe this recording"):

                    try:

                        with st.spinner("Transcribing with Whisper..."):
                            text = transcribe_audio(audio.getvalue(), "answer.wav")

                        if text:
                            st.session_state.pending_answer = text
                            st.rerun()
                        else:
                            st.warning("No speech was detected in the recording.")

                    except Exception as error:

                        st.error(f"Transcription failed: {error}")

        answer = st.session_state.get("answer_text", "")

        words = len(answer.split())

        estimate = round(words / 130 * 60)

        st.caption(
            f"{words} words · about {estimate}s spoken"
            if words
            else "Tip: answer with a claim, then evidence, then the result."
        )

        with st.expander("💡 Answer framework"):

            st.markdown(
                """
<ul class="tips">
<li><strong>Situation</strong> — one line of context.</li>
<li><strong>Task</strong> — what you owned.</li>
<li><strong>Action</strong> — the specific steps you took.</li>
<li><strong>Result</strong> — a number, a metric or a clear outcome.</li>
</ul>
                """,
                unsafe_allow_html=True,
            )

        st.write("")

        if not answer.strip():

            st.button(
                "Evaluate my answer",
                type="primary",
                use_container_width=True,
                disabled=True,
            )

            st.caption("Write or transcribe an answer to enable scoring.")

        elif st.button(
            "Evaluate my answer",
            type="primary",
            use_container_width=True,
        ):

            try:

                with st.spinner("Scoring accuracy, relevance, clarity and completeness..."):

                    result = evaluate_answer(
                        st.session_state.current_question,
                        answer.strip(),
                        role=st.session_state.get("role_select", "General"),
                        difficulty=st.session_state.get("difficulty_select", "Standard"),
                    )

                st.session_state.evaluation = result
                st.session_state.answered += 1
                st.session_state.elapsed = (
                    time.time() - st.session_state.question_started
                )

                st.session_state.history.append(
                    {
                        "question": st.session_state.current_question,
                        "answer": answer.strip(),
                        "evaluation": result,
                    }
                )

                st.rerun()

            except Exception as error:

                st.error(f"Evaluation failed: {error}")

    # -----------------------------------------------------
    # FEEDBACK
    # -----------------------------------------------------

    else:

        evaluation = st.session_state.evaluation

        left, right = st.columns([1, 1.15], gap="large")

        with left:

            st.markdown(
                f'<div class="glass">{ring_html(evaluation["score"])}</div>',
                unsafe_allow_html=True,
            )

            st.caption(
                f"Answered in {format_duration(st.session_state.elapsed)} · "
                f"{evaluation.get('answer_words', 0)} words"
            )

        with right:

            st.markdown(
                f'<div class="glass">'
                f'<div class="stat-label" style="margin-bottom:14px">Dimension scores</div>'
                f'{meters_html(evaluation["dimensions"])}'
                f"</div>",
                unsafe_allow_html=True,
            )

        st.write("")

        strengths = "".join(
            f"<li>{esc(item)}</li>"
            for item in evaluation["strengths"]
        ) or "<li>No clear strengths noted.</li>"

        improvements = "".join(
            f"<li>{esc(item)}</li>"
            for item in evaluation["improvements"]
        ) or "<li>No clear gaps noted.</li>"

        st.markdown(
            f'<div class="two-col">'
            f'<div class="glass list-card">'
            f'<div style="color:#34d399;font-weight:600;font-size:.9rem">✓ What worked</div>'
            f"<ul>{strengths}</ul></div>"
            f'<div class="glass list-card">'
            f'<div style="color:#fbbf24;font-weight:600;font-size:.9rem">↑ What to improve</div>'
            f"<ul>{improvements}</ul></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        if evaluation["feedback"]:

            st.markdown(
                f'<div class="glass" style="margin-top:16px">'
                f'<div class="stat-label" style="margin-bottom:8px">Coach feedback</div>'
                f'<div style="line-height:1.75;color:#c6dedb">'
                f'{esc(evaluation["feedback"])}</div></div>',
                unsafe_allow_html=True,
            )

        with st.expander("📝 Model answer"):
            st.write(evaluation["ideal_answer"] or "No model answer returned.")

        if evaluation["follow_up"]:

            st.markdown(
                f'<div class="glass" style="margin-top:12px;'
                f'border-color:rgba(34,211,238,.3)">'
                f'<div class="stat-label" style="margin-bottom:6px">'
                f"Follow-up an interviewer may ask</div>"
                f'<div style="line-height:1.6;color:#e2e8f0">'
                f'{esc(evaluation["follow_up"])}</div></div>',
                unsafe_allow_html=True,
            )

            st.button(
                "🧠 Drill into this follow-up",
                on_click=start_question,
                args=(
                    evaluation["follow_up"],
                    "Follow-up",
                    st.session_state.question_index + 1,
                    True,
                ),
            )

        st.write("")

        st.button(
            "Next question →",
            type="primary",
            use_container_width=True,
            on_click=clear_question,
        )


# =========================================================
# SESSION INSIGHTS
# =========================================================

if st.session_state.history:

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Session insights</div>',
        unsafe_allow_html=True,
    )

    scores = [
        item["evaluation"]["score"]
        for item in st.session_state.history
    ]

    average = round(sum(scores) / len(scores))

    dimensions = weighted_average_dimensions()

    weakest = min(dimensions, key=dimensions.get)

    left, right = st.columns([1.2, 1], gap="large")

    with left:

        bars = []

        for number, score in enumerate(scores, start=1):

            color = score_color(score)

            bars.append(
                f'<div style="display:flex;align-items:center;gap:12px;'
                f'margin-bottom:10px">'
                f'<div style="color:#8fadaa;font-size:.8rem;width:24px">Q{number}</div>'
                f'<div class="mini-bar" style="flex:1">'
                f'<div style="height:100%;width:{score}%;border-radius:999px;'
                f'background:linear-gradient(90deg,{color}88,{color})"></div></div>'
                f'<div style="color:{color};font-weight:600;font-size:.85rem;'
                f'width:34px;text-align:right">{score}</div></div>'
            )

        st.markdown(
            f'<div class="glass">'
            f'<div class="stat-label" style="margin-bottom:12px">'
            f"Score trend · average {average}/100</div>"
            + "".join(bars)
            + "</div>",
            unsafe_allow_html=True,
        )

    with right:

        st.markdown(
            f'<div class="glass">'
            f'<div class="stat-label" style="margin-bottom:12px">Dimension averages</div>'
            f"{meters_html(dimensions)}"
            f'<div style="color:#8fadaa;font-size:.82rem;margin-top:12px">'
            f"Biggest growth area: <strong style=\"color:#fbbf24\">{esc(weakest)}</strong>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    st.write("")

    for number, item in enumerate(reversed(st.session_state.history), start=1):

        evaluation = item["evaluation"]

        with st.expander(
            f"Q{len(st.session_state.history) - number + 1} · "
            f"{evaluation['score']}/100 · {item['question'][:70]}"
        ):

            st.markdown(f"**Question:** {item['question']}")
            st.markdown(f"**Your answer:** {item['answer']}")
            st.markdown(
                meters_html(evaluation["dimensions"]),
                unsafe_allow_html=True,
            )

            if evaluation["feedback"]:
                st.markdown(f"**Feedback:** {evaluation['feedback']}")

    st.download_button(
        "⬇️ Download session report",
        data=build_report(),
        file_name="interviewgpt-report.md",
        mime="text/markdown",
        key="download_report_insights",
    )
