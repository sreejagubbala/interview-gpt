# app.py

from pathlib import Path
import tempfile

import streamlit as st

from resume_parser import extract_resume_text
from skill_extractor import extract_skills
from rag import create_vector_store, generate_question
from evaluator import evaluate_answer


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Interview Coach",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

QUESTION_PDF = PROJECT_ROOT / "Interview_Questions.pdf"


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* Main background */
    .stApp {
        background: #0b1120;
    }

    /* Main content width */
    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #111827;
    }

    /* Hero */
    .hero-box {
        padding: 2.5rem;
        border-radius: 24px;
        background: linear-gradient(
            135deg,
            #172554,
            #1d4ed8
        );
        margin-bottom: 2rem;
        border: 1px solid #334155;
    }

    /* Cards */
    .info-card {
        padding: 1.4rem;
        border-radius: 18px;
        background: #111827;
        border: 1px solid #263449;
        min-height: 130px;
    }

    /* Question */
    .question-box {
        padding: 1.8rem;
        border-radius: 18px;
        background: #111827;
        border: 1px solid #2563eb;
        border-left: 5px solid #3b82f6;
        font-size: 1.15rem;
        line-height: 1.7;
    }

    /* Skill badge */
    .skill {
        display: inline-block;
        padding: 0.4rem 0.8rem;
        margin: 0.25rem;
        border-radius: 20px;
        background: #1e3a8a;
        color: #dbeafe;
        border: 1px solid #3b82f6;
        font-size: 0.9rem;
    }

    /* Section spacing */
    .section-space {
        margin-top: 2rem;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
    }

    /* Text area */
    textarea {
        border-radius: 12px !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SESSION STATE
# =========================================================

def initialize_session():

    defaults = {

        "resume_name": None,

        "resume_text": "",

        "skills": [],

        "vectordb": None,

        "current_question": "",

        "answer": "",

        "evaluation": None,

        "questions_completed": 0,

        "history": [],

        "transcription": ""

    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


initialize_session()


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def normalize_skills(skills):

    if skills is None:
        return []

    if isinstance(skills, str):

        skills = [
            item.strip()
            for item in skills.split(",")
            if item.strip()
        ]

    if not isinstance(
        skills,
        (list, tuple, set)
    ):

        skills = [str(skills)]

    result = []

    seen = set()

    for skill in skills:

        clean = str(skill).strip()

        if not clean:
            continue

        key = clean.lower()

        if key not in seen:

            seen.add(key)

            result.append(clean)

    return result


def display_evaluation(result):

    if isinstance(result, dict):

        for heading, value in result.items():

            title = (
                str(heading)
                .replace("_", " ")
                .title()
            )

            st.markdown(
                f"### {title}"
            )

            st.write(value)

    else:

        st.markdown(str(result))


def reset_interview():

    st.session_state.current_question = ""

    st.session_state.answer = ""

    st.session_state.evaluation = None

    st.session_state.transcription = ""

    st.session_state.history = []

    st.session_state.questions_completed = 0


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🎯 AI Interview Coach")

    st.caption(
        "Personalized interview practice powered by RAG + Generative AI."
    )

    st.divider()

    st.subheader("📊 Interview Progress")

    progress = min(
        st.session_state.questions_completed / 5,
        1.0
    )

    st.progress(progress)

    st.caption(
        f"{st.session_state.questions_completed} "
        "of 5 practice questions completed"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Questions",
            st.session_state.questions_completed
        )

    with col2:

        st.metric(
            "Skills",
            len(st.session_state.skills)
        )

    st.divider()

    if st.session_state.resume_text:

        st.success(
            "✅ Resume Ready"
        )

    else:

        st.info(
            "📄 Upload your resume to begin"
        )

    st.divider()

    if st.button(
        "🔄 Reset Interview",
        use_container_width=True
    ):

        reset_interview()

        st.rerun()


# =========================================================
# HERO SECTION
# =========================================================

st.markdown(
    """
    <div class="hero-box">
    """,
    unsafe_allow_html=True
)

st.markdown(
    "### ✨ AI-POWERED INTERVIEW PRACTICE"
)

st.markdown(
    "# 🎯 Practice smarter. Interview with confidence."
)

st.markdown(
    """
    Upload your resume and receive interview questions
    personalized to your skills and expertise using
    Retrieval-Augmented Generation.
    """
)

st.markdown(
    "</div>",
    unsafe_allow_html=True
)


# =========================================================
# TOP DASHBOARD
# =========================================================

st.subheader("📌 Interview Dashboard")

c1, c2, c3, c4 = st.columns(4)

with c1:

    if st.session_state.resume_text:

        st.metric(
            "📄 Resume",
            "Ready"
        )

    else:

        st.metric(
            "📄 Resume",
            "Waiting"
        )


with c2:

    st.metric(
        "🧠 Skills Identified",
        len(st.session_state.skills)
    )


with c3:

    st.metric(
        "🎯 Questions Completed",
        st.session_state.questions_completed
    )


with c4:

    st.metric(
        "⚡ Interview Engine",
        "RAG"
    )


# =========================================================
# CHECK QUESTION PDF
# =========================================================

if not QUESTION_PDF.exists():

    st.error(
        "Interview_Questions.pdf was not found."
    )

    st.info(
        "Place Interview_Questions.pdf in the same folder as app.py."
    )

    st.stop()


# =========================================================
# STEP 1 — RESUME
# =========================================================

st.divider()

st.header("1️⃣ Upload Your Resume")

uploaded_resume = st.file_uploader(
    "Upload your resume",
    type=["pdf", "docx", "txt"],
    help="Upload your latest resume."
)


if uploaded_resume is not None:

    upload_id = (
        f"{uploaded_resume.name}-"
        f"{uploaded_resume.size}"
    )

    if upload_id != st.session_state.resume_name:

        try:

            with st.spinner(
                "🔍 Analyzing your resume..."
            ):

                uploaded_resume.seek(0)

                resume_text = extract_resume_text(
                    uploaded_resume
                )

                if not resume_text:

                    raise ValueError(
                        "No readable text was found in the resume."
                    )

                skills = normalize_skills(
                    extract_skills(
                        resume_text
                    )
                )


            with st.spinner(
                "📚 Preparing personalized RAG engine..."
            ):

                vectordb = create_vector_store(
                    str(QUESTION_PDF)
                )


            st.session_state.resume_name = upload_id

            st.session_state.resume_text = (
                str(resume_text)
            )

            st.session_state.skills = skills

            st.session_state.vectordb = vectordb

            st.session_state.current_question = ""

            st.session_state.answer = ""

            st.session_state.evaluation = None

            st.session_state.transcription = ""

            st.success(
                "✅ Resume analyzed successfully!"
            )


        except Exception as error:

            st.error(
                f"Unable to process the resume.\n\n{error}"
            )


# =========================================================
# RESUME INFORMATION
# =========================================================

if st.session_state.resume_text:

    with st.expander(
        "📄 Preview Resume"
    ):

        st.write(
            st.session_state.resume_text[:3000]
        )


    # =====================================================
    # STEP 2 — SKILLS
    # =====================================================

    st.header("2️⃣ Your Skills")

    if st.session_state.skills:

        st.write(
            "The following skills were extracted from your resume "
            "and used to personalize RAG retrieval:"
        )

        skill_columns = st.columns(4)

        for index, skill in enumerate(
            st.session_state.skills
        ):

            with skill_columns[
                index % 4
            ]:

                st.info(
                    f"🧠 {skill}"
                )

    else:

        st.warning(
            "No specific skills were detected. "
            "General interview questions will be used."
        )


    # =====================================================
    # STEP 3 — QUESTION
    # =====================================================

    st.divider()

    st.header(
        "3️⃣ Generate Your Personalized Question"
    )

    st.write(
        "Your resume skills are used as the retrieval query "
        "to find relevant questions from the interview knowledge base."
    )

    if st.button(
        "🎯 Generate Interview Question",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "🤖 Finding a question relevant to your skills..."
            ):

                question = generate_question(
                    st.session_state.vectordb,
                    st.session_state.skills
                )

            st.session_state.current_question = (
                str(question).strip()
            )

            st.session_state.answer = ""

            st.session_state.transcription = ""

            st.session_state.evaluation = None

            st.success(
                "🎯 Personalized question generated!"
            )

        except Exception as error:

            st.error(
                f"Question generation failed: {error}"
            )


    # =====================================================
    # QUESTION DISPLAY
    # =====================================================

    if st.session_state.current_question:

        st.divider()

        st.header(
            "4️⃣ Your Interview Question"
        )

        st.info(
            st.session_state.current_question
        )

        st.caption(
            "💡 This question was retrieved based on "
            "the skills identified from your resume."
        )


        # =================================================
        # STEP 4 — ANSWER
        # =================================================

        st.header(
            "5️⃣ Your Answer"
        )

        st.write(
            "Choose how you want to answer:"
        )


        answer_tab, voice_tab = st.tabs(
            [
                "⌨️ Type Answer",
                "🎙️ Voice Answer"
            ]
        )


        # =================================================
        # TEXT ANSWER
        # =================================================

        with answer_tab:

            typed_answer = st.text_area(
                "Write your answer",
                value=st.session_state.answer,
                height=220,
                placeholder=(
                    "Answer as if you are speaking to an interviewer..."
                )
            )

            st.session_state.answer = typed_answer


        # =================================================
        # VOICE ANSWER
        # =================================================

        with voice_tab:

            st.write(
                "🎙️ Record your answer and AI will convert "
                "your speech into text."
            )

            audio = st.audio_input(
                "Record your answer"
            )

            if audio is not None:

                st.audio(
                    audio
                )

                if st.button(
                    "📝 Transcribe Voice Answer"
                ):

                    try:

                        with st.spinner(
                            "🎧 Transcribing your answer..."
                        ):

                            from groq import Groq
                            import os

                            api_key = os.getenv(
                                "GROQ_API_KEY"
                            )

                            if not api_key:

                                st.error(
                                    "GROQ_API_KEY is not configured."
                                )

                                st.stop()


                            client = Groq(
                                api_key=api_key
                            )

                            audio_bytes = (
                                audio.getvalue()
                            )

                            transcription = (
                                client.audio.transcriptions.create(
                                    file=(
                                        "answer.wav",
                                        audio_bytes
                                    ),
                                    model="whisper-large-v3-turbo"
                                )
                            )

                            text = (
                                transcription.text
                            )


                        st.session_state.transcription = (
                            text
                        )

                        st.session_state.answer = (
                            text
                        )

                        st.success(
                            "✅ Voice answer converted to text!"
                        )

                    except Exception as error:

                        st.error(
                            f"Voice transcription failed: {error}"
                        )


            if st.session_state.transcription:

                st.subheader(
                    "📝 Transcribed Answer"
                )

                edited_transcription = st.text_area(
                    "You can edit the transcription before evaluation.",
                    value=st.session_state.transcription,
                    height=200
                )

                st.session_state.answer = (
                    edited_transcription
                )


        # =================================================
        # EVALUATE
        # =================================================

        st.divider()

        if st.session_state.answer.strip():

            if st.button(
                "📊 Evaluate My Answer",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "🤖 AI is evaluating your answer..."
                    ):

                        evaluation = evaluate_answer(
                            st.session_state.current_question,
                            st.session_state.answer.strip()
                        )

                    st.session_state.evaluation = (
                        evaluation
                    )

                    st.session_state.questions_completed += 1

                    st.session_state.history.append(
                        {
                            "question":
                                st.session_state.current_question,

                            "answer":
                                st.session_state.answer.strip(),

                            "evaluation":
                                evaluation
                        }
                    )

                except Exception as error:

                    st.error(
                        f"Evaluation failed: {error}"
                    )

        else:

            st.warning(
                "Please type an answer or record a voice answer first."
            )


        # =================================================
        # FEEDBACK
        # =================================================

        if st.session_state.evaluation is not None:

            st.divider()

            st.header(
                "6️⃣ AI Interview Feedback"
            )

            display_evaluation(
                st.session_state.evaluation
            )


        # =================================================
        # NEXT QUESTION
        # =================================================

        st.divider()

        if st.button(
            "➡️ Try Another Question",
            use_container_width=True
        ):

            st.session_state.current_question = ""

            st.session_state.answer = ""

            st.session_state.transcription = ""

            st.session_state.evaluation = None

            st.rerun()


    # =====================================================
    # HISTORY
    # =====================================================

    if st.session_state.history:

        st.divider()

        st.header(
            "📚 Practice History"
        )

        for index, item in enumerate(
            st.session_state.history,
            start=1
        ):

            with st.expander(
                f"Practice {index}"
            ):

                st.markdown(
                    "**Question:**"
                )

                st.write(
                    item["question"]
                )

                st.markdown(
                    "**Your Answer:**"
                )

                st.write(
                    item["answer"]
                )

                st.markdown(
                    "**AI Feedback:**"
                )

                display_evaluation(
                    item["evaluation"]
                )


else:

    st.info(
        "👆 Upload your resume above to build your personalized interview profile."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "🎯 AI Interview Coach • Resume Analysis • "
    "Skill-Based RAG • Groq • Voice Interview Practice"
)